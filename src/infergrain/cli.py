"""Local text generation and fixed-length InferenceEngine benchmarking."""

import argparse
import csv
import json
import math
import platform
import shutil
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch

from infergrain import InferenceEngine, __version__


def _driver() -> str | None:
    """Read the NVIDIA driver version when the optional utility is available."""
    command = shutil.which("nvidia-smi")
    if command:
        try:
            result = subprocess.run(
                [command, "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.splitlines()[0].strip()
    return None


def parser() -> argparse.ArgumentParser:
    """Keep model loading and device selection identical for both commands."""
    root = argparse.ArgumentParser(prog="infergrain", description=__doc__)
    root.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = root.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="print a greedy continuation")
    bench = commands.add_parser("bench", help="measure fixed-length greedy inference")
    for cmd in (generate, bench):
        cmd.add_argument(
            "--model",
            default="openai-community/gpt2",
            help="local checkpoint directory (default: weights/gpt2)",
        )
        cmd.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
        cmd.add_argument(
            "--cache",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="enable KV cache (default: on)",
        )
        cmd.add_argument("--max-new-tokens", type=int, default=16)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--json", action="store_true", help="include IDs, device and timing")
    bench.add_argument("--prompt-len", type=int, default=16)
    bench.add_argument("--warmup", type=int, default=2)
    bench.add_argument("--repeats", type=int, default=5)
    bench.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    return root


def benchmark(engine: InferenceEngine, args: argparse.Namespace) -> None:
    """Time the production greedy loop, excluding checkpoint load and text conversion."""
    from infergrain.generation import greedy

    gpu = engine.device.type == "cuda"
    config = engine.model.config
    if args.prompt_len + args.max_new_tokens > config.positions:
        raise ValueError(f"prompt plus output exceeds {config.positions} positions")
    prompt = [i % config.vocab_size for i in range(args.prompt_len)]
    stamp = datetime.now(UTC)
    base = args.output_dir / stamp.strftime("infergrain-%Y%m%dT%H%M%S%fZ")
    base.parent.mkdir(parents=True, exist_ok=True)
    path = Path(args.model)
    if path.as_posix() == "openai-community/gpt2":
        path = Path("weights/gpt2")
    revision = path / ".cache/huggingface/download/model.safetensors.metadata"
    revisions = revision.read_text().splitlines() if revision.is_file() else []
    info = {
        "timestamp": stamp.isoformat(),
        "backend": "InferGrain",
        "version": __version__,
        "git": "uncommitted",
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "device": str(engine.device),
        "hardware": torch.cuda.get_device_name(engine.device) if gpu else platform.processor(),
        "threads": torch.get_num_threads(),
        "cuda": torch.version.cuda if gpu else None,
        "gpu_driver": _driver() if gpu else None,
        "model": args.model,
        "revision": revisions[0] if revisions else None,
        "weight_bytes": (path / "model.safetensors").stat().st_size,
        "dtype": "float32",
        "quantization": None,
        "batch": 1,
        "cache": args.cache,
        "prompt_len": args.prompt_len,
        "generation_len_requested": args.max_new_tokens,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "seed": 42,
        "notes": "perf_counter, cyclic IDs from zero, EOS off, nearest-rank p95. RSS not sampled.",
    }
    samples = []
    report = {"metadata": info, "samples": samples, "status": "running"}
    try:
        for i in range(args.warmup + args.repeats):
            resident = peak = reserved = None
            if gpu:
                torch.cuda.synchronize(engine.device)
                torch.cuda.reset_peak_memory_stats(engine.device)
                resident = torch.cuda.memory_allocated(engine.device)
            tokens, stats = greedy(
                engine.model, prompt, args.max_new_tokens, None, use_kv_cache=args.cache
            )
            if gpu:
                peak = torch.cuda.max_memory_allocated(engine.device)
                reserved = torch.cuda.max_memory_reserved(engine.device)
            if tokens != report.setdefault("ids", tokens) or len(tokens) != args.max_new_tokens:
                raise RuntimeError("greedy IDs or output count changed between trials")
            if i >= args.warmup:
                samples.append(
                    {
                        "prefill_ms": stats.prefill_ms,
                        "ttft_ms": stats.ttft_ms,
                        "decode_ms": stats.decode_ms,
                        "total_ms": stats.total_ms,
                        "decode_tps": stats.decode_tokens_per_second,
                        "total_tps": 1000 * len(tokens) / stats.total_ms
                        if stats.total_ms
                        else None,
                        "resident_allocated_bytes": resident,
                        "peak_allocated_bytes": peak,
                        "peak_reserved_bytes": reserved,
                        "cpu_rss": None,
                    }
                )
        summary = {"generation_len_actual": len(report["ids"])}
        for key in samples[0]:
            values = sorted(s[key] for s in samples if s[key] is not None)
            summary["median_" + key] = median(values) if values else None
            summary["p95_" + key] = values[math.ceil(len(values) * 0.95) - 1] if values else None
        report.update(summary=summary, status="complete")
        with base.with_suffix(".csv").open("x", newline="", encoding="utf-8") as f:
            row = info | summary
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        with base.with_suffix(".json").open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    rate = summary["median_decode_tps"]
    speed = f"{rate:.2f} tok/s" if rate is not None else "N/A"
    print(f"{engine.device}  median total {summary['median_total_ms']:.2f} ms  decode {speed}")
    print(base.with_suffix(".json"))
    print(base.with_suffix(".csv"))


def main(argv: list[str] | None = None) -> None:
    """Run the installed console command."""
    root = parser()
    args = root.parse_args(argv)
    if args.command == "bench":
        if args.warmup < 2 or args.repeats < 5:
            root.error("bench requires at least 2 warmups and 5 repeats")
        if min(args.prompt_len, args.max_new_tokens) < 1:
            root.error("bench requires positive prompt and output lengths")
        torch.manual_seed(42)
    elif args.max_new_tokens < 0 or not args.prompt:
        root.error("generate requires a nonempty prompt and nonnegative output length")
    try:
        engine = InferenceEngine.from_pretrained(
            args.model, device=args.device, use_kv_cache=args.cache
        )
        if args.command == "bench":
            benchmark(engine, args)
        else:
            result = engine.generate(args.prompt, args.max_new_tokens)
            if args.json:
                print(
                    json.dumps(
                        {"device": str(engine.device), "cache": args.cache, **asdict(result)}
                    )
                )
            else:
                print(result.text)
    except (ValueError, OSError, RuntimeError) as exc:
        root.error(str(exc))
