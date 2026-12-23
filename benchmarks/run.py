"""Offline Phase 2B CPU CLI. Run with python -m benchmarks.run."""

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import psutil
import torch
import transformers
from transformers import GPT2LMHeadModel

from benchmarks.compare import PASSAGES, PROMPTS, evaluate, measure
from infergrain import InferenceEngine

METRICS = ("prefill_ms", "ttft_ms", "decode_ms", "total_ms", "decode_tps", "total_tps", "cpu_rss")
MODEL = Path("weights/gpt2")


def summarize(samples: list[dict]) -> dict:
    """Nearest-rank p95, with undefined rates kept null."""
    summary = {}
    for name in METRICS:
        values = sorted(s[name] for s in samples if s[name] is not None)
        summary[f"median_{name}"] = median(values) if values else None
        summary[f"p95_{name}"] = values[math.ceil(0.95 * len(values)) - 1] if values else None
    return summary


def arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", nargs="+", type=int, default=[16, 64, 128, 256])
    parser.add_argument("--outputs", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.warmup < 2 or args.repeats < 5 or min(*args.prompts, *args.outputs, args.threads) < 1:
        parser.error("positive lengths/threads, at least 2 warmups and 5 repeats required")
    for group in (args.prompts, args.outputs):
        if len(set(group)) != len(group):
            parser.error("duplicate lengths")
    return args


def metadata(args) -> dict:
    cpu = platform.processor()
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    git = "uncommitted"
    if Path(".git").exists() and not subprocess.check_output(["git", "status", "--porcelain"]):
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    rev = MODEL / ".cache/huggingface/download/model.safetensors.metadata"
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "git": git,
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": cpu,
        "threads": args.threads,
        "gpu_driver": None,
        "cuda": None,
        "model": "openai-community/gpt2",
        "revision": rev.read_text().splitlines()[0] if rev.exists() else None,
        "weight_bytes": (MODEL / "model.safetensors").stat().st_size,
        "dtype": "float32",
        "batch": 1,
        "quantization": None,
        "seed": 42,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "peak_allocated_bytes": None,
        "peak_reserved_bytes": None,
        "corpus_sha256": hashlib.sha256("\n".join(PASSAGES).encode()).hexdigest(),
        "notes": "CPU eager, no GPU metrics. RSS bytes after trial with both models resident. "
        "perf_counter, prompt IDs range(length), no EOS stop. Nearest-rank p95.",
    }


def save(base: Path, report: dict) -> None:
    """Flush completed workloads so long runs retain intermediate results."""
    tmp = base.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(base.with_suffix(".json"))
    rows = [report["metadata"] | case["config"] | case["summary"] for case in report["cases"]]
    if rows:
        with base.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def workload(models: dict, args, length: int, count: int, quality: list[dict]) -> list[dict]:
    """Rotate order across trials. All four variants must emit identical IDs."""
    process = psutil.Process()
    prompt = list(range(length))
    variants = [(name, cache) for name in models for cache in (False, True)]
    samples = {key: [] for key in variants}
    expected = None
    for trial in range(args.warmup + args.repeats):
        start = trial % len(variants)
        for name, cache in variants[start:] + variants[:start]:
            row = measure(models[name], name, cache, prompt, count)
            if expected is None:
                expected = row["ids"]
            if len(row["ids"]) != count or row["ids"] != expected:
                raise ValueError(
                    f"ID mismatch {length=} {count=} {name=} {cache=} {trial=}: "
                    f"{row['ids']} vs {expected}"
                )
            if trial >= args.warmup:
                row.update(cpu_rss=process.memory_info().rss, trial=trial - args.warmup)
                samples[name, cache].append(row)
    cases = []
    for (name, cache), rows in samples.items():
        check = next(q for q in quality if (q["backend"], q["cache"]) == (name, cache))
        config = {
            "backend": name,
            "cache": cache,
            "prompt_len": length,
            "generation_len_requested": count,
            "generation_len_actual": len(expected),
            "ppl": check["ppl"],
            "max_abs": check["max_abs"],
            "mean_abs": check["mean_abs"],
        }
        cases.append({"config": config, "samples": rows, "summary": summarize(rows)})
    return cases


def main() -> None:
    args = arguments()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    folder = Path("benchmarks/results")
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / datetime.now(UTC).strftime("phase2b-%Y%m%dT%H%M%S%fZ")
    print(base, flush=True)
    report = {
        "status": "running",
        "settings": vars(args),
        "cases": [],
        "skipped": [],
        "passages": PASSAGES,
        "prompts": PROMPTS,
        "load_ms": {},
    }
    try:
        report["metadata"] = metadata(args)
        start = perf_counter()
        engine = InferenceEngine.from_pretrained(MODEL, device="cpu")
        report["load_ms"]["InferGrain_with_tokenizer"] = (perf_counter() - start) * 1000
        start = perf_counter()
        hf = (
            GPT2LMHeadModel.from_pretrained(
                MODEL, local_files_only=True, use_safetensors=True, attn_implementation="eager"
            )
            .cpu()
            .float()
            .eval()
        )
        report["load_ms"]["HF_model_only"] = (perf_counter() - start) * 1000
        models = {"HF": hf, "InferGrain": engine.model}
        report["quality"] = evaluate(models, engine.tokenizer)
        save(base, report)
        for count in args.outputs:
            for length in args.prompts:
                if length + count > engine.model.config.positions:
                    report["skipped"].append(f"{length}+{count} exceeds context")
                    continue
                print(f"prompt={length} output={count}", flush=True)
                cases = workload(models, args, length, count, report["quality"])
                report["cases"].extend(cases)
                save(base, report)
                print(f"{len(report['cases'])} configurations complete", flush=True)
        if not report["cases"]:
            raise ValueError("no requested workload fits the context")
        report["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        save(base, report)


if __name__ == "__main__":
    main()
