"""Fixed Phase 2A CPU comparison. Run from the repository root with local weights."""

import csv
import json
import platform
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

import torch
import transformers

from infergrain import InferenceEngine


def main() -> None:
    """Alternate paired trials, checking every generated ID before reporting times."""
    torch.manual_seed(42)
    torch.set_num_threads(4)
    path = Path("weights/gpt2")
    engine = InferenceEngine.from_pretrained(path, device="cpu")
    stamp = datetime.now(UTC)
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
    metadata = {
        "timestamp": stamp.isoformat(),
        "git": git,
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": cpu,
        "threads": torch.get_num_threads(),
        "model": "openai-community/gpt2",
        "weight_bytes": (path / "model.safetensors").stat().st_size,
        "backend": "InferGrain CPU eager",
        "dtype": "float32",
        "quantization": None,
        "seed": 42,
        "warmup": 2,
        "repeats": 5,
        "generation_len_requested": 16,
        "peak_allocated_bytes": None,
        "peak_reserved_bytes": None,
        "cpu_rss": None,
        "notes": "CPU only, RSS unmeasured. perf_counter, EOS disabled, nearest-rank p95.",
    }
    revision = path / ".cache/huggingface/download/model.safetensors.metadata"
    metadata["revision"] = revision.read_text().splitlines()[0] if revision.exists() else None
    samples = []
    summaries = []
    for length in (16, 128):
        prompt = list(range(length))
        expected = None
        for trial in range(7):
            for enabled in (False, True) if trial % 2 == 0 else (True, False):
                engine.use_kv_cache = enabled
                result = engine.generate_ids(prompt, 16, stop_on_eos=False)
                if expected is None:
                    expected = result.token_ids
                if len(result.token_ids) != 16 or result.token_ids != expected:
                    raise RuntimeError(f"greedy mismatch at {length=} {trial=} {enabled=}")
                if trial >= 2:
                    stats = asdict(result.stats)
                    stats["decode_tps"] = stats.pop("decode_tokens_per_second")
                    stats["total_tps"] = 16000 / stats["total_ms"]
                    samples.append(
                        dict(stats, cache=enabled, trial=trial - 2, ids=result.token_ids)
                    )
        for enabled in (False, True):
            rows = [s for s in samples if s["prompt_tokens"] == length and s["cache"] == enabled]
            summary = {"prompt_len": length, "cache": enabled, "generation_len_actual": 16}
            for metric in (
                "prefill_ms",
                "ttft_ms",
                "decode_ms",
                "total_ms",
                "decode_tps",
                "total_tps",
            ):
                values = [row[metric] for row in rows]
                summary[f"median_{metric}"] = median(values)
                summary[f"p95_{metric}"] = max(values)  # nearest rank, five samples
            summaries.append(summary)
            print(summary, flush=True)

    folder = Path("benchmarks/results")
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / stamp.strftime("phase2a-%Y%m%dT%H%M%SZ")
    output.with_suffix(".json").write_text(
        json.dumps({"metadata": metadata, "samples": samples}, indent=2), encoding="utf-8"
    )
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metadata) + list(summaries[0]))
        writer.writeheader()
        writer.writerows(metadata | summary for summary in summaries)
    print(output)


if __name__ == "__main__":
    main()
