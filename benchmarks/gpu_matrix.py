"""Phase 4D matched InferGrain and Hugging Face trials, embedded into Colab."""

import csv
import inspect
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import psutil
import torch

from infergrain.generation import greedy

LENGTHS = (16, 64, 128, 256, 512)
OUTPUTS = (16, 32, 64)
MODES = (("HF", False), ("InferGrain", False), ("HF", True), ("InferGrain", True))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def hf_greedy(model, prompt, count, cached):
    """Mirror InferGrain's explicit greedy selection, synchronization and timing boundaries."""
    device = model.device
    inputs = torch.tensor([prompt], device=device, dtype=torch.long)
    cache_key = (
        "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    )
    past = None
    tokens = []
    sync(device)
    start = perf_counter()
    for step in range(count):
        result = model(inputs, use_cache=cached, **{cache_key: past})
        if step == 0:
            sync(device)
            prefill = perf_counter()
        new_id = result.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(new_id.item())
        if step == 0:
            first = perf_counter()
        if cached:
            past = getattr(result, cache_key)
            if past is None:
                raise RuntimeError("HF did not return a cache")
        del result
        if step + 1 < count:
            inputs = new_id if cached else torch.cat((inputs, new_id), dim=1)
    sync(device)
    end = perf_counter()
    return (
        tokens,
        (prefill - start) * 1000,
        (first - start) * 1000,
        (end - first) * 1000,
        (end - start) * 1000,
    )


def trial(models, mode, prompt, count):
    name, cached = mode
    model = models[name]
    device = next(model.parameters()).device
    resident = peak = reserved = None
    if device.type == "cuda":
        sync(device)
        torch.cuda.reset_peak_memory_stats(device)
        resident = torch.cuda.memory_allocated(device)
    if name == "HF":
        tokens, prefill, first, decode, total = hf_greedy(model, prompt, count, cached)
    else:
        tokens, stats = greedy(model, prompt, count, None, use_kv_cache=cached)
        prefill, first = stats.prefill_ms, stats.ttft_ms
        decode, total = stats.decode_ms, stats.total_ms
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
    if len(tokens) != count:
        raise ValueError("unexpected generation length")
    return tokens, {
        "prefill_ms": prefill,
        "ttft_ms": first,
        "decode_ms": decode,
        "total_ms": total,
        "decode_tps": (count - 1) * 1000 / decode if count > 1 and decode else None,
        "total_tps": count * 1000 / total,
        "resident_allocated_bytes": resident,
        "peak_allocated_bytes": peak,
        "peak_reserved_bytes": reserved,
        "extra_peak_bytes": peak - resident if peak is not None else None,
        "cpu_rss": psutil.Process().memory_info().rss,
    }


@torch.inference_mode()
def parity(models, prompt, count):
    """Check prompt scores and capture actual IDs, including any near-tie divergence."""
    ids = torch.tensor([prompt], device=models["HF"].device)
    ref = models["HF"](ids, use_cache=False).logits
    actual = models["InferGrain"](ids)
    err = (ref - actual).abs()
    result = {
        "max_abs": err.max().item(),
        "mean_abs": err.mean().item(),
        "close": torch.allclose(ref, actual, rtol=1e-4, atol=1e-4),
    }
    del ref, actual, err
    runs = [trial(models, mode, prompt, count)[0] for mode in MODES]
    result["ids_by_mode"] = runs
    result["same_ids"] = all(tokens == runs[0] for tokens in runs)
    if not result["same_ids"]:
        pos = next(i for i, group in enumerate(zip(*runs, strict=True)) if len(set(group)) > 1)
        prefix = torch.tensor([prompt + runs[0][:pos]], device=ids.device)
        result["first_difference"] = pos
        result["uncached_top2"] = {}
        for name, scores in (
            ("HF", models["HF"](prefix, use_cache=False).logits),
            ("InferGrain", models["InferGrain"](prefix)),
        ):
            values, indices = scores[0, -1].topk(2)
            result["uncached_top2"][name] = [indices.tolist(), values.tolist()]
    return result


def workload(models, length, count, expected):
    """Two warmups, five measured repeats, rotating order across all four modes."""
    prompt = list(range(length))
    rows = {m: [] for m in MODES}
    for i in range(7):
        offset = i % 4
        for mode in MODES[offset:] + MODES[:offset]:
            tokens, sample = trial(models, mode, prompt, count)
            if tokens != expected[MODES.index(mode)]:
                raise ValueError(f"non-deterministic IDs {mode=} {length=} {count=}: {tokens}")
            if i >= 2:
                rows[mode].append(sample)
    cases = []
    for (name, cached), samples in rows.items():
        summary = {
            "backend": name,
            "cache": cached,
            "prompt_len": length,
            "generation_len_requested": count,
            "generation_len_actual": count,
            "same_ids": all(t == expected[0] for t in expected),
        }
        for k in samples[0]:
            values = [s[k] for s in samples if s[k] is not None]
            summary["median_" + k] = median(values) if values else None
            summary["p95_" + k] = max(values) if values else None
        cases.append({"summary": summary, "samples": samples})
    return cases


def write_report(folder: Path, report: dict) -> None:
    tmp = folder / "results.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(folder / "results.json")
    rows = [report["metadata"] | c["summary"] for c in report["cases"]]
    if rows:
        with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run_matrix(models, report, folder):
    """Retain every complete workload across reruns in the same kernel."""
    done = {
        (c["summary"]["prompt_len"], c["summary"]["generation_len_actual"]) for c in report["cases"]
    }
    report["status"] = "running"
    report.pop("error", None)
    try:
        for length in LENGTHS:
            for count in OUTPUTS:
                if (length, count) in done:
                    continue
                print(f"Running {length} prompt / {count} output", flush=True)
                check = parity(models, list(range(length)), count)
                report["workloads"][f"{length}/{count}"] = check
                write_report(folder, report)
                cases = workload(models, length, count, check["ids_by_mode"])
                report["cases"].extend(cases)
                write_report(folder, report)
                print(len(report["cases"]), "configurations saved", flush=True)
        checks = report["checks"] + list(report["workloads"].values())
        report["status"] = (
            "PASS" if all(c["close"] and c["same_ids"] for c in checks) else "REVIEW parity"
        )
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="incomplete", error=repr(exc))
        raise
    finally:
        write_report(folder, report)
    print(report["status"], len(report["cases"]), "configurations")
