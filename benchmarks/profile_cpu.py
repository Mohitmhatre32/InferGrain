"""Phase 4 CPU diagnostic. Compare repeated INT4 expansion with one-time expansion."""

from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import psutil
import torch
from torch import nn

from benchmarks.compare import measure
from benchmarks.run import MODEL, arguments, metadata, save, summarize
from infergrain import InferenceEngine
from infergrain.cache.kv import KVCache
from infergrain.models.gpt2 import GPT2
from infergrain.quantization import int4
from infergrain.quantization.int8 import storage_bytes


def expand_once(model: GPT2) -> GPT2:
    """Build a benchmark-only FP32 copy with exactly the INT4 reconstruction error."""
    result = deepcopy(model)
    for name, layer in list(result.named_modules()):
        if isinstance(layer, int4.Int4Linear):
            weight = int4.dequantize(layer.codes, layer.scales, layer.width, layer.group_size)
            linear = nn.Linear(layer.width, weight.size(0), bias=False, device="meta")
            linear.weight = nn.Parameter(weight, requires_grad=False)
            if layer.bias is not None:
                linear.bias = nn.Parameter(layer.bias, requires_grad=False)
            result.set_submodule(name, linear)
    return result.eval()


@torch.inference_mode()
def profile_step(model: GPT2, prompt: torch.Tensor) -> dict:
    """Trace one warm cached decode. Nested operator durations are not additive."""
    cache = KVCache()
    next_id = model(prompt, cache=cache)[:, -1].argmax(-1, keepdim=True)
    restore = int4._restore

    def annotated(*args):
        with torch.profiler.record_function("int4_reconstruct"):
            return restore(*args)

    with (
        patch.object(int4, "_restore", annotated),
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace,
        torch.profiler.record_function("decode_step"),
    ):
        model(next_id, cache=cache)
    return {
        e.key: {
            "calls": e.count,
            "self_us": e.self_cpu_time_total,
            "inclusive_us": e.cpu_time_total,
        }
        for e in trace.key_averages()
    }


@torch.inference_mode()
def compare(models: dict[str, GPT2], warmup: int, repeats: int) -> list[dict]:
    """Alternate timing order, with correctness checks outside timed regions."""
    prompt = torch.arange(16, dtype=torch.long).unsqueeze(0)
    layers = {name: model.h[0].mlp.c_fc for name, model in models.items()}
    x = torch.linspace(-1, 1, models["packed"].config.width).view(1, 1, -1)
    torch.testing.assert_close(layers["packed"](x), layers["expanded"](x), atol=0, rtol=0)
    baseline = models["packed"](prompt)
    expanded = models["expanded"](prompt)
    torch.testing.assert_close(baseline, expanded, atol=0, rtol=0)
    diff = (baseline - expanded).abs()
    samples = {name: [] for name in models}
    process = psutil.Process()
    expected = None
    for trial in range(warmup + repeats):
        for name in list(models)[:: (-1 if trial % 2 else 1)]:
            layer = layers[name]
            start = perf_counter()
            for _ in range(10):
                layer(x)
            layer_ms = (perf_counter() - start) * 1000 / 10
            row = measure(models[name], "InferGrain", True, prompt[0].tolist(), 16)
            if expected is None:
                expected = row["ids"]
            if len(row["ids"]) != 16 or row["ids"] != expected:
                raise ValueError(f"greedy mismatch at {trial=} {name=}")
            if trial >= warmup:
                row.update(
                    trial=trial - warmup, cpu_rss=process.memory_info().rss, layer_ms=layer_ms
                )
                samples[name].append(row)

    cases = []
    for name, model in models.items():
        rows = samples[name]
        times = [r["layer_ms"] for r in rows]
        config = {
            "backend": "InferGrain",
            "cache": True,
            "variant": name,
            "prompt_len": 16,
            "generation_len_requested": 16,
            "generation_len_actual": len(expected),
            "storage_bytes": storage_bytes(model),
            "max_abs": diff.max().item(),
            "mean_abs": diff.mean().item(),
        }
        summary = summarize(rows)
        summary.update(median_layer_ms=median(times), p95_layer_ms=max(times))
        cases.append({"config": config, "summary": summary, "samples": rows})
    return cases


def main() -> None:
    args = arguments(["--prompts", "16", "--outputs", "16"])
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    folder = Path("benchmarks/results")
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / datetime.now(UTC).strftime("cpu-profile-%Y%m%dT%H%M%S%fZ")
    info = metadata(args)
    info.update(
        quantization="INT4 group 32, FP32 compute",
        notes="CPU eager, perf_counter, prompt IDs 0..15, EOS disabled. Both models resident. "
        "Layer samples average ten calls. Five-sample p95 is max. Source checkpoint bytes.",
    )
    report = {"metadata": info, "cases": [], "status": "running"}
    print(base, flush=True)
    try:
        packed = int4.quantize_model(InferenceEngine.from_pretrained(MODEL, device="cpu").model)
        models = {"packed": packed, "expanded": expand_once(packed)}
        report["cases"] = compare(models, args.warmup, args.repeats)
        save(base, report)
        prompt = torch.arange(16).unsqueeze(0)
        report["profiles"] = {k: profile_step(m, prompt) for k, m in models.items()}
        report["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        save(base, report)


if __name__ == "__main__":
    main()
