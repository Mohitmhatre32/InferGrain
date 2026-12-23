"""Matched CPU weight-only comparison in separate processes with a local snapshot."""

import gc
import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import psutil
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from benchmarks.compare import PASSAGES, PROMPTS, measure
from benchmarks.run import MODEL, arguments, metadata, save, summarize
from infergrain import InferenceEngine
from infergrain.quantization import int4
from infergrain.quantization.int8 import Int8Linear, quantize_model, save_int8, storage_bytes


@torch.inference_mode()
def quality(engine: InferenceEngine, baseline: Path, converted: bool) -> dict:
    """Compare identical passage contexts and separately generated natural continuations."""
    logits = {}
    loss = 0.0
    targets = 0
    lengths = []
    for i, text in enumerate(PASSAGES):
        ids = engine.tokenizer.encode(text, add_special_tokens=False, return_tensors="pt")
        scores = engine.model(ids)[0]
        logits[str(i)] = scores
        loss += F.cross_entropy(scores[:-1].float(), ids[0, 1:], reduction="sum").item()
        targets += ids.size(1) - 1
        lengths.append(ids.size(1))
    current = torch.cat(list(logits.values()))
    if converted:
        reference = torch.cat(list(load_file(baseline).values()))
    else:
        save_file(logits, baseline)
        reference = current
    diff = (current - reference).abs()
    matches = current.argmax(-1) == reference.argmax(-1)
    margins = reference.topk(2).values
    return {
        "windows": lengths,
        "targets": targets,
        "nll": loss / targets,
        "ppl": math.exp(loss / targets),
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "matching_top1": matches.sum().item(),
        "changed_positions": (~matches).nonzero().flatten().tolist(),
        "fp32_margins_at_changes": (margins[:, 0] - margins[:, 1])[~matches].tolist(),
        "natural_ids": [engine.generate(p, 8, stop_on_eos=False).token_ids for p in PROMPTS],
    }


def trial(mode: str, folder: Path, artifact: Path) -> None:
    """Release conversion state before warmup and sample process RSS outside the timer."""
    args = arguments(["--prompts", "16", "--outputs", "16"])
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    info = metadata(args)
    start = perf_counter()
    engine = InferenceEngine.from_pretrained(MODEL, device="cpu", use_kv_cache=True)
    load_ms = (perf_counter() - start) * 1000
    converted = mode in ("int8", "int4")
    conversion_ms = None
    if converted:
        start = perf_counter()
        convert = int4.quantize_model if mode == "int4" else quantize_model
        engine.model = convert(engine.model)
        conversion_ms = (perf_counter() - start) * 1000
        writer = int4.save_int4 if mode == "int4" else save_int8
        writer(engine.model, artifact, revision=info["revision"] or "local-unversioned")
    gc.collect()
    modules = [m for m in engine.model.modules() if isinstance(m, (Int8Linear, int4.Int4Linear))]
    config = {
        "backend": "InferGrain",
        "cache": True,
        "quantization": mode if converted else None,
        "prompt_len": 16,
        "generation_len_requested": 16,
        "generation_len_actual": 16,
        "storage_bytes": storage_bytes(engine.model),
        "weight_bytes": artifact.stat().st_size if converted else info["weight_bytes"],
        "code_bytes": sum(m.codes.nbytes for m in modules),
        "scale_bytes": sum(m.scales.nbytes for m in modules),
        "group_size": modules[0].group_size if mode == "int4" else None,
        "max_temp_weight_bytes": max(
            (
                m.scales.numel() * m.group_size * 4
                if isinstance(m, int4.Int4Linear)
                else m.codes.numel() * 4
                for m in modules
            ),
            default=0,
        ),
        "load_ms": load_ms,
        "conversion_ms": conversion_ms,
    }
    samples = []
    process = psutil.Process()
    for i in range(args.warmup + args.repeats):
        row = measure(engine.model, "InferGrain", True, list(range(16)), 16)
        if len(row["ids"]) != 16 or (samples and samples[0]["ids"] != row["ids"]):
            raise ValueError("unexpected output count or nondeterministic generation")
        if i >= args.warmup:
            row.update(trial=i - args.warmup, cpu_rss=process.memory_info().rss)
            samples.append(row)
    checks = quality(engine, folder / "baseline.safetensors", converted)
    case = {"config": config, "samples": samples, "summary": summarize(samples) | checks}
    (folder / f"{mode}.json").write_text(json.dumps(case))
    print(mode, config, case["summary"], flush=True)


def main(include_int4: bool = False) -> None:
    phase = "phase3b" if include_int4 else "phase3a"
    base = Path("benchmarks/results") / datetime.now(UTC).strftime(phase + "-%Y%m%dT%H%M%S%fZ")
    base.parent.mkdir(exist_ok=True, parents=True)
    artifact = base.with_suffix(".safetensors")
    info = metadata(arguments([]))
    info["notes"] = (
        "CPU eager FP32, cached, perf_counter, IDs 0..15, EOS disabled. "
        "Separate processes, RSS after trial, no GPU metrics. Nearest-rank p95."
    )
    report = {
        "metadata": info,
        "cases": [],
        "passages": PASSAGES,
        "prompts": PROMPTS,
        "artifact": str(artifact),
        "status": "running",
    }
    print(base, flush=True)
    try:
        with TemporaryDirectory() as tmp:
            modes = ("fp32", "int8", "int4") if include_int4 else ("fp32", "int8")
            for mode in modes:
                if mode == "int4":
                    artifact = base.with_suffix(".int4.safetensors")
                    report["int4_artifact"] = str(artifact)
                subprocess.run(
                    [sys.executable, "-m", "benchmarks.phase3a", mode, tmp, str(artifact)],
                    check=True,
                )
                report["cases"].append(json.loads((Path(tmp) / f"{mode}.json").read_text()))
                save(base, report)
        report["status"] = "complete"
    except subprocess.CalledProcessError as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        save(base, report)


if __name__ == "__main__":
    if sys.argv[1:] in ([], ["--int4"]):
        main(include_int4="--int4" in sys.argv)
    elif len(sys.argv) == 4 and sys.argv[1] in ("fp32", "int8", "int4"):
        trial(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit("usage: python -m benchmarks.phase3a [--int4]")
