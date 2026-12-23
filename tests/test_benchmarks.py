"""Offline Phase 2B tests with local random weights and deterministic timing data."""

import csv
import json
import math

import pytest
import torch
from transformers import GPT2Config as HFConfig
from transformers import GPT2LMHeadModel

from benchmarks import run
from benchmarks.compare import evaluate, measure
from infergrain.config import GPT2Config
from infergrain.loader import load_weights
from infergrain.models.gpt2 import GPT2


@pytest.fixture(scope="module")
def models():
    config = HFConfig(
        vocab_size=64,
        n_positions=32,
        n_embd=32,
        n_layer=2,
        n_head=4,
        bos_token_id=63,
        eos_token_id=63,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        hf = GPT2LMHeadModel(config).eval()
        nano = GPT2(GPT2Config())
    load_weights(nano, hf.state_dict())
    return {"HF": hf, "InferGrain": nano}


@pytest.mark.parametrize(
    "options",
    [
        ["--warmup", "1"],
        ["--repeats", "4"],
        ["--prompts", "0"],
        ["--outputs", "-1"],
        ["--threads", "0"],
        ["--outputs", "1", "1"],
    ],
)
def test_invalid_settings(options):
    with pytest.raises(SystemExit):
        run.arguments(options)


def test_percentiles_and_null():
    samples = [dict.fromkeys(run.METRICS, i) for i in range(20, 0, -1)]
    for sample in samples:
        sample["decode_tps"] = None
    summary = run.summarize(samples)
    assert summary["median_ttft_ms"] == 10.5
    assert summary["p95_ttft_ms"] == 19
    assert summary["median_decode_tps"] is summary["p95_decode_tps"] is None


@pytest.mark.parametrize("count", [1, 4])
def test_explicit_loops(models, count):
    expected = None
    for backend, model in models.items():
        for cache in (False, True):
            row = measure(model, backend, cache, [4, 3, 2], count)
            expected = expected or row["ids"]
            assert row["ids"] == expected
            assert row["generation_len_actual"] == count
            assert row["total_ms"] >= row["ttft_ms"] >= row["prefill_ms"] >= 0
            assert row["total_tps"] == pytest.approx(1000 * count / row["total_ms"])
            if count == 1:
                assert row["decode_tps"] is None and row["decode_ms"] == 0
            else:
                assert row["decode_tps"] == pytest.approx(3000 / row["decode_ms"])


@torch.inference_mode()
def test_quality_uses_every_valid_target(models):
    class Tokenizer:
        def encode(self, text, add_special_tokens, return_tensors=None):
            ids = list(range(len(text) % 7 + 3))
            return torch.tensor([ids]) if return_tensors else ids

    checks = evaluate(models, Tokenizer())
    assert len(checks) == 4
    losses = []
    for size in checks[0]["window_lengths"]:
        logits = models["InferGrain"](torch.arange(size)[None])[0].log_softmax(-1)
        losses.extend(-logits[i, i + 1].item() for i in range(size - 1))
    for row in checks:
        assert row["targets"] == len(losses)
        assert row["ppl"] == pytest.approx(math.exp(sum(losses) / len(losses)))


def test_workload_files_and_mismatch(monkeypatch, tmp_path):
    calls = []

    def fake(model, name, cache, prompt, count):
        calls.append((name, cache))
        return {
            **dict.fromkeys(run.METRICS, len(calls)),
            "ids": [1] * count,
            "generation_len_actual": count,
        }

    monkeypatch.setattr(run, "measure", fake)
    models = {"HF": None, "InferGrain": None}
    quality = [
        {"backend": name, "cache": cache, "ppl": 2, "max_abs": 0, "mean_abs": 0}
        for name in models
        for cache in [False, True]
    ]
    cases = run.workload(models, run.arguments([]), 4, 2, quality)
    assert len(calls) == 28 and len(cases) == 4
    assert all(len(case["samples"]) == 5 for case in cases)
    assert min(s["total_ms"] for case in cases for s in case["samples"]) == 9
    base = tmp_path / "report"
    run.save(base, {"metadata": {"device": "CPU"}, "cases": cases})
    assert json.loads(base.with_suffix(".json").read_text())["cases"] == cases
    with base.with_suffix(".csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 4 and rows[0]["device"] == "CPU"

    def mismatch(model, name, cache, prompt, count):
        return {"ids": [int(cache)] * count}

    monkeypatch.setattr(run, "measure", mismatch)
    with pytest.raises(ValueError, match="ID mismatch"):
        run.workload(models, run.arguments([]), 4, 2, quality)
