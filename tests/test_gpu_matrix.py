"""CPU rehearsal of the Colab runner using miniature local models."""

import csv
import json

import torch
from transformers import GPT2Config as HFConfig
from transformers import GPT2LMHeadModel

from benchmarks import gpu_matrix as matrix
from infergrain.config import GPT2Config
from infergrain.loader import load_weights
from infergrain.models.gpt2 import GPT2


def test_matrix(tmp_path, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        hf = GPT2LMHeadModel(
            HFConfig(
                vocab_size=64,
                n_positions=32,
                n_embd=32,
                n_head=4,
                n_layer=2,
                eos_token_id=63,
                bos_token_id=63,
                attn_implementation="eager",
            )
        ).eval()
        nano = GPT2(GPT2Config())
    load_weights(nano, hf.state_dict())
    models = {"InferGrain": nano, "HF": hf}
    assert len(matrix.LENGTHS) * len(matrix.OUTPUTS) * len(matrix.MODES) == 60
    monkeypatch.setattr(matrix, "LENGTHS", (4,))
    monkeypatch.setattr(matrix, "OUTPUTS", (3,))
    report = {"metadata": {}, "cases": [], "checks": [], "workloads": {}}
    matrix.run_matrix(models, report, tmp_path)
    assert report["status"] == "PASS"
    matrix.run_matrix(models, report, tmp_path)
    assert len(report["cases"]) == 4
    assert json.loads((tmp_path / "results.json").read_text()) == report
    with (tmp_path / "summary.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 4
    for case in report["cases"]:
        assert len(case["samples"]) == 5
        assert case["summary"]["median_peak_allocated_bytes"] is None
        for s in case["samples"]:
            assert s["decode_tps"] == 2000 / s["decode_ms"]
            assert s["total_tps"] == 3000 / s["total_ms"]
