"""Offline correctness checks for the Phase 4 CPU diagnostic."""

import torch

from benchmarks.profile_cpu import compare, expand_once, profile_step
from infergrain.config import GPT2Config
from infergrain.models.gpt2 import GPT2
from infergrain.quantization.int4 import Int4Linear, quantize_model


def test_profile_comparison():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        packed = quantize_model(GPT2(GPT2Config()), group_size=5)
        expanded = expand_once(packed)
    assert isinstance(packed.h[0].mlp.c_fc, Int4Linear)
    assert isinstance(expanded.h[0].mlp.c_fc, torch.nn.Linear)
    assert expanded.wte.weight is expanded.lm_head.weight
    prompt = torch.tensor([[1, 2, 3]])
    assert profile_step(packed, prompt)["int4_reconstruct"]["calls"] == 8
    assert "int4_reconstruct" not in profile_step(expanded, prompt)
    cases = compare({"packed": packed, "expanded": expanded}, warmup=0, repeats=1)
    assert cases[0]["samples"][0]["ids"] == cases[1]["samples"][0]["ids"]
    for case in cases:
        assert case["config"]["max_abs"] == 0
        assert case["config"]["mean_abs"] == 0
        assert len(case["samples"][0]["ids"]) == 16
        assert case["summary"]["median_layer_ms"] >= 0
