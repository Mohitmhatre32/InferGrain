"""Weight-only CPU tests using tiny, locally initialized layers."""

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_model
from torch.nn import functional as F

from infergrain import InferenceEngine
from infergrain.config import GPT2Config
from infergrain.models.gpt2 import GPT2
from infergrain.quantization.int8 import (
    Int8Linear,
    dequantize,
    quantize,
    quantize_model,
    save_int8,
    storage_bytes,
)


def test_rows():
    w = torch.tensor([[0.0, 0.0, 0.0], [3.0, 3.0, 3.0], [-1.0, 0.25, 1.0], [-2.0, -2.0, -2.0]])
    codes, scales = quantize(w)
    assert codes.dtype == torch.int8 and scales.dtype == torch.float32
    assert scales.shape == (4, 1) and scales[0].item() == 1
    assert codes.tolist() == [[0] * 3, [127] * 3, [-127, 32, 127], [-127] * 3]
    assert torch.all((w - dequantize(codes, scales)).abs() <= scales / 2)
    for a, b in zip((codes, scales), quantize(w), strict=True):
        assert torch.equal(a, b)


def test_extremes():
    large = torch.finfo(torch.float32).max
    tiny = torch.nextafter(torch.tensor(0.0), torch.tensor(1.0)).item()
    w = torch.tensor([[-large, large], [-tiny, tiny]])
    codes, scales = quantize(w)
    assert (scales > 0).all()
    restored = dequantize(codes, scales)
    assert torch.isfinite(restored).all()
    torch.testing.assert_close(restored, w, atol=0, rtol=1e-6)


@pytest.mark.parametrize(
    "x",
    [
        torch.ones(3),
        torch.empty(0, 2),
        torch.ones(2, 3).half(),
        torch.tensor([[float("nan")]]),
        torch.tensor([[float("inf")]]),
    ],
)
def test_bad_weights(x):
    with pytest.raises(ValueError):
        quantize(x)


def test_tiny_model(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = GPT2(GPT2Config())
    ids = torch.tensor([[1, 2, 3]])
    original = model(ids)
    smaller = quantize_model(model)
    assert torch.equal(model(ids), original)
    assert smaller.wte.weight is smaller.lm_head.weight
    assert smaller.wte.weight is not model.wte.weight
    assert sum(isinstance(m, Int8Linear) for m in smaller.modules()) == 8
    layer = smaller.h[0].attn.c_attn
    x = torch.ones(1, 3, 32)
    assert torch.equal(layer.bias, model.h[0].attn.c_attn.bias)
    torch.testing.assert_close(
        layer(x), F.linear(x, layer.codes.float() * layer.scales, layer.bias)
    )
    assert storage_bytes(smaller) == storage_bytes(model) - 2 * (12 * 32 * 32 * 3 - 9 * 32 * 4)
    actual = smaller(ids)
    assert actual.shape == original.shape and torch.isfinite(actual).all()
    assert (actual - original).abs().mean() < 0.01
    engines = [InferenceEngine(smaller, 63, use_kv_cache=c) for c in (False, True)]
    assert (
        engines[0].generate_ids([1, 2], 6).token_ids == engines[1].generate_ids([1, 2], 6).token_ids
    )
    path = tmp_path / "tiny.safetensors"
    save_int8(smaller, path, revision="local-test")
    with safe_open(path, framework="pt") as f:
        meta = json.loads(f.metadata()["infergrain"])
    assert meta["revision"] == "local-test"
    assert meta["layers"]["h.0.attn.c_attn"]["original_shape"] == [96, 32]
    other = quantize_model(model)
    other.h[0].attn.c_attn.codes.zero_()
    load_model(other, path)
    assert torch.equal(other(ids), actual)


@pytest.mark.integration
def test_local_gpt2_int8():
    path = Path("weights/gpt2")
    if not (path / "model.safetensors").is_file():
        pytest.skip("requires local GPT-2 checkpoint")
    engine = InferenceEngine.from_pretrained(path, device="cpu")
    smaller = quantize_model(engine.model)
    assert sum(isinstance(m, Int8Linear) for m in smaller.modules()) == 48
    assert storage_bytes(smaller) < storage_bytes(engine.model)
    assert smaller.lm_head.weight is smaller.wte.weight
    ids = torch.tensor([[1, 2, 3, 4]])
    logits = smaller(ids)
    assert logits.shape == (1, 4, 50257)
    assert torch.isfinite(logits).all()
    baseline = InferenceEngine(smaller, engine.eos_id)
    cached = InferenceEngine(smaller, engine.eos_id, use_kv_cache=True)
    assert baseline.generate_ids([1, 2], 4).token_ids == cached.generate_ids([1, 2], 4).token_ids
