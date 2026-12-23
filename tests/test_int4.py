"""Packed signed codes, group reconstruction and local artifact checks."""

from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_model

from infergrain import InferenceEngine
from infergrain.config import GPT2Config
from infergrain.models.gpt2 import GPT2
from infergrain.quantization.int4 import (
    Int4Linear,
    dequantize,
    load_int4,
    pack,
    quantize,
    quantize_model,
    save_int4,
    unpack,
)


def test_all_signed_codes_and_order():
    codes = torch.arange(-8, 8, dtype=torch.int8).reshape(2, 8)
    packed = pack(codes)
    assert packed.tolist() == [[0x98, 0xBA, 0xDC, 0xFE], [0x10, 0x32, 0x54, 0x76]]
    assert torch.equal(unpack(packed, 8), codes)
    assert pack(torch.tensor([[-7, 4, 7]], dtype=torch.int8)).tolist() == [[0x49, 7]]


@pytest.mark.parametrize("width,group", [(1, 1), (5, 3), (7, 3), (13, 4), (33, 32)])
def test_groups(width, group):
    w = torch.linspace(-1, 1, width).repeat(2, 1)
    w[0].zero_()
    codes, scales = quantize(w, group)
    count = (width + group - 1) // group
    assert codes.shape == (2, (count * group + 1) // 2)
    assert scales.shape == (2, count) and torch.all(scales[0] == 1)
    assert not unpack(codes, count * group)[:, width:].any()
    actual = dequantize(codes, scales, width, group)
    assert actual.shape == w.shape
    assert ((actual - w).abs() <= scales.repeat_interleave(group, 1)[:, :width] / 2 + 1e-6).all()
    assert torch.equal(quantize(w, group)[0], codes)


def test_invalid_formats():
    for value in (-9, 8):
        with pytest.raises(ValueError):
            pack(torch.tensor([[value]], dtype=torch.int8))
    for group in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            quantize(torch.ones(2, 2), group)
    with pytest.raises(ValueError):
        quantize(torch.tensor([[float("nan")]]), 2)
    with pytest.raises(ValueError):
        unpack(torch.tensor([[0xFF]], dtype=torch.uint8), 1)
    codes, scales = quantize(torch.ones(2, 5), 3)
    for bad in (scales.double(), scales * 0, scales[:1], scales * float("inf")):
        with pytest.raises(ValueError):
            dequantize(codes, bad, 5, 3)
    with pytest.raises(ValueError):
        dequantize(codes.float(), scales, 5, 3)
    codes[0, -1] = 0x77
    with pytest.raises(ValueError):
        dequantize(codes, scales, 5, 3)


def test_snapshot(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        model = GPT2(GPT2Config())
    inputs = torch.tensor([[1, 2, 3]])
    original = model(inputs)
    small = quantize_model(model, group_size=5)
    assert torch.equal(model(inputs), original)
    assert small.lm_head.weight is small.wte.weight
    assert sum(isinstance(m, Int4Linear) for m in small.modules()) == 8
    logits = small(inputs)
    assert logits.shape == original.shape and torch.isfinite(logits).all()
    path = tmp_path / "tiny.safetensors"
    save_int4(small, path, revision="test")
    restored = load_int4(model, path, revision="test")
    assert torch.equal(restored(inputs), logits)
    with safe_open(path, framework="pt") as snapshot:
        metadata = snapshot.metadata()["infergrain"]
    legacy = tmp_path / "legacy.safetensors"
    save_model(small, str(legacy), metadata={"nanoinfer": metadata})
    assert torch.equal(load_int4(model, legacy, revision="test")(inputs), logits)
    with pytest.raises(ValueError):
        load_int4(model, path, revision="wrong")
    small.h[0].attn.c_attn.codes[0, 0] = 8
    save_int4(small, path, revision="test")
    with pytest.raises(ValueError, match="reserved"):
        load_int4(model, path, revision="test")
    save_model(small, str(path), metadata={"infergrain": "{}"})
    with pytest.raises(ValueError):
        load_int4(model, path, revision="test")


@pytest.mark.integration
def test_pretrained_int4():
    path = Path("weights/gpt2")
    if not (path / "model.safetensors").is_file():
        pytest.skip("requires local GPT-2 checkpoint")
    engine = InferenceEngine.from_pretrained(path, device="cpu")
    engine.model = quantize_model(engine.model)
    assert sum(isinstance(m, Int4Linear) for m in engine.model.modules()) == 48
    prompt = [1, 2, 3]
    expected = engine.generate_ids(prompt, 4, stop_on_eos=False)
    engine.use_kv_cache = True
    assert engine.generate_ids(prompt, 4, stop_on_eos=False).token_ids == expected.token_ids
