"""Opt-in parity checks against a predownloaded, local GPT-2 Small snapshot."""

from pathlib import Path

import pytest
import torch
from transformers import GPT2LMHeadModel

from infergrain import InferenceEngine
from infergrain.cache.kv import KVCache

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def pretrained():
    path = Path("weights/gpt2")
    if not (path / "model.safetensors").is_file():
        pytest.skip("requires GPT-2 Small safetensors in weights/gpt2")
    engine = InferenceEngine.from_pretrained(path, device="cpu")
    reference = (
        GPT2LMHeadModel.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="eager",
        )
        .cpu()
        .float()
        .eval()
    )
    assert engine.model.lm_head.weight is engine.model.wte.weight
    return engine, reference


@pytest.mark.parametrize(
    "prompt",
    [
        "The capital of France is",
        "2 + 2 =",
        "Hello, world!\nHow are you?",
    ],
)
@torch.inference_mode()
def test_pretrained(pretrained, prompt):
    engine, reference = pretrained
    ids = engine.tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
    actual = engine.model(ids)
    expected = reference(ids, use_cache=False).logits
    error = (actual - expected).abs()
    matches = (actual.argmax(-1) == expected.argmax(-1)).sum().item()
    print(
        f"{prompt!r} max={error.max():.8g} mean={error.mean():.8g} argmax={matches}/{ids.size(1)}"
    )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    assert matches == ids.size(1)

    # Both loops disable EOS stopping to test exactly eight predictions.
    new_ids = []
    cache = KVCache()
    chunk = ids
    errors = []
    for _ in range(8):
        cached = engine.model(chunk, cache=cache)[:, -1]
        full = engine.model(ids)[:, -1]
        errors.append((cached - full).abs())
        torch.testing.assert_close(cached, full, rtol=1e-4, atol=1e-4)
        assert cache.length == ids.size(1)
        token = reference(ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
        assert cached.argmax().item() == token.item()
        chunk = token
        new_ids.append(token.item())
        ids = torch.cat([ids, token], dim=1)
    result = engine.generate(prompt, 8, stop_on_eos=False)
    diff = torch.stack(errors)
    print(f"cache max={diff.max():.8g} mean={diff.mean():.8g}")
    cached_engine = InferenceEngine(
        engine.model, engine.eos_id, engine.tokenizer, use_kv_cache=True
    )
    assert cached_engine.generate(prompt, 8, stop_on_eos=False).token_ids == new_ids
    print(f"output={result.text!r} ids={result.token_ids}")
    assert result.token_ids == new_ids
    assert result.text == engine.tokenizer.decode(
        new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
