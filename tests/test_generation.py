"""Offline generation checks with a deterministic tiny model."""

import pytest
import torch

from infergrain import InferenceEngine
from infergrain.config import GPT2Config
from infergrain.models.gpt2 import GPT2


@pytest.fixture
def engine():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = GPT2(GPT2Config())
    return InferenceEngine(model, eos_id=63)


def test_greedy_recomputes_prefix(engine):
    prompt = [4, 5, 6]
    expected = prompt.copy()
    for _ in range(4):
        logits = engine.model(torch.tensor([expected]))
        expected.append(logits[0, -1].argmax().item())
    result = engine.generate_ids(prompt, 4, stop_on_eos=False)
    assert result.token_ids == expected[3:]
    assert prompt == [4, 5, 6]
    assert engine.generate_ids(prompt, 4, stop_on_eos=False).token_ids == result.token_ids
    assert result.stats.prompt_tokens == 3 and result.stats.generated_tokens == 4
    assert result.stats.total_ms >= result.stats.ttft_ms >= result.stats.prefill_ms >= 0
    assert result.stats.decode_tokens_per_second == pytest.approx(3000 / result.stats.decode_ms)


def test_eos(engine):
    first = engine.generate_ids([2], 1).token_ids[0]
    engine.eos_id = first
    result = engine.generate_ids([2], 4)
    assert result.token_ids == [first]
    assert result.stats.decode_tokens_per_second is None
    assert len(engine.generate_ids([2], 4, stop_on_eos=False).token_ids) == 4


def test_context_boundary(engine):
    assert len(engine.generate_ids([1] * 31, 1).token_ids) == 1
    result = engine.generate_ids([1] * 32, 0)
    assert result.token_ids == [] and result.text == ""
    assert result.stats.ttft_ms is None and result.stats.decode_tokens_per_second is None


@pytest.mark.parametrize(
    "ids,count",
    [
        ([], 1),
        ([-1], 0),
        ([64], 1),
        ([0], -1),
        ([True], 1),
        ([0.5], 1),
        ([1] * 32, 1),
        ([1] * 33, 0),
        ([1], 1.5),
    ],
)
def test_reject_before_compute(engine, ids, count, monkeypatch):
    monkeypatch.setattr(engine.model, "forward", lambda _: pytest.fail("unexpected forward"))
    with pytest.raises(ValueError):
        engine.generate_ids(ids, count)


@pytest.mark.parametrize(
    "options",
    [
        {"device": "unknown"},
        {"dtype": "float16"},
        {"local_files_only": False},
    ],
)
def test_unsupported_modes(tmp_path, options):
    with pytest.raises(ValueError):
        InferenceEngine.from_pretrained(tmp_path, **({"device": "cpu"} | options))


def test_missing_local_weights(tmp_path):
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        InferenceEngine.from_pretrained(tmp_path, device="cpu")
