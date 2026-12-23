"""Incremental and chunked CPU inference against full recomputation."""

import pytest
import torch

from infergrain import InferenceEngine
from infergrain.cache.kv import KVCache
from infergrain.config import GPT2Config
from infergrain.models.gpt2 import GPT2


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return GPT2(GPT2Config())


@pytest.mark.parametrize("sizes", [[3, 2, 3], [1] * 8, [5, 1, 1, 1]])
def test_chunks(model, sizes):
    ids = torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16]])
    whole = model(ids)
    cache = KVCache()
    start = 0
    for size in sizes:
        end = start + size
        logits = model(ids[:, start:end], cache=cache)
        torch.testing.assert_close(logits, whole[:, start:end], rtol=1e-4, atol=1e-5)
        assert cache.length == end
        assert len(cache.layers) == 2
        for key, value in cache.layers:
            assert key.shape == value.shape == (1, 4, end, 8)
        start = end


def test_mask_offset(model):
    def chunk(last):
        cache = KVCache()
        model(torch.tensor([[3, 4, 5]]), cache=cache)
        return model(torch.tensor([[6, last]]), cache=cache)

    a, b = chunk(7), chunk(8)
    assert torch.equal(a[:, 0], b[:, 0])
    assert not torch.equal(a[:, 1], b[:, 1])
    torch.testing.assert_close(a, model(torch.tensor([[3, 4, 5, 6, 7]]))[:, 3:])


def test_overflow_and_reset(model):
    cache = KVCache()
    model(torch.arange(31)[None], cache=cache)
    with pytest.raises(ValueError, match="length"):
        model(torch.tensor([[1, 2]]), cache=cache)
    assert cache.length == 31
    model(torch.tensor([[1]]), cache=cache)
    assert cache.length == 32
    cache.reset()
    assert cache.length == 0 and not cache.layers
    ids = torch.tensor([[2, 3]])
    torch.testing.assert_close(model(ids, cache=cache), model(ids))


def test_requests_and_forward_lengths(model):
    baseline = InferenceEngine(model, 63)
    cached = InferenceEngine(model, 63, use_kv_cache=True)
    lengths = []
    for prompt in [[2, 4, 6], [5], [2, 4, 6]]:
        expected = baseline.generate_ids(prompt, 6, stop_on_eos=False)
        lengths.clear()
        handle = model.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))
        try:
            actual = cached.generate_ids(prompt, 6, stop_on_eos=False)
        finally:
            handle.remove()
        assert lengths == [len(prompt)] + [1] * 5
        assert actual.token_ids == expected.token_ids


def test_cache_eos(model):
    first = model(torch.tensor([[4]]))[0, -1].argmax().item()
    engine = InferenceEngine(model, first, use_kv_cache=True)
    assert engine.generate_ids([4], 5).token_ids == [first]
    assert engine.generate_ids([4], 0).token_ids == []
    with pytest.raises(ValueError, match="positions"):
        engine.generate_ids([4], 32)


def test_inconsistent_lengths(model):
    cache = KVCache()
    model(torch.tensor([[1, 2]]), cache=cache)
    key, value = cache.layers[1]
    cache.layers = (cache.layers[0], (key, value[:, :, :1]))
    with pytest.raises(ValueError, match="inconsistent"):
        model(torch.tensor([[3]]), cache=cache)
