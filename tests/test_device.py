"""CPU-only selection tests and explicit hardware parity checks."""

from pathlib import Path

import pytest
import torch

from infergrain import InferenceEngine
from infergrain.cache.kv import KVCache
from infergrain.config import GPT2Config
from infergrain.device import resolve_device
from infergrain.models.gpt2 import GPT2


def test_cpu_override(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unexpected CUDA probe"))
    assert resolve_device("cpu") == torch.device("cpu")


def test_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")
    for name in ("cuda", "cuda:0"):
        with pytest.raises(ValueError, match="CUDA unavailable"):
            resolve_device(name)


def test_cuda_priority(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert resolve_device("auto") == resolve_device("cuda") == torch.device("cuda:1")
    assert resolve_device("cuda:0") == torch.device("cuda:0")
    with pytest.raises(ValueError, match="index"):
        resolve_device("cuda:2")


def test_failed_initialization(monkeypatch, caplog):
    def fail():
        raise RuntimeError("driver unavailable")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", fail)
    assert resolve_device("auto") == torch.device("cpu")
    assert "driver unavailable" in caplog.text
    with pytest.raises(RuntimeError, match="driver unavailable"):
        resolve_device("cuda")


@pytest.mark.parametrize("name", ["cuda:-1", "cuda:", "cpu:0", "mps", "gpu", ""])
def test_invalid_device(name):
    with pytest.raises(ValueError, match="device"):
        resolve_device(name)


def test_automatic_placement_failure(monkeypatch, caplog):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = GPT2(GPT2Config())

    def fail(device):
        assert device == torch.device("cuda:0")
        raise RuntimeError("simulated placement failure")

    monkeypatch.setattr("infergrain.engine.load_local", lambda _: (model, None, 63))
    monkeypatch.setattr("infergrain.engine.resolve_device", lambda _: torch.device("cuda:0"))
    monkeypatch.setattr(model, "to", fail)
    engine = InferenceEngine.from_pretrained("local")
    assert engine.device == torch.device("cpu")
    assert "simulated placement failure" in caplog.text
    assert len(engine.generate_ids([1], 1).token_ids) == 1
    with pytest.raises(RuntimeError, match="simulated placement failure"):
        InferenceEngine.from_pretrained("local", device="cuda")


@pytest.mark.cuda
def test_cuda_tiny(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA hardware and a CUDA-enabled PyTorch build")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        cpu = GPT2(GPT2Config())
        gpu = GPT2(GPT2Config())
        gpu.load_state_dict(cpu.state_dict())
    monkeypatch.setattr("infergrain.engine.load_local", lambda _: (gpu, None, 63))
    engine = InferenceEngine.from_pretrained("local", use_kv_cache=True)
    assert engine.device.type == "cuda"
    assert engine.model.wte.weight is engine.model.lm_head.weight
    ids = torch.tensor([[0, 2, 7, 3, 1]])
    cache = KVCache()
    with torch.autocast("cuda"):
        parts = [engine.model(chunk.to(engine.device), cache=cache) for chunk in ids.split(3, 1)]
    assert all(t.device == engine.device for pair in cache.layers for t in pair)
    torch.testing.assert_close(torch.cat(parts, 1).cpu(), cpu(ids), rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match="device"):
        engine.model(ids)
    expected = InferenceEngine(cpu, 63).generate_ids([1, 2], 8, stop_on_eos=False)
    assert engine.generate_ids([1, 2], 8, stop_on_eos=False).token_ids == expected.token_ids


@pytest.mark.cuda
@pytest.mark.integration
def test_cuda_pretrained():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA hardware and a CUDA-enabled PyTorch build")
    path = Path("weights/gpt2")
    if not (path / "model.safetensors").is_file():
        pytest.skip("requires local GPT-2 weights")
    cpu = InferenceEngine.from_pretrained(path, device="cpu")
    gpu = InferenceEngine.from_pretrained(path, device="cuda")
    for prompt in ("The capital of France is", "2 + 2 =", "Hello, world!"):
        ids = cpu.tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False)
        torch.testing.assert_close(
            gpu.model(ids.to(gpu.device)).cpu(), cpu.model(ids), rtol=1e-4, atol=1e-4
        )
        expected = cpu.generate(prompt, 8, stop_on_eos=False)
        for cache in (False, True):
            gpu.use_kv_cache = cache
            assert gpu.generate(prompt, 8, stop_on_eos=False).token_ids == expected.token_ids
