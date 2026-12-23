import pytest
import torch
from torch.nn import functional as F

from infergrain.config import GPT2Config
from infergrain.models.gpt2 import GPT2, gelu_new


@pytest.fixture
def model() -> GPT2:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return GPT2(GPT2Config()).eval()


def test_logits(model):
    ids = torch.tensor([[0, 3, 3, 63]])
    logits = model(ids)
    assert logits.shape == (1, 4, 64)
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
    assert not logits.requires_grad
    assert torch.equal(logits, model(ids))


def test_future_token_is_invisible(model):
    first = model(torch.tensor([[1, 2, 3, 4]]))
    second = model(torch.tensor([[1, 2, 3, 5]]))
    assert torch.equal(first[:, :3], second[:, :3])
    assert not torch.equal(first[:, 3], second[:, 3])


def test_tied_weights(model):
    assert model.lm_head.weight is model.wte.weight


@torch.inference_mode()
def test_normalization_and_activation(model):
    x = torch.arange(32, dtype=torch.float32).reshape(1, 1, 32) / 4 - 4
    centered = x - x.mean(-1, keepdim=True)
    expected = centered / torch.sqrt(centered.square().mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(model.h[0].ln_1(x), expected)
    torch.testing.assert_close(gelu_new(x), F.gelu(x, approximate="tanh"))


@pytest.mark.parametrize(
    "ids, message",
    [
        (torch.tensor([1]), "shape"),
        (torch.tensor([[1], [2]]), "shape"),
        (torch.empty(1, 0, dtype=torch.long), "length"),
        (torch.arange(33)[None], "length"),
        (torch.tensor([[1.0]]), "int64"),
        (torch.tensor([[-1]]), "token ID"),
        (torch.tensor([[64]]), "token ID"),
    ],
)
def test_invalid_inputs(model, ids, message):
    with pytest.raises(ValueError, match=message):
        model(ids)


def test_precision(model):
    with pytest.raises(ValueError, match="float32"):
        model.half()(torch.tensor([[1]]))


def test_invalid_head_count():
    with pytest.raises(ValueError, match="divisible"):
        GPT2Config(heads=3)


def test_custom_dimensions_and_fp32():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = GPT2(GPT2Config(vocab_size=10, width=8, heads=2, layers=1, positions=4))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(torch.tensor([[1, 2, 3, 4]]))
    assert logits.shape == (1, 4, 10)
    assert logits.dtype == torch.float32
