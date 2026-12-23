"""Compare identical random weights, with no tokenizer, checkpoint or network access."""

import pytest
import torch
from transformers import GPT2Config as ReferenceConfig
from transformers import GPT2LMHeadModel

from infergrain.config import GPT2Config
from infergrain.loader import load_weights
from infergrain.models.gpt2 import GPT2


@pytest.fixture(scope="module")
def models():
    config = GPT2Config()
    reference_config = ReferenceConfig(
        vocab_size=config.vocab_size,
        n_embd=config.width,
        n_layer=config.layers,
        n_head=config.heads,
        n_positions=config.positions,
        activation_function="gelu_new",
        use_cache=False,
        attn_implementation="eager",
        bos_token_id=63,
        eos_token_id=63,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        reference = GPT2LMHeadModel(reference_config).cpu().float().eval()
        model = GPT2(config).eval()

    load_weights(model, reference.state_dict())
    return model, reference


@pytest.mark.parametrize("tokens", [[0], [63, 2, 2, 9], list(range(32))])
@torch.inference_mode()
def test_reference_logits(models, tokens):
    model, reference = models
    ids = torch.tensor([tokens], dtype=torch.long, device="cpu")
    expected = reference(ids, use_cache=False).logits
    actual = model(ids)
    error = (actual - expected).abs()
    matches = (actual.argmax(-1) == expected.argmax(-1)).sum().item()
    print(
        f"T={len(tokens)} max={error.max():.8g} mean={error.mean():.8g} "
        f"argmax={matches}/{len(tokens)}"
    )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    assert matches == len(tokens)
