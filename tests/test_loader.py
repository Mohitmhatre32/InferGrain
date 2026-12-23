"""Test a complete local model directory without Hub access."""

import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from infergrain import InferenceEngine
from infergrain.cli import main
from infergrain.loader import load_weights


@pytest.fixture
def local_model(tmp_path):
    config = GPT2Config(
        vocab_size=4,
        n_positions=8,
        n_embd=8,
        n_layer=1,
        n_head=2,
        eos_token_id=3,
        bos_token_id=3,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        reference = GPT2LMHeadModel(config).eval()
    config.save_pretrained(tmp_path)
    state = reference.transformer.state_dict()
    state["h.0.attn.bias"] = torch.ones(1, 1, 8, 8).tril()
    save_file(state, tmp_path / "model.safetensors")
    backend = Tokenizer(WordLevel({"hello": 0, "world": 1, "test": 2, "<end>": 3}))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>")
    tokenizer.save_pretrained(tmp_path)
    return reference


def test_cli_generate(tmp_path, local_model, capsys):
    args = ["generate", "--prompt", "hello", "--model", str(tmp_path), "--device", "cpu"]
    main([*args, "--json", "--max-new-tokens", "2"])
    data = json.loads(capsys.readouterr().out)
    assert data["cache"] and data["device"] == "cpu"
    assert 1 <= len(data["token_ids"]) == data["stats"]["generated_tokens"] <= 2
    main([*args, "--no-cache", "--max-new-tokens", "2"])
    assert capsys.readouterr().out == data["text"] + "\n"


@torch.inference_mode()
def test_local_directory(tmp_path, local_model):
    engine = InferenceEngine.from_pretrained(tmp_path, device="cpu")
    ids = torch.tensor([[0, 1]])
    torch.testing.assert_close(engine.model(ids), local_model(ids, use_cache=False).logits)
    result = engine.generate("hello world", 3, stop_on_eos=False)
    assert result.token_ids == engine.generate_ids([0, 1], 3, stop_on_eos=False).token_ids
    cached = InferenceEngine.from_pretrained(tmp_path, device="cpu", use_kv_cache=True)
    assert cached.use_kv_cache
    assert cached.generate("hello world", 3, stop_on_eos=False).token_ids == result.token_ids
    assert result.text == engine.tokenizer.decode(result.token_ids, skip_special_tokens=True)
    with pytest.raises(ValueError, match="nonempty"):
        engine.generate("", 1)


@pytest.mark.parametrize("problem", ["missing", "unexpected", "shape", "tied", "float32"])
def test_bad_weights(tmp_path, local_model, problem):
    model = InferenceEngine.from_pretrained(tmp_path, device="cpu").model
    state = local_model.state_dict()
    key = "transformer.h.0.attn.c_attn.weight"
    if problem == "missing":
        del state[key]
    elif problem == "unexpected":
        state["unknown"] = torch.zeros(1)
    elif problem == "shape":
        state[key] = state[key][:1]
    elif problem == "tied":
        state["lm_head.weight"] = state["lm_head.weight"] + 1
    else:
        state[key] = state[key].half()
    with pytest.raises(ValueError, match=problem):
        load_weights(model, state)


def test_incompatible_config(tmp_path, local_model):
    local_model.config.activation_function = "relu"
    local_model.config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="activation_function"):
        InferenceEngine.from_pretrained(tmp_path, device="cpu")
