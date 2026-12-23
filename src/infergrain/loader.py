"""Load a trusted local GPT-2 directory without executing remote model code."""

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import load_file
from torch import Tensor

from infergrain.config import GPT2Config
from infergrain.models.gpt2 import GPT2

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def load_weights(model: GPT2, state: dict[str, Tensor]) -> None:
    """Accept either GPT2Model or GPT2LMHeadModel names, with tied output weights."""
    prefix = "transformer." if "transformer.wte.weight" in state else ""
    expected = model.state_dict()
    mapped = {}
    # Old checkpoints persist triangular masks. Attention rebuilds these per input.
    masks = {f"h.{i}.attn.bias" for i in range(model.config.layers)}
    for key, value in state.items():
        name = key.removeprefix(prefix)
        if key != "lm_head.weight" and not key.startswith(prefix):
            raise ValueError(f"unexpected checkpoint key {key}")
        if name in masks:
            size = model.config.positions
            if value.shape != (1, 1, size, size):
                raise ValueError(f"invalid mask shape for {key}")
            continue
        if name not in expected or name in mapped:
            raise ValueError(f"unexpected checkpoint key {key}")
        if value.dtype != torch.float32:
            raise ValueError(f"expected float32 for {key}")
        # Conv1D stores [input, output], even for square attention projections.
        if name.endswith((".c_attn.weight", ".c_proj.weight", ".c_fc.weight")):
            value = value.transpose(0, 1) if value.ndim == 2 else value
        if value.shape != expected[name].shape:
            raise ValueError(
                f"invalid shape for {key}: {value.shape}, expected {expected[name].shape}"
            )
        mapped[name] = value

    missing = expected.keys() - mapped.keys() - {"lm_head.weight"}
    if missing:
        raise ValueError(f"missing checkpoint keys: {sorted(missing)}")
    if "lm_head.weight" in mapped and not torch.equal(
        mapped["lm_head.weight"], mapped["wte.weight"]
    ):
        raise ValueError("lm_head and token embeddings must be tied")
    mapped["lm_head.weight"] = mapped["wte.weight"]
    model.load_state_dict(mapped, strict=True)


def load_local(path: Path) -> tuple[GPT2, "PreTrainedTokenizerBase", int]:
    """Read config, safetensors and tokenizer only from the specified directory."""
    from transformers import AutoConfig, AutoTokenizer

    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError(f"expected local GPT-2 weights at {path / 'model.safetensors'}")
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if config.model_type != "gpt2":
        raise ValueError("expected GPT-2 configuration")
    required = {
        "activation_function": "gelu_new",
        "layer_norm_epsilon": 1e-5,
        "scale_attn_weights": True,
        "scale_attn_by_inverse_layer_idx": False,
        "reorder_and_upcast_attn": False,
        "add_cross_attention": False,
        "tie_word_embeddings": True,
    }
    for key, expected in required.items():
        if getattr(config, key, None) != expected:
            raise ValueError(f"unsupported GPT-2 setting {key}, expected {expected}")
    if config.n_inner not in (None, 4 * config.n_embd):
        raise ValueError("expected GPT-2 n_inner to be four times n_embd")
    dimensions = GPT2Config(
        config.vocab_size, config.n_embd, config.n_head, config.n_layer, config.n_positions
    )
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if len(tokenizer) != dimensions.vocab_size or tokenizer.eos_token_id != config.eos_token_id:
        raise ValueError("tokenizer vocabulary or EOS differs from config")
    model = GPT2(dimensions)
    load_weights(model, load_file(path / "model.safetensors", device="cpu"))
    return model, tokenizer, config.eos_token_id
