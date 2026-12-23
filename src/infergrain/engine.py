"""Local FP32 inference on CPU or CUDA."""

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from infergrain.device import resolve_device
from infergrain.generation import GenerationResult, greedy
from infergrain.loader import load_local
from infergrain.models.gpt2 import GPT2

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class InferenceEngine:
    """Generate one unpadded sequence at a time with no persistent request state."""

    def __init__(
        self,
        model: GPT2,
        eos_id: int,
        tokenizer: "PreTrainedTokenizerBase | None" = None,
        *,
        use_kv_cache: bool = False,
    ) -> None:
        if type(eos_id) is not int or not 0 <= eos_id < model.config.vocab_size:
            raise ValueError("eos_id must be a valid token ID")
        self.model = model.eval()
        self.eos_id = eos_id
        self.tokenizer = tokenizer
        self.use_kv_cache = use_kv_cache

    @property
    def device(self) -> torch.device:
        """Report the actual model location, including the CUDA index."""
        return self.model.wte.weight.device

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | Path,
        device: str = "auto",
        dtype: str = "float32",
        use_kv_cache: bool = False,
        local_files_only: bool = True,
    ) -> "InferenceEngine":
        """Resolve the official ID to weights/gpt2 or use a local folder directly."""
        if dtype != "float32":
            raise ValueError("InferGrain requires float32")
        if not local_files_only:
            raise ValueError("download separately and use local_files_only=True")
        path = Path(model_id_or_path)
        if path.as_posix() == "openai-community/gpt2":
            path = Path("weights/gpt2")
        target = resolve_device(device)
        model, tokenizer, eos = load_local(path)
        if target.type == "cuda":
            try:
                model.to(target)
            except RuntimeError as exc:
                if device != "auto":
                    raise
                logging.getLogger(__name__).warning(
                    "Cannot place model on %s, using CPU: %s", target, exc
                )
                model.cpu()
            # Moving across devices can replace Parameter objects.
            model.lm_head.weight = model.wte.weight
        return cls(model, eos, tokenizer, use_kv_cache=use_kv_cache)

    def generate_ids(
        self, input_ids: list[int], max_new_tokens: int, *, stop_on_eos: bool = True
    ) -> GenerationResult:
        """Return new IDs and, when a tokenizer is attached, their decoded text."""
        ids, stats = greedy(
            self.model,
            input_ids,
            max_new_tokens,
            self.eos_id if stop_on_eos else None,
            use_kv_cache=self.use_kv_cache,
        )
        text = ""
        if self.tokenizer is not None and ids:
            text = self.tokenizer.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        return GenerationResult(text, ids, stats)

    def generate(
        self, prompt: str, max_new_tokens: int, *, stop_on_eos: bool = True
    ) -> GenerationResult:
        """Tokenize a prompt without adding special tokens, then decode greedily."""
        if self.tokenizer is None:
            raise ValueError("text generation requires a tokenizer")
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        return self.generate_ids(ids, max_new_tokens, stop_on_eos=stop_on_eos)
