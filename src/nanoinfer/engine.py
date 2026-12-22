"""Public CPU inference interface."""

from pathlib import Path
from typing import TYPE_CHECKING

from nanoinfer.generation import GenerationResult, greedy
from nanoinfer.loader import load_local
from nanoinfer.models.gpt2 import GPT2

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class InferenceEngine:
    """Generate one unpadded sequence at a time with no persistent request state."""

    def __init__(
        self, model: GPT2, eos_id: int, tokenizer: "PreTrainedTokenizerBase | None" = None
    ) -> None:
        if type(eos_id) is not int or not 0 <= eos_id < model.config.vocab_size:
            raise ValueError("eos_id must be a valid token ID")
        self.model = model.eval()
        self.eos_id = eos_id
        self.tokenizer = tokenizer

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | Path,
        device: str = "cpu",
        dtype: str = "float32",
        use_kv_cache: bool = False,
        local_files_only: bool = True,
    ) -> "InferenceEngine":
        """Resolve the official ID to weights/gpt2 or use a local folder directly."""
        if device != "cpu" or dtype != "float32" or use_kv_cache:
            raise ValueError("Phase 1B requires CPU float32 with use_kv_cache=False")
        if not local_files_only:
            raise ValueError("download separately and use local_files_only=True")
        path = Path(model_id_or_path)
        if path.as_posix() == "openai-community/gpt2":
            path = Path("weights/gpt2")
        model, tokenizer, eos = load_local(path)
        return cls(model, eos, tokenizer)

    def generate_ids(
        self, input_ids: list[int], max_new_tokens: int, *, stop_on_eos: bool = True
    ) -> GenerationResult:
        """Return new IDs and, when a tokenizer is attached, their decoded text."""
        ids, stats = greedy(
            self.model, input_ids, max_new_tokens, self.eos_id if stop_on_eos else None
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
