"""Timing records and greedy decoding for a single sequence."""

from dataclasses import dataclass
from time import perf_counter

import torch

from infergrain.cache.kv import KVCache
from infergrain.models.gpt2 import GPT2


@dataclass(frozen=True)
class GenerationStats:
    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float | None
    ttft_ms: float | None
    decode_ms: float
    total_ms: float
    decode_tokens_per_second: float | None


@dataclass(frozen=True)
class GenerationResult:
    """Only newly generated IDs, including EOS if emitted."""

    text: str
    token_ids: list[int]
    stats: GenerationStats


@torch.inference_mode()
def greedy(
    model: GPT2, prompt: list[int], count: int, eos: int | None, *, use_kv_cache: bool = False
) -> tuple[list[int], GenerationStats]:
    """Prefill once, then pass either the new token or the whole prefix each step."""
    config = model.config
    if type(count) is not int or count < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if not prompt or len(prompt) + count > config.positions:
        raise ValueError(f"nonempty prompt plus output must fit {config.positions} positions")
    if any(type(i) is not int or not 0 <= i < config.vocab_size for i in prompt):
        raise ValueError(f"expected integer token IDs in [0, {config.vocab_size - 1}]")
    if count == 0:
        return [], GenerationStats(len(prompt), 0, None, None, 0, 0, None)

    device = model.wte.weight.device
    ids = torch.tensor([prompt], device=device, dtype=torch.long)
    output = []
    cache = KVCache() if use_kv_cache else None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    for step in range(count):
        logits = model(ids, cache=cache)
        if step == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            prefill_end = perf_counter()
        new_id = logits[:, -1].argmax(dim=-1, keepdim=True)
        token = new_id.item()
        output.append(token)
        if step == 0:
            first = perf_counter()
        del logits  # Release the full [1,T,V] allocation before the next pass.
        if token == eos or step + 1 == count:
            break
        ids = new_id if cache is not None else torch.cat((ids, new_id), dim=1)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    end = perf_counter()
    decode = end - first if len(output) > 1 else 0.0
    stats = GenerationStats(
        prompt_tokens=len(prompt),
        generated_tokens=len(output),
        prefill_ms=(prefill_end - start) * 1000,
        ttft_ms=(first - start) * 1000,
        decode_ms=decode * 1000,
        total_ms=(end - start) * 1000,
        decode_tokens_per_second=(len(output) - 1) / decode if decode else None,
    )
    return output, stats
