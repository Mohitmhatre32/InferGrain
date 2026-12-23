"""Matched greedy CPU timings and untimed comparisons on identical tokens."""

import math
from time import perf_counter

import torch
from torch.nn import functional as F

from infergrain.cache.kv import KVCache
from infergrain.generation import greedy

# Original evaluation-only text. Each line is an independent context.
PASSAGES = (
    (
        "The first train arrived before sunrise. By the time the station clock struck six, "
        "the platform was full of people carrying flowers and folded maps."
    ),
    (
        "We measured the water level every morning for a week. On Thursday the rain stopped, "
        "but the river continued to rise for another day."
    ),
    (
        "A small red notebook lay open on the kitchen table. The last page contained a list "
        "of ingredients and a drawing of a bird."
    ),
)
PROMPTS = ("The library closes at", "How can a small boat", "In the morning, I")


@torch.inference_mode()
def measure(model, backend: str, cache: bool, prompt: list[int], count: int) -> dict:
    """Use production InferGrain and an explicit reference loop. Neither stops on EOS."""
    if backend == "InferGrain":
        ids, stats = greedy(model, prompt, count, None, use_kv_cache=cache)
        prefill, ttft = stats.prefill_ms, stats.ttft_ms
        decode, total = stats.decode_ms, stats.total_ms
    elif backend == "HF":
        inputs = torch.tensor([prompt], dtype=torch.long, device="cpu")
        past = None
        ids = []
        start = perf_counter()
        for step in range(count):
            result = model(inputs, past_key_values=past, use_cache=cache)
            if step == 0:
                prefill_end = perf_counter()
            token = result.logits[0, -1].argmax().item()
            ids.append(token)
            if step == 0:
                first = perf_counter()
            past = result.past_key_values
            del result
            if step + 1 < count:
                new_id = inputs.new_tensor([[token]])
                inputs = new_id if cache else torch.cat((inputs, new_id), dim=1)
        end = perf_counter()
        prefill, ttft = (prefill_end - start) * 1000, (first - start) * 1000
        decode = (end - first) * 1000 if count > 1 else 0.0
        total = (end - start) * 1000
    else:
        raise ValueError(f"unknown backend: {backend}")

    return {
        "ids": ids,
        "generation_len_actual": len(ids),
        "prefill_ms": prefill,
        "ttft_ms": ttft,
        "decode_ms": decode,
        "total_ms": total,
        "decode_tps": (len(ids) - 1) * 1000 / decode if decode else None,
        "total_tps": len(ids) * 1000 / total if total else None,
    }


@torch.inference_mode()
def score(model, backend: str, cache: bool, tokens: torch.Tensor) -> torch.Tensor:
    """Use a prefill and one incremental chunk when checking cache correctness."""
    past = KVCache() if cache and backend == "InferGrain" else None
    parts = []
    for chunk in tokens.chunk(2, dim=1) if cache else [tokens]:
        if backend == "InferGrain":
            logits = model(chunk, cache=past)
        else:
            result = model(chunk, past_key_values=past, use_cache=cache)
            past = result.past_key_values
            logits = result.logits
        parts.append(logits)
    return torch.cat(parts, dim=1)


@torch.inference_mode()
def evaluate(models: dict, tokenizer) -> list[dict]:
    """Measure logit agreement and token-weighted NLL independently of timing."""
    passages = [
        tokenizer.encode(text, add_special_tokens=False, return_tensors="pt") for text in PASSAGES
    ]
    prompts = [tokenizer.encode(text, add_special_tokens=False) for text in PROMPTS]
    reference = [score(models["HF"], "HF", False, ids) for ids in passages]
    expected = [measure(models["HF"], "HF", False, ids, 8)["ids"] for ids in prompts]
    rows = []
    for backend, model in models.items():
        for cache in (False, True):
            loss, targets, diff_sum, elements, maximum = 0.0, 0, 0.0, 0, 0.0
            for ids, baseline in zip(passages, reference, strict=True):
                logits = score(model, backend, cache, ids)
                torch.testing.assert_close(logits, baseline, rtol=1e-4, atol=1e-4)
                diff = (logits - baseline).abs()
                maximum = max(maximum, diff.max().item())
                diff_sum += diff.sum().item()
                elements += diff.numel()
                loss += F.cross_entropy(logits[0, :-1].float(), ids[0, 1:], reduction="sum").item()
                targets += ids.size(1) - 1
            generated = [measure(model, backend, cache, ids, 8)["ids"] for ids in prompts]
            if generated != expected:
                raise ValueError(
                    f"natural prompt mismatch {backend=} {cache=}: {generated} vs {expected}"
                )
            rows.append(
                {
                    "backend": backend,
                    "cache": cache,
                    "max_abs": maximum,
                    "mean_abs": diff_sum / elements,
                    "targets": targets,
                    "nll": loss / targets,
                    "ppl": math.exp(loss / targets),
                    "generated": generated,
                    "window_lengths": [ids.size(1) for ids in passages],
                }
            )
    return rows
