# Execution roadmap
Every gate is an explicit stop point. Time estimates are not deadlines. Progress must reflect observed test results.

## 0 — Environment preflight
Run the included script, inspect Python/OS/GPU/disk, install project dependencies using official guidance, record versions. Confirm python -m pytest and ruff check . work. No model download. Gate: scaffold smoke tests pass; record CPU/GPU availability and exact install commands. If hardware unavailable CPU still works.

## 1A — Tiny independent GPT-2
Implement config, embeddings, positional embeddings, causal scaled dot product attention with QKV and output projection, MLP, LayerNorm and tied output projection. Use deterministic random weights from a tiny config (V=64,H=32,heads=4,layers=2,positions=32). No HF calls in the engine. Tests: shape and finiteness, future token masking, LayerNorm/activation checks, parameter tying, position range validation. Compare to a tiny reference GPT2LMHeadModel built locally from configuration and mapped state dict (no downloads). Gate: torch.testing.assert_close FP32 logits at rtol=1e-4, atol=1e-5 on 3 deterministic input sequences; diagnose any divergence. Document shape trace. Stop.

## 1B — Pretrained loading and baseline generation
Implement checkpoint mapping/validation, reference tokenizer, greedy loop and basic result objects. Approve one real checkpoint download first; use CPU FP32. Test invalid IDs, max context, EOS behavior, zero generation, repeat determinism. Explicitly opt into integration tests with predownloaded weights. Compare logits to HF in eval/inference mode on at least three varied short prompts; suggested tolerance rtol=1e-4, atol=1e-4, report max/mean absolute errors and greedy token agreement (inspect near ties). Compare fixed-token greedy sequence over at least 8 tokens with identical EOS rules. Gate: tests pass and one real prompt runs using our own code; if checkpoint unavailable gate BLOCKED. No performance claim yet. Stop.

## 2A — KV cache
Implement per-layer K/V concat and position offset; use prompt prefill then incremental decode. Tests: cached vs uncached logits at every step, whole vs chunked prompt, reset, length invariants, context overflow, EOS and request isolation. Gate: FP32 parity with baseline, deterministic greedy outputs on chosen prompts; measured cache vs no-cache benchmark on CPU. Stop.

## 2B — Performance measurement
Build CLI benchmark runner following BENCHMARKS.md. Compare HF explicit greedy loop with like-for-like cache settings, and InferGrain no-cache/cache. Add preallocated KV cache only if profiling shows concatenation overhead. Measure same prompt IDs and requested output lengths. Gate: raw JSON+CSV and hardware/version metadata, results table with units and honest limitations. No required speedup. Stop.

## 3A — Weight-only INT8
Implement quantization/dequantization, zero row handling, artifact metadata, selected linear weight replacement, storage accounting. Tests: zero, constant, mixed sign, extreme finite values; shape preserving and deterministic; measure error against fp32 and small held-out text PPL. Compare packed weight bytes and actual runtime memory. Gate: tests and report; no speed claim without timing. Stop.

## 3B — Experimental packed INT4
Implement group padding, nibble pack/unpack, metadata, dequant, invalid format checks. Tests: every signed code, odd widths/groups, padding exclusion, zero groups, reconstruction error. Evaluate speed, storage, PPL vs baseline and INT8. Gate: correct packing and honest metrics. Do not silently change model weights or publish artifacts. Stop.

## 4 — GPU and selected kernel optimization (optional)
Confirm available compatible hardware/runtime. Implement device/dtype support, run reference tests, benchmark CUDA eager separately. Profile one bottleneck. Write standalone Triton or CUDA kernel with fallback, unit tests and measured latency, then integrate only if it helps and correctness is maintained. If unsupported mark BLOCKED and propose CPU profiling alternative. Gate: reference parity in supported dtype and separate microbenchmark plus end-to-end results. Stop.

### 4B — Device selection before packaging
Default local FP32 loading to automatic CUDA preference with CPU fallback.
Preserve explicit CPU and CUDA requests. Check matching model, token and KV
devices, tied weights and synchronized GPU timing boundaries. Keep CPU tests
and benchmarks explicit. Hardware-specific validation remains open until the
Windows and Linux checks and real CUDA parity checks run on suitable machines.
Device selection alone does not satisfy the Phase 4 kernel gate.

## 5 — Developer packaging
CLI for generate and bench; docs with clean environment reproduction, tests, results and limitations; build wheel/sdist for local installation, review model/license redistribution and package name. Optional FastAPI endpoint only if requested after core. Gate: clean install smoke test and all feasible tests pass. Do not publish remotely without explicit user authorization.
