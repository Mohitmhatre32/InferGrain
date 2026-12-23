# Benchmark methodology
## Correctness first
All model versions must be in eval and inference_mode. Set seed, deterministic input IDs, same model revision, weights, dtype, backend/device and decoding rules. Keep CPU FP32 reference separate from reduced-precision experiments. Report logits max and mean absolute difference and exact greedy agreement; near-tie token changes are not automatically a bug but must be investigated. Run non-network tiny-model tests by default; opt-in real checkpoint and GPU tests. Use explicit tolerance per dtype and explain any deviation.

## Workloads
Start at prompt lengths 16, 64, 128, 256; output lengths 16,32,64; B=1; only combos whose total fits model context. Fixed IDs for synthetic latency, separate natural prompt corpus for behavior. Benchmark fixed output count with EOS disabled explicitly in both implementations; normal generation still respects EOS. If early termination used, record actual counts and compare matched workloads. Use HF reference via explicit greedy loop and matching cache setting; optionally label HF generate separately, never conflate.

## Measurements
- Warm up 2+ iterations; measure >=5 repeats, report median, p95 and raw samples. More repeats for meaningful tail estimates; label small-sample estimates.
- Exclude downloads, model initialization and JIT from steady-state; report cold timings separately.
- Use perf_counter with CUDA synchronize immediately before/after timed GPU regions or properly synchronized CUDA events; disclose metric clock. Do not synchronize per token in throughput run unless measuring intentionally synchronized per-token latency; use separate timing modes.
- Prefill: forward full prompt, no text tokenization or argmax unless labeled. TTFT: generation start (after tokenization) until first output ID available to caller; optionally measure end-to-end TTFT incl tokenization separately.
- Decode: N-1 subsequent forward/sample steps after first token. decode_tps=(N-1)/decode_seconds; null for N<2 or undefined. Total generation tps=N/total_generation_seconds; label separately. Don't mix prefill and decode tps.
- GPU peak allocated/reserved torch memory, reset before run with same setup; record model resident allocation before generation and peak. Allocated excludes some driver/external allocations; label explicitly. CPU RSS process measure via psutil optional; if unavailable null with reason. Serialized weights bytes separate from runtime memory; include scale metadata.
- Quality: fixed held-out text or licensed user data, document source and split, report corpus hash, token counts, context windows, exactly which next-token targets included. Compute token-weighted NLL and exp(total_nll/target_count), fp32 loss accumulation; exclude the first target when no preceding context. Same evaluation tokens/windows for all variants. Small corpus PPL is not a full reasoning or correctness benchmark.

## Output schema
Write raw samples to benchmarks/results/<run_id>.json and a summary CSV (one row per configuration). Include git commit or uncommitted marker, timestamp, OS, Python, Torch/Transformers versions, device name, GPU driver/CUDA when available, model id/revision, dtype, quantization mode, backend, cache, prompt_len, generation_len_requested/actual, seed, warmup/repeats, prefill_ms, ttft_ms, decode_ms, total_ms, decode_tps, total_tps, peak_allocated_bytes, peak_reserved_bytes, weight_bytes, CPU RSS where available, notes. Undefined values null. Store raw run metrics not illustrative numbers. Report failures/skips with reason. No claims comparing different hardware as apples-to-apples.

## Report template
| Backend | dtype | cache | prompt / output | median TTFT ms | median decode tok/s | peak memory bytes | PPL |
|---|---|---|---|---|---|---|---|
| Reference | FP32 | off | TBD | TBD | TBD | TBD | TBD |
| InferGrain | FP32 | off | TBD | TBD | TBD | TBD | TBD |
| InferGrain | FP32 | on | TBD | TBD | TBD | TBD | TBD |
Numbers are intentionally absent until measured.
