# Technical specification — v0.1
## 1. Objective
A learning-oriented Python inference library for GPT-2 Small, with an independent forward pass, deterministic decoding and reproducible performance experiments. The first research question: how much time and memory does a KV cache save compared with our own naive recomputation loop? Next: what changes when weights are compressed or selected kernels optimized?

## 2. Scope
MVP: pretrained GPT-2 Small, unpadded batch size 1, absolute learned positions, CPU float32, greedy generation, max 1024 total tokens (respect loaded config), no training. Output new token IDs, decoded new text, timing metadata. Future: GPU FP16 where supported, cache modes, experimental quantization, selective kernels. Non-goals: beating all frameworks, full model server, distributed training, multi-user batching, GPT-2 alternatives, adding features for appearance.

## 3. Architecture
Input text -> reference tokenizer -> our token IDs -> embedding + position embedding -> N transformer blocks -> final LayerNorm -> tied vocabulary projection -> next-token logits -> decoding loop.
Each block uses pre-norm attention and pre-norm MLP, both with residual connections. GPT-2 is not LLaMA: use LayerNorm, learned position embeddings, exact configured activation (typically gelu_new), projection biases and causal attention. No RMSNorm, RoPE or SwiGLU in MVP.
For GPT-2 Small: 12 layers, hidden size 768, 12 heads, head size 64, MLP width typically 3072, vocab 50257, 1024 positions. Read config rather than hardcode sizes. Tiny fixture may use fewer layers/heads with identical semantics.

## 4. Tensor shape contract
B=1 (MVP), T=new token count, P=existing cache length, S=P+T, H=hidden width, A=heads, D=H/A, V=vocab.
- token_ids [B,T], int64, values [0,V-1]; pos_ids [B,T] = P..P+T-1; reject overflow.
- embeddings and hidden states [B,T,H].
- QKV projection [B,T,3H]; split into Q/K/V [B,A,T,D] after reshape+transpose.
- append K/V to cache per layer -> [B,A,S,D]; no cache uses P=0.
- scores Q @ K^T / sqrt(D) -> [B,A,T,S]; mask keys whose absolute position > P+query_index. With cached multi-token input this offset matters. Use additive mask or explicit boolean allowed matrix; do not assume backend mask conventions.
- softmax over last axis; context = probs @ V -> [B,A,T,D]; transpose/reshape [B,T,H]; output projection + residual.
- MLP LayerNorm -> projection H to inner width -> configured GELU -> projection back H -> residual.
- final norm then projection using token embedding weight [V,H] -> [B,T,V].
- eval/inference mode; dropout disabled.
- Support FP32 only until numerical parity. Optional GPU dtype must be tested.

## 5. Checkpoint loader
Use AutoConfig/AutoTokenizer and explicitly trusted local or safetensors checkpoint; references may load AutoModelForCausalLM solely to export reference state dict or compare outputs. No trust_remote_code. For full parity inspect actual source state names/config for installed version.
Map transformer.wte/wpe, h.i.ln_1, h.i.attn.c_attn, h.i.attn.c_proj, h.i.ln_2, h.i.mlp.c_fc, h.i.mlp.c_proj, ln_f. HF GPT-2 Conv1D projection weights are stored [in,out]; nn.Linear expects [out,in], so transpose exactly once on mapping. Bias unchanged. Validate all shapes/keys; known attention buffers may be ignored only with recorded reasons. Tie lm_head to wte; do not duplicate weight storage. Ensure no randomly uninitialized required parameters. Fail on unsupported config rather than silently approximate. Prefer downloading once to explicit cache folder; no embedded weights in repo.

## 6. Proposed public API
```python
engine = InferenceEngine.from_pretrained(
    model_id_or_path="openai-community/gpt2", device="cpu", dtype="float32",
    use_kv_cache=False, local_files_only=False
)
result = engine.generate("Hello", max_new_tokens=16)
# GenerationResult: text, token_ids, stats (GenerationStats)
```
Engine should expose generate_ids(input_ids, max_new_tokens, ...) for deterministic tests/benchmarking. New IDs only (not prompt), explicit eos_id and stop behavior; zero new tokens returns empty result, empty input rejected (document), overflow raises ValueError before compute, negative max tokens rejected. One active request per engine; each generation owns fresh state. Future sampling explicit seed/generator, temperature>0, top_k validated; greedy default. No streaming or concurrency promised in MVP. Stats: prompt_tokens, generated_tokens, prefill_ms, decode_ms, ttft_ms, total_ms, decode_tokens_per_second; units and first-token semantics per BENCHMARKS.md. Use null when undefined.

## 7. KV cache design
Start with simple concatenation in Phase 2A for clarity. Cache per layer holds K and V [B,A,S,D], length consistent across layers and request. Prefill all prompt tokens once; choose first output from last logits, then feed only most recent generated token to model on each subsequent step. Logical cache length corresponds to tokens already forwarded, not merely emitted. Reset between independent requests; verify chunked forward parity and no cross-request leakage. Memory theoretical bytes for dense K/V = 2*layers*B*A*S*D*bytes_per_element. In Phase 2B optionally allocate capacity once with indexed writes to avoid repeated concatenation, compare peak/allocated memory and short/long runtime. Do not claim attention is O(1) after caching; each decode query still attends to context.

## 8. Quantization proposal
First implement transparent weight-only INT8 (symmetric per output channel; scale=max(abs(w))/127, safe scale for all-zero rows, q=round(w/s) clipped to [-127,127]). Then optional INT4 signed group-wise (e.g. group 32 or 64, scale=max(abs(w))/7, use [-7,7]; explicit final group padding metadata). Pack two 4-bit codes per byte via a defined signed encoding; round-trip and validate shape. Preserve biases/norm in usable floating dtype. Reference dequantize to float then linear is educational, not automatically accelerated; never count packed storage while hiding full dequantized buffers. Quantized artifact format must include schema version, original shape, group size, scale dtype/shape, nibble ordering, encoding and source model revision. Keep quantized artifact generation local until license review. Int8 and int4 implementations should be separate from baseline. Fused execution only if hardware supports it and actual profiling justifies it.

## 9. Optional GPU optimization
Measure before custom code. Start with PyTorch eager CUDA and compare equivalent FP32/FP16 paths. Use Triton or supported backend for a standalone selected bottleneck e.g. row-wise stable softmax. Validate odd widths, tails, extreme values and dtype tolerances before integrating. Kernel benchmark independent from end-to-end. If CUDA/Triton unavailable on the user's OS, keep CPU work and document blockers; do not force a system migration. Flash/SDPA may be separate optimized backend; never pretend library operator is custom CUDA. CUDA graphs, KV preallocation, fusion are optional follow-ups after correctness, no fixed speedup promised.

## 10. Proposed layout (create as phases require)
src/infergrain/{config.py,loader.py,engine.py,generation.py,metrics.py,models/gpt2.py,layers/{attention.py,mlp.py},cache/kv.py,quantization/{int8.py,int4.py},kernels/softmax.py,cli.py}
tests/{test_shapes.py,test_attention.py,test_model.py,test_generation.py,test_cache.py,test_quantization.py,test_reference.py,test_kernels.py}
benchmarks/{run.py,eval.py,results/}
Do not generate empty placeholder files to suggest completed implementation. Public interfaces and names may evolve only with documentation and test updates.

## 11. Publishability
Use open-source code license only after owner selection. Model checkpoints and derived weights retain their applicable licenses. No assertion of package-name availability. Before PyPI: choose unique name, test clean installation, build wheel/sdist, add citations and license notices, review dependencies and don't publish without user instruction.
