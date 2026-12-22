# Learn while building
At each phase, ask Codex to explain with a small numerical example, run the exercise yourself, then describe the result in your own words.

## 1 — Transformer math
- Token IDs vs embeddings; vocabulary head predicts distribution for next token.
- Q/K/V: projections of hidden vectors; similarity QK^T scaled by sqrt(head_dim); causal mask prevents future access.
- Softmax converts finite logits into probabilities; stable computation subtracts max.
- LayerNorm normalizes feature dimensions, residuals preserve information, MLP transforms each position.
Exercise: trace shapes for B=1,T=4,H=8,A=2. Build a 4x4 causal mask. Change final input token and verify earlier logits unchanged.
Explain: why GPT-2 uses absolute learned position embeddings and why weight mapping may transpose Conv1D matrices.

### Phase 1A walkthrough
For IDs `[1, 2, 3, 4]`, the leading 1 is the batch size. Learned position
vectors let the same token have different starting features in different slots.

| Step | Shape |
|---|---|
| Token IDs and positions 0 through 3 | [1,4] each |
| Token lookup plus position lookup | [1,4,32] |
| LayerNorm across 32 features, then combined QKV projection | [1,4,96] |
| Each of Q, K and V after splitting into four heads | [1,4,4,8] |
| Query-key scores divided by √8, mask, row softmax | [1,4,4,4] |
| Weighted values, merge heads, project and add input | [1,4,4,8] → [1,4,32] |
| LayerNorm, linear, gelu_new, linear, add residual | [1,4,32] → [1,4,128] → [1,4,32] |
| After two blocks, final LayerNorm and tied projection | [1,4,32] → [1,4,64] |

Each row is a query. Each column is a key. A 1 means visible.

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

For row two, equal visible scores give probabilities [0.5, 0.5, 0, 0].
If one value feature is [2, 6, 10, 12], its weighted result is 4.
Changing the last token cannot change the first three outputs. The test
`test_future_token_is_invisible` checks this across all 64 scores per row.

The reference stores Conv1D weights as [input, output]. Our linear layers
compute x times the transpose of their stored weights, so the test transposes
each projection once, even the square [32,32] matrix. Embeddings, biases and
normalization parameters retain their layout. The vocabulary head shares the
token table, so each score is a dot product with one token's embedding.

### Phase 1B walkthrough
For GPT-2 Small, a prompt of five tokens produces logits shaped [1,5,50257].
Only the final row predicts the next token. Greedy decoding takes the index
of its largest score. Softmax preserves the order, so we can skip it here.
For example, scores [0.2, 1.7, 0.4] select ID 1.

Append that ID and run all six tokens again. For eight new tokens we process
prefixes of lengths 5 through 12. The final prediction is returned immediately.
Prefill measures the first forward pass. Time to first token also includes
selection. Decode throughput counts the seven subsequent predictions.
It is undefined when the request produces fewer than two tokens.

The official checkpoint stores attention QKV weights as [768,2304].
The loader transposes to [2304,768] and leaves biases untouched. It reconstructs
the tied head from the [50257,768] token table and ignores the stored triangular
mask after checking its shape because attention builds the mask for each length.

## 2 — Prefill, decode and KV caching
Prefill computes all input tokens; greedy picks argmax of last logits; next step consumes one token. Cache old K/V for each layer. Memory grows with sequence length; attention still reads previous keys/values.
Exercise: draw P=3,T=2 mask with absolute offsets. Compare cached vs uncached logits for every step and record time for 16/128 context. Calculate theoretical cache memory for 12 layers, 12 heads, head dim 64 and 256 positions in FP32; compare measured allocation without claiming they are identical.

## 3 — Quantization
A weight is approximated by q*scale. Lower bit width trades representational precision for storage, potential bandwidth savings. Packing, scale metadata and compute are separate concerns.
Exercise: quantize [-1,-0.5,0,0.5,1] using symmetric INT8 and reconstruct. Explain rounding and zero scales. Pack two signed 4-bit codes into one byte. Measure errors and model weight bytes; inspect runtime allocations separately.

## 4 — GPU profiling
GPU parallelism, VRAM vs bandwidth, CPU dispatch, kernels, vectorization, synchronization and numerical precision. Prefill matrix-matrix behavior vs decode matrix-vector behavior often differ.
Exercise: profile before optimizing. Identify the operator consuming most time, write one small kernel only if justified, compare with the library operator and evaluate end-to-end difference.

## 5 — Engineering and reproducibility
A good inference project reports failed experiments as well as wins. Explain metric definitions, controlled variables, hardware and limitations. Compare to reproducible baselines. Avoid claims of new architecture or training when none done.
Exercise: document fastest configuration, its losses/trade-offs and next hypothesis. Explain project in 60 seconds and describe one bug discovered through tests.

## Learning log template
- Phase/date:
- Concept learned:
- What I implemented / what Codex implemented:
- Example and tensor shapes:
- Tests and outputs:
- One failure or confusing result:
- What I can now explain without Codex:
- Next question:
