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

### Phase 2A walkthrough
Three cached tokens and two new tokens give absolute query positions 3 and 4.
Each head scores five keys. A 1 means visible.

```text
key position    0 1 2 3 4
query 3         1 1 1 1 0
query 4         1 1 1 1 1
```

For GPT-2 Small, each layer concatenates old and new keys along the token axis,
[1,12,3,64] plus [1,12,2,64] → [1,12,5,64]. Values grow identically.
Only the two new queries are needed. Attention still reads all visible keys
and values, and concatenation copies the prefix on each step.

With 16 prompt tokens and 16 outputs, prefill predicts output 1. The next 15
passes consume outputs 1 through 15. The final cache length is 31 since output
16 has not been forwarded. Each stored position costs 2 × 12 × 768 × 4 bytes
in FP32. At 256 positions that is 18 MiB of tensor data, excluding temporary
copies and allocator overhead. This is a calculation, not measured process memory.

### Phase 2B walkthrough
Suppose a request for 16 outputs spends 100 ms producing its first token
and 500 ms producing the rest. Decode speed is 15 / 0.5 = 30 tokens/s.
Overall speed is 16 / 0.6 ≈ 26.7 tokens/s. A longer prompt can increase
first-token latency even if later tokens arrive at the same rate.

For a fair engine comparison, fix prompt and output lengths, hardware,
thread count, dtype, weights and cache mode. Compare caching on and off
within the same engine to answer a different question. Look at raw trials
before interpreting small median differences. With only five observations
the nearest-rank 95th percentile is just the largest value observed.

## 3 — Quantization
A weight is approximated by q*scale. Lower bit width trades representational precision for storage, potential bandwidth savings. Packing, scale metadata and compute are separate concerns.
Exercise: quantize [-1,-0.5,0,0.5,1] using symmetric INT8 and reconstruct. Explain rounding and zero scales. Pack two signed 4-bit codes into one byte. Measure errors and model weight bytes; inspect runtime allocations separately.

### Phase 3A worked example
For a row [-1, -0.5, 0, 0.5, 1], the largest magnitude is 1.
Divide by 127 to get the scale. Divide each weight by that scale and
round to the nearest integer, with ties going to the even integer.
The codes are [-127, -64, 0, 64, 127]. Multiplying by 1/127 reconstructs
approximately [-1, -0.50394, 0, 0.50394, 1]. Zero rows get scale 1 and
all-zero codes, avoiding division by zero.

One GPT-2 MLP expansion has 3072 rows of 768 weights. Its 9,437,184 FP32
bytes become 2,359,296 code bytes plus 12,288 scale bytes. The bias stays
FP32. Each forward reconstructs the 9 MiB matrix temporarily. A smaller
stored model can therefore spend more time moving and converting data.

### Phase 3B worked example
INT4 gives each code four bits. For the group [-1, 0.5, 1], the scale is
1/7. Rounding and clipping to [-7, 7] gives [-7, 4, 7]. Two's complement
represents -7 as 1001 and 4 as 0100. Put the first code in the low nibble,
giving 01001001 (0x49). The last code occupies 0x07. Discard the unused
high nibble and reconstruct [-1, 4/7, 1]. Code -8 is valid for the generic
packer but reserved in the symmetric quantized format.

Each row is padded with zeros to a multiple of the group size before packing.
Groups never cross rows. A full 32-weight group uses 16 code bytes and four
scale bytes, or five bits per original weight including the scale. Embeddings,
normalization and biases remain FP32. Each projection unpacks and rescales
its weights before the FP32 matrix multiplication.

## 4 — GPU profiling
GPU parallelism, VRAM vs bandwidth, CPU dispatch, kernels, vectorization, synchronization and numerical precision. Prefill matrix-matrix behavior vs decode matrix-vector behavior often differ.
Exercise: profile before optimizing. Identify the operator consuming most time, write one small kernel only if justified, compare with the library operator and evaluate end-to-end difference.

### Phase 4 CPU finding
GPT-2 Small has four quantized projections per block and twelve blocks.
One new token therefore triggers 48 matrix reconstructions. For the MLP
expansion, even a single [1,1,768] input requires a [3072,768] matrix.
Expanding the weights once isolates this repeated work while keeping
rounding error fixed. It also leaves a full FP32 matrix in memory.
A fused kernel could unpack each group as it is consumed, avoiding the
temporary full matrix. Its benefit on a GPU remains unmeasured.

### Device selection
CPU and CUDA use the same GPT-2 tensor shapes. The model, token IDs, position
IDs, mask and per-layer key/value tensors must share the same device.
For a five-token prompt the first output comes from [1,5,50257] logits.
With caching, the next input has shape [1,1] and stays on the model device.
Only the selected scalar ID is read into Python for EOS and the result list.
CUDA work can be queued asynchronously. Synchronize at timing boundaries
so measurements include completed work. Simulated selection checks exercise
the policy, while actual numerical parity requires a CUDA machine.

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
