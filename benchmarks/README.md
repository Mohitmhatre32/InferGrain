# Benchmarks
## Build the standalone Colab notebooks

From a Git checkout with the development dependencies installed, run

```sh
python scripts/build_colab.py
python scripts/build_gpu_colab.py
```

The first command creates `notebooks/InferGrain_Colab.ipynb` for Linux and
CUDA validation. The second creates `notebooks/InferGrain_4D_GPU.ipynb`.
Regenerate after source changes. Keep these private, generated copies and
downloaded results out of Git.

## Phase 4D hosted GPU matrix

Upload `notebooks/InferGrain_4D_GPU.ipynb` to a fresh GPU runtime and run
the six code cells. The notebook includes a copy of the source. It downloads
the same pinned GPT-2 checkpoint as Phase 4C. The test uses InferGrain's
greedy loop and an explicit Hugging Face eager loop, FP32 batch 1, with
and without caching. Each trial uses prompt IDs from zero through length
minus one. Both loops disable EOS stopping. Two warmups precede five
measured trials. CUDA synchronization brackets timing. Memory counters
include both resident models. Extra peak subtracts resident allocated bytes.

Prompt lengths 16, 64, 128, 256 and 512 cross output lengths 16, 32 and 64.
Mode order rotates. The JSON stores IDs in the order recorded in modes,
natural prompt checks, first differences, raw samples and summary rows.
A parity flag requires review even if all timings completed. Resume an
interrupted run by rerunning cell 5 in the same live session. Cell 6 exports
the JSON and CSV without model files. Rebuild using
`python scripts/build_gpu_colab.py` from the root after editing the runner.

## Phase 4 CPU diagnostic

Run `python -m benchmarks.profile_cpu` from the project root. The local
checkpoint is converted once to group-32 INT4. The control expands the same
rounded values into persistent FP32 weights. Both models share the same
numerical approximation. Both remain resident while RSS is sampled.

The layer comparison times block zero's MLP expansion on [1,1,768] inputs.
Generation times exclude setup and profiling. The JSON also contains CPU
operator times in microseconds for one separate cached forward after prefill.
Use the inclusive time of int4_reconstruct divided by decode_step for its
share. Adding parent and child durations would count the same work twice.
The summary CSV and raw JSON are saved under benchmarks/results/cpu-profile-*.

## Phase 3B packed INT4

Add `--int4` to the Phase 3A command to run FP32, INT8 and INT4 sequentially
in separate processes. The settings and evaluation text below apply to all three.
The INT4 scales cover 32 weights each. Code bytes include padding, while tensor
storage also counts scales and all unchanged weights. The temporary matrix
metric covers one FP32 weight matrix and excludes unpacking intermediates.
RSS is measured after each request. Each run writes the INT8 file under the
run ID and the INT4 file under that ID plus `.int4.safetensors`.

To restore a trusted local INT4 snapshot, use
`infergrain.quantization.int4.load_int4(fp32_model, path, revision=revision)`
with a matching GPT-2 model, a Path and the source revision from the run JSON.
This validation path constructs a quantized copy before loading, so allow
extra conversion memory. The input model stays unchanged.

## Phase 3A weight-only comparison

Run `python -m benchmarks.phase3a` from the project root with local weights.
The fixed CPU workload uses prompt IDs 0 through 15 and generates 16 tokens
with cache enabled and EOS stopping disabled. FP32 runs first, followed by
INT8 in a separate process. Each gets two warmups and five timed trials.
Timing excludes model load, conversion, snapshot writes and quality checks.
The engine reconstructs each INT8 matrix in FP32 during the timed forward.

The JSON and CSV configurations distinguish unique tensor bytes (tied storage
counted once), serialized bytes, scale bytes, code bytes and the theoretical
largest temporary weight matrix. Process RSS includes the Python runtime,
tokenizer and allocator after each trial. It does not measure peak conversion
or inference memory. The original FP32 checkpoint includes old attention masks
that InferGrain reconstructs, so compare tensor bytes for model storage.

The same Phase 2B passages are scored as whole sequences without caching.
Top-1 agreement compares every row including final positions, while loss
excludes the first target of each window. The three natural continuations
use cached decoding with eight outputs each. A changed token changes the
subsequent context, so inspect the first difference separately.
The generated safetensors file is a InferGrain state snapshot for a matching
quantized model, with versioned metadata under `infergrain`. To restore it,
use `safetensors.torch.load_model` on a matching `quantize_model` result.

## Phase 2B CPU comparison

Run from the project root with the Phase 1B checkpoint in `weights/gpt2`.
Use the interpreter containing the editable project and dev dependencies.
Keep the machine idle during measurement.

```powershell
$python = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $python -m benchmarks.run --help
& $python -m benchmarks.run --prompts 16 --outputs 16
& $python -m benchmarks.run
```

The last command runs the full matrix. Defaults are four CPU threads,
prompt lengths 16, 64, 128 and 256, and output lengths 16, 32 and 64.
Use `--threads`, `--warmup` (minimum 2) and `--repeats` (minimum 5) to customize.
The full run can take tens of minutes. Each combination that fits the model
context runs on the same FP32 weights, batch 1, in four modes. Hugging Face
uses eager GPT-2 and an explicit greedy loop. InferGrain uses its own greedy
loop. Both run with caching off and on, project all input positions, start
each request fresh and ignore EOS for the fixed output count. Each trial
rotates the order of the four modes. Warmups and measurements use identical
IDs from zero through prompt length minus one. An ID mismatch fails the run.

### Reading results

The printed path identifies a pair of files under `benchmarks/results/`.
The JSON keeps metadata, settings, untimed checks, generated IDs, raw trials,
skips and run status. The CSV has one row per completed configuration.
The runner updates both files after each four-mode workload. Check for
`status: complete` in JSON before treating a run as final. Blank CSV cells
represent null metrics. The output folder is ignored by Git.

- Timings use perf_counter after IDs are ready. Model loading and the untimed
  checks happen before warmups. Load times are separate in JSON. InferGrain
  includes tokenizer loading and HF loads the model alone, in that order.
- Prefill ends at the first forward return. TTFT ends after first-token
  selection. Decode throughput counts only the remaining N−1 predictions
  and is undefined for a single output. Total throughput counts all N outputs.
  Timing excludes text encoding and decoding, scoring and file writes.
- The CSV gives medians and nearest-rank p95 for each metric separately.
  With five repeats, p95 is the maximum sample. Higher latency is worse.
  The p95 throughput column describes the fast end of the observations.
- RSS is process memory in bytes sampled after each trial with **both**
  models resident. It cannot isolate cache storage or capture peak memory.
  Weight bytes describe the serialized safetensors file. GPU fields are null.

### Untimed checks

`benchmarks/compare.py` contains three original English passages reserved
for evaluation and three separate natural prompts for eight-token greedy
checks. JSON includes the exact text, generated IDs and SHA-256 of the
UTF-8 evaluation passages joined with newline characters, no trailing newline.
No special tokens are added. Treat each passage as an independent full
window. With caching, split each passage into two consecutive chunks and
retain state only within that passage. Compare all logits to uncached HF
at FP32 rtol=1e-4 and atol=1e-4. Sum FP32 next-token cross entropy over
positions 1 through length−1 in each window and divide by the total number
of targets before exponentiating. This small perplexity check tests numerical
consistency and does not establish broad language quality.

For the earlier fixed InferGrain-only check, use `python benchmarks/phase2a.py`.

### Recovering completed workloads
If a run stops, use the length flags to collect missing four-mode workloads.
Keep each source JSON beside its CSV. Run
`python -m benchmarks.combine first.json second.json` with the actual paths.
The command accepts disjoint workloads covering the default matrix exactly once.
It checks raw counts, output IDs, summaries, metadata and evaluation results.
The combined files retain source names and timestamps. An unfinished source
can contribute complete workloads only. Keep repeat measurements separate.
See [Phase 2B results](../PROGRESS.md#2026-12-23--phase-2b) for this machine.
