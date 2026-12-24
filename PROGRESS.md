# Project progress
State — InferGrain 0.0.1 published on PyPI and verified on Windows CPU.

The current package, import and command are `infergrain`. Earlier entries
retain the names used when the experiments ran. For current commands see
[installation](README.md) and [notebook generation](benchmarks/README.md).

- [x] Phase 0 — user environment preflight
- [x] Phase 1A — tiny independent model and reference parity
- [x] Phase 1B — pretrained loading and generation
- [x] Phase 2A — KV cache
- [x] Phase 2B — reproducible benchmark suite
- [x] Phase 3A — INT8
- [x] Phase 3B — INT4 (experimental)
- [ ] Phase 4 — custom GPU kernel pending, no local CUDA device
- [x] Phase 4B — automatic FP32 device selection and CPU fallback
- [x] Phase 4C — Linux and NVIDIA CUDA parity on Colab
- [x] Manual Windows/Linux GitHub workflow execution
- [x] Phase 4D — extended GPU comparison with Hugging Face
- [x] Phase 5 — local packaging
- [x] Phase 5 — hosted wheel validation
- [x] TestPyPI 0.0.1 publication and installed wheel verification
- [x] Production PyPI 0.0.1 publication and CPU generation check

## Recorded evidence
### 2026-12-24 — Open-source contributions

Added [contributor instructions](CONTRIBUTING.md), README links, three
GitHub issue forms and a pull request checklist. Checked the YAML fields,
form links and local Markdown file targets. On Windows CPU,
`python -m ruff check .` passed and `python -m pytest -q` passed 103 tests
with 7 deselected and three existing Transformers warnings. The public
GitHub API returned 404 for the repository during this check. Public
visibility, Issues settings and live template rendering remain unverified.

### 2026-12-23 — Production PyPI 0.0.1

[Run #2](https://github.com/Mohitmhatre32/InferGrain/actions/runs/51398746283)
at `ce864e0` completed both jobs. Downloaded the [PyPI wheel](https://pypi.org/project/infergrain/0.0.1/)
using `python -m pip --isolated download --no-deps --only-binary=:all: infergrain`
and the source archive from its registry URL. Both matched the tested
TestPyPI files byte for byte. Both provenance records identified
`publish-pypi.yml` and the `pypi` environment with matching file digests.

Installed the production wheel into a separate target using existing
dependencies on Windows CPU with Python 3.12.10. Confirmed the import
path outside the checkout. Cached generation for "Artificial intelligence is"
reproduced the expected 16 token IDs using the local GPT-2 checkpoint.

### Production workflow preparation

Added the [manual production workflow](.github/workflows/publish-pypi.yml)
for the reviewed TestPyPI 0.0.1 files. The upload input defaults to false.
Checked the live TestPyPI metadata against the two pinned digests. Parsed
the workflow locally and ran its verification step using cached TestPyPI
responses. It accepted both reviewed files and rejected simulated yanked,
corrupt and missing files. GitHub execution and production authentication
remain unverified. See the [dry run instructions](docs/RELEASE.md#production-pypi).

### 2026-12-23 — TestPyPI 0.0.1

Downloaded the wheel and source archive via the TestPyPI JSON API. Both
[SHA-256 values](docs/RELEASE.md#testpypi-001-published-files) matched.
The registry's wheel provenance reports Mohitmhatre32/InferGrain,
publish-testpypi.yml and the testpypi environment. The README and 51
project files in the source archive matched the checkout at d6e3054 after
line ending normalization. Python modules in the published wheel matched
the local Colab candidate byte for byte. GPU tests used that earlier build.

Installed the downloaded wheel in a new Windows Python 3.12.10 venv with
dependencies from the local wheel cache. pip check passed. From a temporary
directory, `python -I -m pytest -q -o pythonpath=. <absolute-tests-directory> --import-mode=importlib`
passed 103 tests with 7 deselected and three existing Transformers warnings.
The console reported 0.0.1, CPU generation reproduced the expected 16 IDs,
and the cached benchmark wrote five JSON samples and one CSV summary row.

### TestPyPI workflow preparation

Added a manual TestPyPI workflow with publication disabled by default.
Checked YAML structure, job permissions, artifact names and the endpoint.
From outside the checkout, the installed Windows CPU candidate passed
`python -I -m pytest -q -o pythonpath=. <absolute-tests-directory> --import-mode=importlib`
with 103 passed, 7 deselected and three existing warnings. The supplied
GitHub dry run at d6e3054 passed with upload skipped. See the
[rehearsal instructions](docs/RELEASE.md#testpypi-rehearsal).

### 2026-12-23 — InferGrain 0.0.1 wheel on Colab

Reviewed the supplied wheel results.json and summary.csv. The wheel hash
matches the MIT candidate below. The GPT-2 checkpoint hash matches the
local copy. The notebook recorded `780c4aa (modified)`. Compared the
wheel's Python modules with commit `6a7916a` and found matching source
after normalizing line endings. The installed CLI selected cuda:0 with
caching and generated the expected 16 IDs.

Three prompts across CPU and GPU with caching off and on gave 12 passing
logit comparisons at rtol=atol=1e-4. All eight generated IDs per prompt
matched the CPU baseline. Largest reported absolute error was 0.00019836.
The reports contain summary errors and pass flags, not raw logits.

Linux, Python 3.13.18, Torch 2.14.1+cu130, Transformers 5.24.1, CUDA 13.0,
driver 580.82.07, Tesla T4 and Intel Xeon 2 GHz with two Torch threads.
GPT-2 Small FP32, batch one, IDs 0 through 15, 16 generated tokens, EOS
stopping disabled. Two warmups and five measured trials per mode. Recomputed
rates, medians and nearest-rank p95 from 20 samples and verified all four CSV
rows. All modes generated identical IDs. Decode rate excludes the first token.

| Device | KV cache | Median total ms | Median decode tokens/s | Peak allocated MiB |
|---|---|---:|---:|---:|
| CPU | Off | 2266.27 | 7.14 | — |
| CPU | On | 848.54 | 21.46 | — |
| T4 | Off | 174.95 | 92.17 | 490.61 |
| T4 | On | 158.69 | 102.41 | 488.70 |

GPU allocation includes resident tensors. Peak reserved memory was 534 MiB
in both GPU modes. This short hosted test measures the installed Python API
and excludes model loading. Only the generation CLI was exercised on CUDA.

### 2026-12-23 — MIT release candidate

The owner selected MIT with copyright 2026 Mohitmhatre32. Updated the
package metadata and raised the build backend minimum to setuptools 77.0.3
for SPDX license support. Runtime dependencies are unchanged.
Built the source archive using setuptools 80.9.0 and the wheel from that
archive with pip wheel in `dist/infergrain-0.0.1/`. Validated both metadata
records with packaging.metadata and compared the license and runtime
modules with the checkout. Regenerated the [Colab notebook](docs/RELEASE.md)
and verified its six cells compile and embed this wheel SHA-256

```text
c4cbba51b7505762ad00c801345bc478df0e64d8f89f5a3b293cd9b579ac7645
```

Windows CPU, Python 3.12.10. `python -m ruff check .` passed and
`python -m pytest -q` passed 103 tests with 7 deselected and three existing
warnings. Reinstalled the candidate in the Phase 5 environment offline.
Outside the checkout, pip check, version, 16-token generation and the
five-trial CPU benchmark with JSON and CSV validation passed.
Hosted validation was completed subsequently. Publication remains pending.

### 2026-12-23 — CPU compatibility

The supplied [GitHub Actions run #1](https://github.com/Mohitmhatre32/InferGrain/actions/runs/51355878207)
passed on ubuntu-latest and windows-latest at commit `780c4aa` in 3m 3s
overall. Both jobs used Python 3.12, CPU PyTorch and an editable install.
Both reported the same Node 20 warning. Updated checkout and setup-python
to v6 locally. A new hosted run is needed to verify the workflow update.

Generated the [wheel validation notebook](docs/RELEASE.md) with
`python scripts/build_colab.py --wheel dist/infergrain-0.0.1-py3-none-any.whl`.
Verified all six code cells compile and the embedded wheel matches the
local artifact byte for byte. On Windows CPU, `python -m ruff check .`
passed and `python -m pytest -q` passed 103 tests with 7 deselected and
three existing Transformers warnings. The Linux CUDA wheel run is pending.

### 2026-12-22 — Phase 0
Windows 11 AMD64 build 26300, Intel Core i5-12450H, Intel UHD Graphics.
Initial free disk 20.42 GiB, RAM 3.32 GiB available of 15.70 GiB.
PyTorch reported no CUDA build or devices. No nvidia-smi detected.

```powershell
python scripts/preflight.py
.\.venv\Scripts\python.exe scripts/preflight.py
python -m venv --system-site-packages .cache/phase1
$python = ".\.cache\phase1\Scripts\python.exe"
& $python -m pip install --no-build-isolation -e ".[dev]"
& $python scripts/preflight.py
& $python -m pytest -q
& $python -m ruff check .
```

The existing .venv had only pip. The separate local environment reused host CPU
PyTorch. The first pip attempt was blocked by sandbox networking, then succeeded
with network access. Pip reported inherited conflicts involving google-genai,
mcp, sse-starlette, storage3 and supabase-auth. Left those unrelated packages unchanged.
Python 3.12.10, torch 2.14.0, transformers 5.27.1, safetensors 0.8.0,
numpy 2.5.2, pytest 9.1.1, ruff 0.17.8, psutil 7.1.2.
Scaffold alone passed 1 test. Fixed Ruff BLE001 in scripts/preflight.py by
narrowing the torch probe exception types. Lint then passed.

### 2026-12-22 — Phase 1A
Added src/nanoinfer/config.py and models/gpt2.py under the package, updated
its __init__.py description, README.md and docs/LEARNING.md. Added
tests/test_model.py and tests/test_reference.py. The first model test run
failed collection on missing nanoinfer.config before implementation.

```powershell
$python = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $python -m pytest -q -s
& $python -m ruff check .
```

18 passed (1 scaffold, 14 model checks, 3 reference cases). Ruff passed.
README example printed `torch.Size([1, 4, 64])`. Local GPT2LMHeadModel seed
1234, eager attention, eval and inference mode, CPU FP32, cache off, batch 1.
Strict test-only state mapping. All logits passed rtol=1e-4, atol=1e-5.

| Token IDs | Max absolute error | Mean absolute error | Matching argmax positions |
|---|---:|---:|---:|
| 0 | 2.9802322e-08 | 9.1968104e-09 | 1/1 |
| 63, 2, 2, 9 | 0 | 0 | 4/4 |
| 0 through 31 | 1.1920929e-07 | 7.0055535e-09 | 32/32 |

No pretrained weights, decoding, GPU tests or benchmarks. No outstanding Phase 1A blockers.

### 2026-12-22 — Phase 1B
Phase 1A recheck passed 18 tests and Ruff. Preflight confirmed the same CPU and
versions as Phase 0, 20.22 GiB free disk and no CUDA. Added loader.py, engine.py,
generation.py and the package export in src/nanoinfer. Updated test_reference.py
to exercise the shared mapping, added test_generation.py, test_loader.py and
test_pretrained.py, and updated README.md and docs/LEARNING.md.

Approved one-time download on this workspace. For a fresh checkout run only
after approving about 551 MB of network traffic. Skip if already present.

```powershell
$env:HF_HUB_OFFLINE='0'; $env:HF_HUB_DISABLE_XET='1'; .\.cache\phase1\Scripts\python.exe -c "from huggingface_hub import snapshot_download; print(snapshot_download('openai-community/gpt2',revision='607a30d783dfa663caf39e06633721c8d4cfcd7e',local_dir='weights/gpt2',allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt'],token=False))"
Get-FileHash weights/gpt2/model.safetensors
```

Checkpoint size 548105171 bytes. SHA-256 matched the pinned Hub metadata
`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.
Git ignores weights/gpt2. No system software or new dependencies installed.

```powershell
$python = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $python -m pytest -q -s
& $python -m pytest -q -s -m integration -x
& $python -m ruff check .
```

42 default tests passed, 3 integration cases deselected. All 3 passed separately.
Ruff passed. GPT-2 Small, CPU FP32, eval and inference mode, single sequence,
no cache, eager HF reference. All prompt logits checked with rtol=atol=1e-4.
Both loops disabled EOS stopping for exactly eight new tokens each.

| Prompt | Max absolute error | Mean absolute error | Prompt argmax | New IDs matching |
|---|---:|---:|---:|---:|
| The capital of France is | 0 | 0 | 5/5 | 8/8 |
| 2 + 2 = | 0 | 0 | 4/4 | 8/8 |
| Hello, world!\nHow are you? | 0 | 0 | 9/9 | 8/8 |

Both models continued the arithmetic prompt with an incorrect answer.
Parity measures implementation agreement only. The separate README example
with EOS enabled produced 16 new tokens for `Artificial intelligence is`:
` a new field of research that has been in the works for a while now.`
No performance comparison or caching attempted. No Phase 1B blockers.

### 2026-12-22 — Phase 2A
Rechecked Phase 1B (42 offline and 3 integration passes). Added cache/kv.py,
updated models/gpt2.py, engine.py and generation.py for request-local K/V
concatenation, absolute positions and offset causal masks. Added test_cache.py,
updated generation, loader and pretrained tests, both READMEs and docs/LEARNING.md.
Default remains uncached. No new downloads or installations.

```powershell
$python = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $python scripts/preflight.py
& $python -m pytest -q -s
& $python -m pytest -q -s -m integration -x
& $python -m ruff check .
& $python benchmarks/phase2a.py
```

49 offline tests passed, 3 integration tests passed separately, Ruff passed.
The former rejection of caching was replaced by positive loader and decoding checks.
Chunked and single-token tests check cache shape, reset, rejection of overflow,
isolation and causal visibility. Cached README example matched Phase 1B output.
Cached vs recomputed final-position logits across eight predictions per prompt
passed unchanged FP32 tolerances (absolute plus relative, both 1e-4).

| Prompt | Max absolute error | Mean absolute error | Greedy IDs matching baseline and HF |
|---|---:|---:|---:|
| The capital of France is | 0.000106812 | 0.0000184113 | 8/8 |
| 2 + 2 = | 0.000167847 | 0.0000315038 | 8/8 |
| Hello, world!\nHow are you? | 0.000152588 | 0.0000168063 | 8/8 |

Fixed CPU comparison on Windows 11, Intel i5-12450H, 4 Torch threads, Python
3.12.10, torch 2.14.0+cpu, transformers 5.27.1. Same Phase 1B GPT-2 Small
revision, NanoInfer eager FP32, batch 1, prompt IDs 0 through length minus one,
seed 42, EOS stopping off, 16 outputs (15 decode steps). Both modes returned
identical IDs on every trial. Alternating order, 2 warmups and 5 measured
trials per configuration. perf_counter excludes loading and tokenization.

| Prompt | Cache | Median TTFT ms | Median decode tok/s | Median total ms | p95 total ms |
|---:|---|---:|---:|---:|---:|
| 16 | off | 45.90 | 20.00 | 796.00 | 978.52 |
| 16 | on | 41.43 | 49.23 | 351.79 | 377.01 |
| 128 | off | 297.65 | 3.35 | 4751.03 | 6343.50 |
| 128 | on | 283.21 | 35.46 | 706.23 | 929.46 |

Raw JSON and summary CSV are local under `benchmarks/results/phase2a-20261222T164927Z.*`.
Nearest-rank p95 is the maximum of five observations. Cached p95 TTFT for
128 tokens was higher (359.47 vs 330.61 ms). These small samples do not
establish a first-token speedup. Process memory was not measured.

### 2026-12-23 — Phase 2B
The existing benchmarks/run.py and compare.py had produced 44 complete cases
on Dec 22 before the run stopped with status running. Preserved the original
files. Ran the missing 256/64 workload and a separate 16/16 repeat on Dec 23.
Added benchmarks/combine.py and tests/test_combine.py. Verified raw trials,
CSV summaries, matching metadata, quality checks and IDs across all four modes.

```powershell
$py = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $py scripts/preflight.py
& $py -m pytest -q
& $py -m pytest -q -m integration
& $py -m ruff check .
& $py -m benchmarks.run --prompts 256 --outputs 64
& $py -m benchmarks.run --prompts 16 --outputs 16
& $py -m benchmarks.combine benchmarks/results/phase2b-20261222T165508059137Z.json benchmarks/results/phase2b-20261223T122512350436Z.json
```

64 offline tests and 3 integration cases passed. Ruff passed. The reference
loop uses the older past_key_values alias, which produced three deprecation
warnings in pytest. Retained the measured code for consistency across sessions.
For a fresh full run use `& $py -m benchmarks.run`.

Combined local files under `benchmarks/results/matrix-20261223T123750708651Z`
(.json and .csv) cover 48 cases and 240 timed trials. Source sessions are
identified per row. Windows 11, i5-12450H, 4 threads, Python 3.12.10,
Torch 2.14.0+cpu, Transformers 5.27.1, GPT-2 Small revision
607a30d783dfa663caf39e06633721c8d4cfcd7e, FP32 eager, batch 1, seed 42.
Explicit greedy loops, fixed IDs, EOS disabled. Two warmups then five repeats.
For 256 prompt tokens and 64 outputs, decode counts 63 predictions.

| Engine | Cache | Median TTFT ms | Median decode tok/s | Median total ms | p95 total ms |
|---|---|---:|---:|---:|---:|
| HF | off | 619.91 | 1.58 | 40550.63 | 58086.03 |
| NanoInfer | off | 506.44 | 1.63 | 39253.99 | 42189.47 |
| HF | on | 546.25 | 31.25 | 2602.52 | 5957.60 |
| NanoInfer | on | 555.66 | 34.35 | 2389.58 | 2787.23 |

NanoInfer had slower cached TTFT here. Its uncached 128/64 median total
also exceeded HF (21921 vs 21719 ms). Nearest-rank p95 is the maximum of five.
The separate 16/16 repeat (phase2b-20261223T123646187505Z) gave 39.42 cached
NanoInfer decode tok/s versus 16.6 previously. Do not pool sessions or infer
stable rankings. Process RSS includes both models and is not peak memory.
Load durations are separate in the JSON. No profiling evidence for preallocation.

Three evaluation windows (28, 27, 26 tokens) gave 78 next-token targets.
PPL was 35.640858 uncached and 35.640876 cached for both models. Against
uncached HF, uncached errors were zero. Both cached paths had maximum absolute
error 0.000152588 and mean 0.00000998743, within the combined FP32 tolerance.
All 24 natural-prompt predictions agreed. See benchmarks/README.md for scope.

### 2026-12-23 — Phase 3A
Verified all 48 Phase 2B configurations and reran the original 64 offline tests.
Added src/nanoinfer/quantization/int8.py, tests/test_quantization.py and
benchmarks/phase3a.py. Updated both READMEs and docs/LEARNING.md.
The opt-in conversion deep-copies GPT-2, replacing 48 projections. Embeddings,
tied output head, biases and LayerNorm stay FP32. No source checkpoint changes.

```powershell
$py = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $py scripts/preflight.py
& $py -m pytest -q tests/test_quantization.py
& $py -m benchmarks.phase3a
& $py -m pytest -q
& $py -m pytest -q -m integration
& $py -m ruff check .
```

Eight targeted offline checks passed. Full suite passed 72 offline tests
(three pre-existing HF warnings), four integration tests and Ruff.
Local JSON, CSV and safetensors share the base name
`benchmarks/results/phase3a-20261223T124332149444Z`. Recomputed timing summaries,
verified saved tensors against fresh conversion and checked the revision and
48-layer metadata. Reloaded the state and ran the README example.

Same GPT-2 Small revision and software as Phase 2B. Intel i5-12450H,
Windows 11, four threads, PyTorch 2.14.0+cpu, FP32 compute, batch 1,
cache on, 16 prompt IDs and 16 fixed outputs. Identical timed IDs.
Separate processes, FP32 first, two warmups, five trials per mode.

| Metric | FP32 | INT8 weights |
|---|---:|---:|
| Persistent tensor bytes | 497759232 | 243287040 |
| Serialized bytes including file metadata | 548105171 | 243309216 |
| Median post-trial RSS bytes | 913031168 | 664231936 |
| Median TTFT ms | 151.96 | 290.72 |
| Median decode tokens/s | 13.44 | 5.08 |
| Median total ms | 1311.66 | 3236.56 |
| p95 total ms (five-sample maximum) | 1455.27 | 3355.50 |
| Perplexity on 78 targets | 35.64086 | 35.58876 |

INT8 uses 84934656 code bytes and 331776 scale bytes. The largest temporary
weight is 9437184 bytes. Conversion took 1648.60 ms outside inference timing.
RSS is a process snapshot, not peak memory. This implementation was slower
and the fixed run order limits generalization. The small PPL change does
not establish better quality. Across 81 logit rows, mean absolute error was
0.42014 and maximum 1.87987. Top-1 agreed on 79 rows. The two changes had
FP32 margins of 0.0182 and 0.0516. Two of three eight-token continuations
matched exactly. For “How can a small boat” at prediction four, the common
prefix gave “boat” a 0.0397 logit lead over “vessel” in FP32. INT8 reversed
the ranking by 0.0296. No fused compute or INT4 work performed.

### 2026-12-23 — Phase 3B
Rechecked the nine Phase 3A quantization tests including local GPT-2. Added
src/nanoinfer/quantization/int4.py and tests/test_int4.py. Extended the shared
benchmarks/phase3a.py runner and updated both READMEs and docs/LEARNING.md.
The 48 block projections use groups of 32, FP32 scales, symmetric codes
from -7 to 7, signed two's complement and low nibble first. Embeddings,
tied head, normalization and biases stay FP32. Conversion uses a private copy.

```powershell
$py = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $py scripts/preflight.py
& $py -m pytest -q tests/test_quantization.py -m 'not cuda'
& $py -m pytest -q tests/test_int4.py
& $py -m benchmarks.phase3a --int4
& $py -m ruff check .
& $py -m pytest -q
& $py -m pytest -q -m integration
```

80 offline tests and 5 pretrained integration tests passed. Ruff passed.
Three existing HF reference deprecation warnings remain. Checked signed codes,
padding, malformed data, deterministic reconstruction, cache parity and reload.
Local files share the base benchmarks/results/phase3b-20261223T125426036718Z
with extensions .json, .csv, .safetensors (INT8) and .int4.safetensors.
Verified CSV summaries against raw trials and reloaded the real INT4 snapshot.
All 84,934,656 converted weights were within half a group scale plus 1e-6.
Weight mean absolute error was 0.010364 and maximum 1.21162.

GPT-2 Small revision 607a30d783dfa663caf39e06633721c8d4cfcd7e, Windows 11,
i5-12450H, Python 3.12.10, Torch 2.14.0+cpu, Transformers 5.27.1. Four threads,
FP32 compute, cached batch 1, prompt IDs 0 through 15, 16 outputs, EOS disabled.
Sequential fresh processes in table order, two warmups and five measured trials
each. Times exclude loading and conversion. P95 is the maximum of five.

| Metric | FP32 | INT8 | INT4 |
|---|---:|---:|---:|
| Persistent tensor bytes | 497759232 | 243287040 | 211104768 |
| Serialized bytes | 548105171 | 243309216 | 211128600 |
| Median post-trial RSS bytes | 914812928 | 687222784 | 755359744 |
| Median TTFT ms | 44.57 | 102.15 | 111.67 |
| Median decode tokens/s | 44.95 | 16.84 | 11.19 |
| Median total ms | 378.46 | 992.05 | 1464.37 |
| p95 total ms | 387.25 | 1350.43 | 1550.77 |
| PPL on 78 targets | 35.64086 | 35.58876 | 42.38866 |
| Matching top predictions / 81 | 81 | 79 | 64 |
| Mean / max logit error vs FP32 | 0 / 0 | 0.420 / 1.880 | 4.528 / 17.297 |

INT4 uses 42,467,328 packed bytes and 10,616,832 scale bytes. Unpacking adds
intermediates alongside a temporary FP32 matrix up to 9 MiB. RSS is sampled
after inference, not at peak. Smaller storage did not deliver faster generation
or lower RSS than INT8. Fixed order and CPU variation limit timing conclusions.
All modes generated the same count, but INT4 diverged from the other two on
the first synthetic prediction. One of three eight-token natural continuations
matched FP32 exactly. On the two changed prompts, FP32 leads of 0.0397
and 0.0466 reversed to INT4 deficits of 0.6478 and 0.1087 at the first
different prediction. The small evaluation set cannot establish general quality.
No GPU work, new downloads or publication.

### 2026-12-23 — Phase 4 hardware check and CPU alternative
Windows 11 build 26300 reports Intel UHD Graphics driver 32.0.101.7076.
Torch 2.14.0+cpu reported zero CUDA devices, no CUDA build, XPU unavailable
and CPU-only profiler activities. No nvidia-smi, nvcc or Triton detected.
GPU parity, CUDA timing and custom GPU kernel work remain blocked. No installs,
driver changes or production inference changes. Added benchmarks/profile_cpu.py,
tests/test_profile_cpu.py and documentation.

```powershell
$py = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $py scripts/preflight.py
& $py -m benchmarks.profile_cpu
& $py -m pytest -q
& $py -m pytest -q -m integration
& $py -m pytest -q tests/test_profile_cpu.py
& $py -m ruff check .
```

81 offline tests passed with three existing HF deprecation warnings, 5 integration
tests passed, targeted profiler test passed after adding trace-count assertions,
and Ruff passed. JSON and CSV under benchmarks/results/cpu-profile-20261223T125953578636Z.

GPT-2 Small, same Phase 3B revision, Intel i5-12450H, four threads, Python 3.12.10,
Torch 2.14.0+cpu, Transformers 5.27.1. Both variants use the same group-32
INT4 reconstruction values and FP32 arithmetic. Batch 1, cache enabled,
prompt IDs 0 through 15, 16 outputs with EOS disabled. Two warmups and five
trials in alternating order. Each layer sample averages ten calls.

| Strategy | Tensor MB | Median MLP expansion ms | Median TTFT ms | Median decode tok/s | Median total ms | p95 total ms |
|---|---:|---:|---:|---:|---:|---:|
| Unpack on every call | 211.10 | 1.808 | 109.35 | 11.64 | 1403.08 | 1481.45 |
| Expand once to FP32 | 497.76 | 0.178 | 50.96 | 47.96 | 361.32 | 367.02 |

Layer output and prompt logits matched exactly (max and mean error zero).
All 16 generated IDs agreed. One separately instrumented cached forward
spent 85.91 of 119.25 ms in 48 reconstruction calls (72.0%). Instrumentation
adds overhead. P95 is the maximum of five. RSS includes both variants.
One-time expansion removes the persistent storage saving and retains INT4
rounding error. It remains a diagnostic control only.

Candidate for a future compatible GPU: fuse signed nibble unpacking, group
scaling and single-token matrix-vector multiplication. First profile the GPU
to confirm the bottleneck. Check tails, odd widths and bias against the eager
fallback, then measure synchronized layer and generation times before adoption.

### 2026-12-23 — Phase 4B device selection
Added src/nanoinfer/device.py and tests/test_device.py. Updated the local
engine loader, generation loop and GPT-2 validation for CPU and CUDA FP32.
The loader defaults to auto. CUDA runtime failures during selection or transfer
warn and fall back in auto mode only. Explicit requests are strict. CPU tests,
benchmarks and quantization examples pin CPU. Updated README, ROADMAP and
LEARNING. Added a manual Ubuntu/Windows workflow for the default offline suite.

```powershell
$py = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $py scripts/preflight.py
& $py -m ruff check .
& $py -m pytest -q
& $py -m pytest -q -m "integration and not cuda"
& $py -m pytest -q -rs -m cuda
```

Windows 11, Python 3.12.10, Torch 2.14.0 CPU, Transformers 5.27.1.
92 offline and 5 pretrained CPU tests passed. Ruff passed. Three existing HF
benchmark deprecation warnings remain. Both CUDA tests skipped with hardware
and build prerequisites. Auto selected CPU for local GPT-2 and reproduced
the Phase 1B example's 16 IDs. Simulated CUDA selection and failure checks
passed. No CUDA timing or parity claim. WSL listed only docker-desktop and
the Docker Linux engine was offline. Parsed the workflow YAML locally and
confirmed both OS entries. No hosted workflow, Linux run, installs or pushes.

### 2026-12-23 — Phase 4C notebook preparation
Open notebooks/NanoInfer_Colab.ipynb in a fresh hosted GPU runtime. Execute
the six code cells in order and save NanoInfer-results.zip before disconnecting.
The notebook embeds a source snapshot. Regenerate after source edits with
`python scripts/build_colab.py`. No pretrained weights or credentials are embedded.

Ruff and nbformat validation passed. Compiled all six cells. A Windows CPU
rehearsal used a temporary local wheel install, existing dependencies and the
local checkpoint in place of Linux detection and network downloads. All six
CPU prompt/cache comparisons passed. Two CPU benchmark rows and the ZIP
were generated in temporary storage. The Colab browser download, Linux install
and NVIDIA checks have not run. Review hosted JSON and CSV before claiming parity.

### 2026-12-23 — Phase 4C hosted evidence
Reviewed the supplied results.json and summary.csv from the Colab run at
13:20:38 UTC. Verified the checkpoint hash, 20 raw timing trials, all CSV
summaries and 12 reported prompt comparisons. All eight generated IDs per
comparison matched CPU. Maximum reported absolute error was 0.000198364
within the combined FP32 allowance (rtol and atol both 1e-4).

Linux x86-64, Python 3.13.18, Torch 2.14.1+cu130, Transformers 5.24.1,
Tesla T4 driver 580.82.07, Intel Xeon 2 GHz with two CPU threads.
GPT-2 Small FP32 batch 1, prompt IDs 0–15, 16 fixed outputs, 2 warmups
and 5 repeats. Both devices generated the same IDs. Median decode rates
were 7.42 and 21.40 tok/s on CPU, 90.73 and 104.21 tok/s on GPU (cache
off and on respectively). Cached median total was 829.53 ms on CPU and
155.18 ms on GPU. This was NanoInfer only. Windows CUDA is untested.

### Phase 4D — GPU comparison prepared
Added benchmarks/gpu_matrix.py, tests/test_gpu_matrix.py and
scripts/build_gpu_colab.py. Shared setup with scripts/build_colab.py.
Generated notebooks/NanoInfer_4D_GPU.ipynb. See benchmarks/README.md.

```powershell
$py = ".\.cache\phase1\Scripts\python.exe"
& $py scripts/build_gpu_colab.py
& $py -m ruff check .
& $py -m pytest -q
```

Ruff passed. 93 offline tests passed with three existing HF warnings.
Validated notebook format and compiled all six code cells. Windows CPU
rehearsal with installed dependencies and the local checkpoint passed three
natural prompts and all four 16/16 configurations through ZIP creation.
The test harness substituted CPU for CUDA and skipped Colab-specific
installation, network access and browser download. Awaiting the hosted
60-configuration run. No Phase 4D GPU speed or memory claims yet.

### 2026-12-23 — Phase 4D hosted results
Reviewed the supplied NanoInfer-4D-results JSON and CSV. Verified both hashes,
300 samples and 60 summaries for 15 workloads, two engines and both cache modes.
All three natural and 15 synthetic comparisons matched greedy IDs and passed
the combined FP32 tolerance. Maximum prompt error was 0.00174713 at 512 tokens.
Tesla T4, Torch 2.14.1+cu130, Transformers 5.24.1, eager FP32, batch 1,
two warmups, five trials per mode. At 512/64 median cached generation took
680.80 ms in NanoInfer and 718.42 ms in HF. NanoInfer won 14/15 cached and
4/15 uncached total latency comparisons. Additional peak GPU allocation
was higher for NanoInfer throughout. Shared Colab timings varied substantially.

### 2026-12-23 — Phase 5 local developer package

Added the console entry point and module launcher, an example, CLI tests,
archive rules and [release checklist](docs/RELEASE.md). Both commands call
the independent FP32 engine. The CLI defaults to automatic device selection
and KV caching. The Python API keeps its previous cache default.

Windows 11, Python 3.12.10, CPU. Used the existing development environment
for the build and tests. Used a separate venv without system site packages
and a local wheel directory populated with pip download for installation.

```powershell
$py = ".\.cache\phase1\Scripts\python.exe"
& $py scripts/preflight.py
& $py -m ruff check .
& $py -m pytest -q
& $py -m pytest -q -m "integration and not cuda"
& $py -c "from setuptools.build_meta import build_sdist; print(build_sdist('dist'))"
& $py -m pip wheel --no-cache-dir --no-build-isolation --no-deps --no-index --wheel-dir dist dist/nanoinfer_educational-0.0.1.tar.gz
python -m venv .cache/phase5
$clean = ".\.cache\phase5\Scripts\python.exe"
& $clean -m pip install --no-index --no-cache-dir --find-links .cache/phase5-wheels dist/nanoinfer_educational-0.0.1-py3-none-any.whl
```

Ruff passed. 103 offline tests passed with 7 deselected and three existing
Transformers deprecation warnings. Five pretrained CPU tests passed.
Both archives contain all runtime modules and exclude model weights,
virtual environments and benchmark results. The previous Linux/T4
experiments covered the engine. The packaged CLI still needs Linux and CUDA
validation. No public release, project license selection or custom kernel.

The [clean install checks](docs/RELEASE.md) passed from a temporary directory
outside the checkout with Hugging Face offline. pip check found no conflicts.
Python in isolated mode imported NanoInfer from the new venv's site-packages.
The console reported 0.0.1. With Torch 2.14.0 and Transformers 5.27.1,
automatic selection used CPU. The module command continued "Artificial
intelligence is" with " a new field of research that has been in the works
for a while now." (16 tokens). The cached CPU console benchmark completed
two warmups and five measured 16/16 runs. Verified five JSON samples,
16 generated IDs and one CSV summary row.

### 2026-12-23 — InferGrain rename

Renamed the local distribution, Python package and CLI to `infergrain` 0.0.1.
Kept compatibility for reading old INT4 metadata and CPU benchmark labels.
Rebuilt both standalone notebooks with the scripts above and compiled all
code cells without executing Colab. The generated notebooks stay local.

Windows CPU rerun with the Phase 5 development interpreter and offline mode

```powershell
& $py -m ruff check .
& $py -m pytest -q
& $py -m pytest -q -m "integration and not cuda"
& $py -c "from setuptools.build_meta import build_sdist; print(build_sdist('dist'))"
& $py -m pip wheel --no-cache-dir --no-build-isolation --no-deps --no-index --wheel-dir dist dist/infergrain-0.0.1.tar.gz
& $clean -m pip install --no-index --no-deps --no-cache-dir dist/infergrain-0.0.1-py3-none-any.whl
```

Ruff passed, 103 offline tests and five pretrained CPU tests passed. Reused
the isolated Phase 5 environment with the previous distribution still
installed. Outside the checkout, pip check passed, the import resolved to
the installed infergrain package and the console reported 0.0.1.
Generation reproduced the original 16 IDs. The cached benchmark produced
five samples and one CSV summary. No Linux or GPU rerun for this rename.
