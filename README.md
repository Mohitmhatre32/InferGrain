# InferGrain
InferGrain is an educational GPT-2 Small inference engine with its own PyTorch
forward pass, greedy decoder and optional per-request KV cache. It accepts
one unpadded sequence. Hugging Face supplies configuration and tokenization.
FP32 inference has run on Windows CPU and Linux CPU and CUDA (Tesla T4).
The INT8 and packed INT4 weight experiments are CPU-only.

InferGrain code is available under the [MIT license](https://github.com/Mohitmhatre32/InferGrain/blob/main/LICENSE). Model weights,
tokenizer files and dependencies have their own licenses.

## Get help and contribute

You can help with a bug report, a small example, a documentation fix or a code change.
You can run the default tests on a CPU without downloading GPT-2 weights.

| What would you like to do? | Where to start |
|---|---|
| Report a bug | [Search existing issues](https://github.com/Mohitmhatre32/InferGrain/issues?q=is%3Aissue) or [open a bug report](https://github.com/Mohitmhatre32/InferGrain/issues/new?template=bug_report.yml). Include a small example and what you expected. |
| Suggest an improvement | [Request a feature](https://github.com/Mohitmhatre32/InferGrain/issues/new?template=feature_request.yml) and describe the problem it would solve. |
| Ask a usage question | [Open a question](https://github.com/Mohitmhatre32/InferGrain/issues/new?template=question.yml) with the command you tried. |
| Fix something yourself | Follow the [contribution guide](https://github.com/Mohitmhatre32/InferGrain/blob/main/CONTRIBUTING.md) to set up a fork, run tests and submit a pull request. |

Keep private prompts, credentials, model files and security vulnerabilities out of public issues.

## Install from PyPI

Use Python 3.11+ in a fresh virtual environment. On Windows run
`python -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. On Linux use
`python3 -m venv .venv` and `source .venv/bin/activate`.
Select a [PyTorch build](https://pytorch.org/get-started/locally/) for your
hardware, then install [InferGrain](https://pypi.org/project/infergrain/).

```sh
python -m pip install infergrain
infergrain --version
```

### Local development alternatives

```sh
python -m pip install .
# Alternatively, from a local build
python -m pip install dist/infergrain-0.0.1/infergrain-0.0.1-py3-none-any.whl
```

If upgrading from NanoInfer,
replace the old import and CLI name with `infergrain`. The local GPT-2
checkpoint can stay in place. See [release notes](https://github.com/Mohitmhatre32/InferGrain/blob/main/docs/RELEASE.md).

## Quick start

Use a trusted local GPT-2 Small folder containing model.safetensors, config.json
and the matching tokenizer files. The default folder is `weights/gpt2` under
your working directory. The package contains no weights and never fetches them.
For a fresh checkout see the optional pinned download in [Phase 1B](https://github.com/Mohitmhatre32/InferGrain/blob/main/PROGRESS.md).

```sh
infergrain --version
infergrain generate --model weights/gpt2 --prompt "Artificial intelligence is" --max-new-tokens 16
infergrain generate --model weights/gpt2 --prompt "Hello" --device cpu --no-cache --json
infergrain bench --model weights/gpt2 --prompt-len 16 --max-new-tokens 16 --cache
```

Use `python -m infergrain` if the console command is outside PATH.
Both commands default to automatic device selection and cached FP32 inference.
Generation prints only the continuation. JSON includes IDs, device and timing.
The benchmark uses cyclic IDs starting at zero, disables EOS stopping, and
writes JSON trials and a CSV summary under `benchmarks/results/` or
`--output-dir`. It runs at least two warmups and five repeats. Decode rate
excludes the first prediction and is undefined for a single output.
Use [the Python example](https://github.com/Mohitmhatre32/InferGrain/blob/main/examples/generate.py) for prompt plus continuation.

## Measured results

On a Colab Tesla T4, Linux, PyTorch 2.14.1+cu130 and Transformers 5.24.1,
GPT-2 Small FP32, batch 1, 512 input and 64 output tokens, two warmups
and five timed trials per configuration yielded these medians.

| Engine | Cache | Decode tokens/s | Total ms |
|---|---|---:|---:|
| Hugging Face eager | Off | 16.26 | 3908.23 |
| InferGrain | Off | 14.79 | 4315.42 |
| Hugging Face eager | On | 95.38 | 718.42 |
| InferGrain | On | 99.54 | 680.80 |

Across 15 matched workloads, InferGrain had lower median total latency in
14 cached and four uncached comparisons. It used more incremental peak
GPU allocation in all 30 comparisons. Short trials varied considerably.
These measurements compare explicit greedy loops with eager attention.
See [benchmark details](https://github.com/Mohitmhatre32/InferGrain/blob/main/benchmarks/README.md). Windows CUDA, lower-precision
GPU inference and custom GPU kernels remain unverified.

## Device selection on Windows and Linux

```python
from infergrain import InferenceEngine

engine = InferenceEngine.from_pretrained("openai-community/gpt2", use_kv_cache=True)
print(engine.device)
print(engine.generate("Artificial intelligence is", 16).text)
```

| Device request | Behavior |
|---|---|
| `"auto"` (default) | Prefer PyTorch's current CUDA device. Use CPU if unavailable. |
| `"cpu"` | Force CPU without probing CUDA in the selector. |
| `"cuda"` | Require the current CUDA device. |
| `"cuda:1"` | Require the second visible CUDA device (zero-based). |

Auto logs a warning and uses CPU if CUDA initialization or model transfer raises
a runtime error. Explicit CUDA requests fail on unavailable hardware. Errors
during generation propagate. Use a CUDA-enabled PyTorch installation for GPU
execution. Only FP32 is enabled. The existing CPU benchmarks and quantization
examples request CPU explicitly. Direct `InferenceEngine(model, eos_id)`
keeps the supplied model on its existing device.

From the project root with the editable project and dev dependencies installed,
use `python` in an activated environment on either OS.

```sh
python scripts/preflight.py
python -m pytest -q
python -m pytest -q -m "integration and not cuda"
python -m pytest -q -rs -m cuda
```

The last command includes a tiny CUDA comparison and an optional local GPT-2
comparison. Skips do not establish hardware compatibility. The manual
[CPU workflow](https://github.com/Mohitmhatre32/InferGrain/blob/main/.github/workflows/cpu-compatibility.yml) targets Windows and
Ubuntu with Python 3.12. It installs dependencies and runs offline tests.

## Phase 4 CPU profile
Run the local [INT4 reconstruction comparison](https://github.com/Mohitmhatre32/InferGrain/blob/main/benchmarks/README.md) with
the Phase 1B checkpoint. This diagnostic leaves production inference unchanged.

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.cache\phase1\Scripts\python.exe -m benchmarks.profile_cpu
```

## Phase 3B experimental packed INT4
The default remains FP32. Convert a private model copy with 32 weights per scale.

```python
from infergrain import InferenceEngine
from infergrain.quantization.int4 import quantize_model

engine = InferenceEngine.from_pretrained("openai-community/gpt2", device="cpu", use_kv_cache=True)
engine.model = quantize_model(engine.model, group_size=32)
print(engine.generate("The library closes at", max_new_tokens=8).text)
```

Run the matched three-mode comparison from the project root.

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.cache\phase1\Scripts\python.exe -m benchmarks.phase3a --int4
```

The shared Phase 3 runner writes fresh JSON, CSV and two local snapshots
under `benchmarks/results/`. Allow about 455 MB per comparison. The INT4
snapshot ends in `.int4.safetensors`. Keep both snapshots local.

## Phase 3A weight-only INT8
The default engine remains FP32. To convert the 48 attention and MLP projections
on a private copy and use cached generation, run the following from the project root.

```python
from infergrain import InferenceEngine
from infergrain.quantization.int8 import quantize_model

engine = InferenceEngine.from_pretrained("openai-community/gpt2", device="cpu", use_kv_cache=True)
engine.model = quantize_model(engine.model)
print(engine.generate("The library closes at", max_new_tokens=8).text)
```

Run the local comparison with the existing project environment.

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.cache\phase1\Scripts\python.exe -m benchmarks.phase3a
```

Each run writes JSON, CSV and a local INT8 safetensors snapshot under
`benchmarks/results/`. Allow about 244 MB per run. Keep snapshots local.
See [measurement details](https://github.com/Mohitmhatre32/InferGrain/blob/main/benchmarks/README.md) and [results](https://github.com/Mohitmhatre32/InferGrain/blob/main/PROGRESS.md).

## Phase 2B benchmarks
Run the [CPU benchmark suite](https://github.com/Mohitmhatre32/InferGrain/blob/main/benchmarks/README.md) from the project root
using the existing local checkpoint. The full command compares InferGrain
and Hugging Face with matching cache settings and writes raw JSON and CSV
under `benchmarks/results/`. Use the smaller command for a quick check.

```powershell
$python = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $python -m benchmarks.run --prompts 16 --outputs 16
& $python -m benchmarks.run
```

## Run Phase 2A from the project root
The approved checkpoint is in the ignored `weights/gpt2` folder on this workspace.
Setup for a fresh checkout is in PROGRESS.md. The engine never downloads files.

```powershell
$python = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $python -c "from infergrain import InferenceEngine; engine = InferenceEngine.from_pretrained('openai-community/gpt2', use_kv_cache=True); result = engine.generate('Artificial intelligence is', max_new_tokens=16); print(repr(result.text)); print(result.token_ids)"
& $python -m pytest -q tests/test_cache.py
& $python -m pytest -q -s -m integration
& $python benchmarks/phase2a.py
```

The default test command below excludes pretrained tests.

## Run Phase 1A on this workspace
The local environment reuses the installed CPU PyTorch. See PROGRESS.md for setup.
For a fresh environment use the instructions below and substitute its Python path.

```powershell
$python = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $python -m pytest -q -s
& $python -m ruff check .
& $python -c "import torch; from infergrain.config import GPT2Config; from infergrain.models.gpt2 import GPT2; torch.manual_seed(42); print(GPT2(GPT2Config())(torch.tensor([[1,2,3,4]])).shape)"
```

Expected shape is `[1, 4, 64]`. See [the shape walkthrough](https://github.com/Mohitmhatre32/InferGrain/blob/main/docs/LEARNING.md#phase-1a-walkthrough).

## Development

For your first change, follow the [step-by-step contribution guide](https://github.com/Mohitmhatre32/InferGrain/blob/main/CONTRIBUTING.md).

Install from the project root with `python -m pip install -e ".[dev]"`.
The workspace-specific commands above use an existing development interpreter.
Substitute your environment's Python path on a new machine. The default
pytest suite is offline. See [the specification](https://github.com/Mohitmhatre32/InferGrain/blob/main/docs/SPEC.md) and
[benchmark methodology](https://github.com/Mohitmhatre32/InferGrain/blob/main/docs/BENCHMARKS.md) for implementation details.

## Python API
```python
from infergrain import InferenceEngine
engine = InferenceEngine.from_pretrained("openai-community/gpt2", device="cpu", use_kv_cache=True)
result = engine.generate("Artificial intelligence is", max_new_tokens=16)
print(result.text)
print(result.token_ids, result.stats)
```
The model ID resolves to `weights/gpt2` relative to the working directory.
You can also pass a trusted local folder with config, tokenizer and model.safetensors.
Only local FP32 inference is supported. The default `use_kv_cache=False` recomputes
the whole prefix. With caching enabled, each generation starts fresh and passes
only the last predicted ID after the prompt. Separate calls never share history.
Use `engine.generate_ids([15496], 8)` for a flat list of integer input IDs.
Both methods return only new tokens. Emitted EOS is included in IDs and omitted
from decoded text. Pass `stop_on_eos=False` for a fixed count. Empty prompts,
negative counts and requests exceeding 1024 total positions are rejected.
Zero new tokens returns empty output. Timing excludes tokenization and text decoding.
