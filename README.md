# NanoInfer
An educational, small-model inference runtime. Build your own GPT-2 forward pass, generation loop, KV cache, and progressively measured optimizations.

**Current state** — Local FP32 inference defaults to CUDA when available and falls back
to CPU. Windows CPU is tested. Linux and actual CUDA execution remain unverified.
Phase 3B supports optional INT8 and packed INT4 weight storage for GPT-2 Small on CPU with
one unpadded prompt, greedy decoding and optional per-request KV caching.
Hugging Face supplies configuration and tokenization. NanoInfer performs every
forward pass and selects each new token.

## Device selection on Windows and Linux

```python
from nanoinfer import InferenceEngine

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
[CPU workflow](.github/workflows/cpu-compatibility.yml) targets Windows and
Ubuntu with Python 3.12. It installs dependencies and runs offline tests.

## Phase 4 CPU profile
Run the local [INT4 reconstruction comparison](benchmarks/README.md) with
the Phase 1B checkpoint. This diagnostic leaves production inference unchanged.

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.cache\phase1\Scripts\python.exe -m benchmarks.profile_cpu
```

## Phase 3B experimental packed INT4
The default remains FP32. Convert a private model copy with 32 weights per scale.

```python
from nanoinfer import InferenceEngine
from nanoinfer.quantization.int4 import quantize_model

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
from nanoinfer import InferenceEngine
from nanoinfer.quantization.int8 import quantize_model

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
See [measurement details](benchmarks/README.md) and [results](PROGRESS.md).

## Phase 2B benchmarks
Run the [CPU benchmark suite](benchmarks/README.md) from the project root
using the existing local checkpoint. The full command compares NanoInfer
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
& $python -c "from nanoinfer import InferenceEngine; engine = InferenceEngine.from_pretrained('openai-community/gpt2', use_kv_cache=True); result = engine.generate('Artificial intelligence is', max_new_tokens=16); print(repr(result.text)); print(result.token_ids)"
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
& $python -c "import torch; from nanoinfer.config import GPT2Config; from nanoinfer.models.gpt2 import GPT2; torch.manual_seed(42); print(GPT2(GPT2Config())(torch.tensor([[1,2,3,4]])).shape)"
```

Expected shape is `[1, 4, 64]`. See [the shape walkthrough](docs/LEARNING.md#phase-1a-walkthrough).

## Start here (Windows PowerShell)
1. Extract this folder and open it as a project in Codex.
2. Open a terminal in the folder, then:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe scripts/preflight.py
   ```
   If Python 3.11 is not installed, use an available supported 3.11+ interpreter. Do not change the OS just for this project.
3. Ask Codex to inspect preflight output and select a supported PyTorch installation using the official selector. Then install the project in your environment:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   .\.venv\Scripts\python.exe -m pytest
   ```
   Check dependency resolution and pin the actual working versions in a requirements lock/snapshot before reference benchmarking. GPU wheel installation should precede the editable install. No model download is needed for scaffold tests.
4. Run the offline checks above. The integration checks require local model files.

Linux/macOS: use `python3 -m venv .venv`, then `.venv/bin/python` instead of the Windows interpreter path. CPU first; optional GPU work depends on hardware and supported runtime. A GPU is not required for the first three phases.

## What's included
- AGENTS.md — persistent Codex instructions
- PROMPTS.md — copy/paste phase requests
- docs/SPEC.md — architecture, contracts and implementation details
- docs/ROADMAP.md — phase gates and deliverables
- docs/BENCHMARKS.md — fairness, correctness and evaluation
- docs/LEARNING.md — concepts and hands-on exercises
- docs/REFERENCES.md — official resources
- PROGRESS.md — evidence-based tracking
- pyproject.toml, src/, tests/, scripts/preflight.py — package, tiny model, checks and environment probe

## Python API
```python
from nanoinfer import InferenceEngine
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
