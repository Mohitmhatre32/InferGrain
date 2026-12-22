# NanoInfer
An educational, small-model inference runtime. Build your own GPT-2 forward pass, generation loop, KV cache, and progressively measured optimizations.

**Current state** — Phase 1B runs GPT-2 Small locally on CPU in FP32 with
one unpadded prompt, greedy decoding and full-prefix recomputation.
Hugging Face supplies configuration and tokenization. NanoInfer performs every
forward pass and selects each new token.

## Run Phase 1B from the project root
The approved checkpoint is in the ignored `weights/gpt2` folder on this workspace.
Setup for a fresh checkout is in PROGRESS.md. The engine never downloads files.

```powershell
$python = ".\.cache\phase1\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $python -c "from nanoinfer import InferenceEngine; engine = InferenceEngine.from_pretrained('openai-community/gpt2'); result = engine.generate('Artificial intelligence is', max_new_tokens=16); print(repr(result.text)); print(result.token_ids)"
& $python -m pytest -q -s -m integration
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
engine = InferenceEngine.from_pretrained("openai-community/gpt2", device="cpu")
result = engine.generate("Artificial intelligence is", max_new_tokens=16)
print(result.text)
print(result.token_ids, result.stats)
```
The model ID resolves to `weights/gpt2` relative to the working directory.
You can also pass a trusted local folder with config, tokenizer and model.safetensors.
Only `local_files_only=True`, CPU float32 and `use_kv_cache=False` are supported.
Use `engine.generate_ids([15496], 8)` for a flat list of integer input IDs.
Both methods return only new tokens. Emitted EOS is included in IDs and omitted
from decoded text. Pass `stop_on_eos=False` for a fixed count. Empty prompts,
negative counts and requests exceeding 1024 total positions are rejected.
Zero new tokens returns empty output. Timing excludes tokenization and text decoding.
