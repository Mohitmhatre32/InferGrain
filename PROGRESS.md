# Project progress
State — GPT-2 Small CPU FP32 uncached generation verified. Stopped before Phase 2A.
- [x] Phase 0 — user environment preflight
- [x] Phase 1A — tiny independent model and reference parity
- [x] Phase 1B — pretrained loading and generation
- [ ] Phase 2A — KV cache
- [ ] Phase 2B — reproducible benchmark suite
- [ ] Phase 3A — INT8
- [ ] Phase 3B — INT4 (experimental)
- [ ] Phase 4 — optional GPU profiling and kernel
- [ ] Phase 5 — packaging

## Recorded evidence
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
