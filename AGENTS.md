# InferGrain — repository instructions for Codex

## Mission
Build an educational, independently implemented inference engine for GPT-2 Small (124M), then optimize it using measured results. Prioritize understanding, numerical correctness and reproducibility over feature count and headline speed. This is not an LLM training project and is not a clone of the LFM3 engine.

## Read before editing
- README.md: setup and current state
- docs/SPEC.md: requirements, interfaces, scope and tensor shapes
- docs/ROADMAP.md: ordered implementation gates
- docs/BENCHMARKS.md: measurement and testing rules
- docs/LEARNING.md: learner checkpoints
- docs/REFERENCES.md: official technical references
- PROGRESS.md: current status; update only with evidence
- PROMPTS.md: human-facing phase prompts

## Working agreement
1. Inspect existing files, git status, Python, installed dependencies, available RAM/disk and GPU before work; run scripts/preflight.py. Do not assume NVIDIA/CUDA or Linux. CPU/FP32 is the required first target. Windows is supported for the CPU baseline. Use official PyTorch installation guidance for GPU. Do not install WSL, drivers, system CUDA, or large downloads without approval. Never delete user data.
2. Implement only the phase explicitly requested. If unspecified, implement Phase 1A only. At each phase end, stop, describe changes and test evidence, teach the relevant concept and suggest the next phase. Do not jump ahead even when earlier phases look easy.
3. Before coding, explain intended design and tensor shapes. Prefer small functions with descriptive names and docstrings, simple typed public APIs, and comments that clarify non-obvious math. Do not hide the math behind a library wrapper.
4. Production inference path must be our own forward pass and generation loop. PyTorch tensor primitives and nn.Module components are fine. Hugging Face can provide tokenizer, config, local checkpoint conversion/loading and reference-only test/benchmark models; do not call its model forward or generate as the engine implementation.
5. Start with FP32/eval/inference_mode, one sequence, no padding, deterministic greedy generation. Implement exactly the architecture defined in SPEC.md, not a generic transformer or LLaMA. No speculative decoding, custom CUDA, web UI, FastAPI or additional architecture until phase gates pass.
6. Tests before optimization. Make tests deterministic; no network-dependent tests in default pytest. Make failures actionable. Use tiny synthetic checkpoints for unit tests and opt-in real-model integration tests. Do not lower tolerances to conceal mismatches or fabricate results.
7. Keep downloads out of git; no credentials, raw checkpoints, virtualenvs or massive benchmark artifacts. No unreviewed dependency or license changes. Verify official model/dependency licenses before distributing. Avoid remote executable model code; prefer explicit safetensors and local trusted files.
8. Preserve user changes and stable API contracts. No broad rewrites. Do not commit or push unless asked. Update README on changed commands, PROGRESS.md with actual commands/results and docs/LEARNING.md with findings if useful.
9. Performance claims must name hardware, versions, dtype, sequence length, cache mode and baseline. Compare equivalent workloads. CUDA synchronization is mandatory for timing. Separate load/JIT/warm-up from steady-state inference. Quantized storage alone is not proof of faster compute. Report losses and negative results.
10. Every phase ends with a runnable command, test results (or explicit unmet blockers), a brief educational explanation and a checklist of acceptance criteria. Never report unrun tests as passed.

## Code conventions
- Python 3.11+; package in src/infergrain. Prefer pathlib and dataclasses.
- Explicit device/dtype movement; no implicit GPU use. Validate tokens, shape, max positions and supported dtype before compute.
- CPU tests by default; CUDA and pretrained-model tests explicitly marked and skipped with reasons if prerequisites missing.
- Use pytest, ruff, standard logging and type hints. Avoid expensive import-time actions, global state and silent exception swallowing.
- Run relevant unit tests, lint and phase-specific reference checks. Default tests must not download anything.
- Keep Phase 1 source readable; performance-specific code isolated in later modules.

## Definition of done
A phase is complete only when its gate in ROADMAP.md is satisfied, reproducible artifacts exist, documentation matches actual behavior and the learner can explain the new concept. If hardware or access blocks a gate, mark it BLOCKED rather than inventing success.
