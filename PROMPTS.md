# Paste one prompt into Codex at a time
Keep the project folder open in Codex. Read its explanations and run tests yourself before starting the next phase.

## First prompt — start small
Read AGENTS.md, README.md, PROGRESS.md and all docs. Inspect the project and run scripts/preflight.py. Explain the design of GPT-2 in simple words, showing tensor shapes and the first test you intend to write. Check dependencies and use the CPU FP32 path. Do not download any model weights or install system software without my permission. Complete Phase 0 where feasible, then implement Phase 1A only using a tiny locally initialized GPT-2 and our own PyTorch forward pass. Write tests before claiming success, run them, update PROGRESS.md, explain the implementation and stop. Do not move to Phase 1B.

## Phase 1B
Read current PROGRESS.md; verify Phase 1A gate first. Explain how pretrained weight mapping works, including GPT-2 Conv1D transpose, and tell me the expected download before downloading. Once authorized, implement Phase 1B per roadmap, including greedy decoding and explicit real-model reference checks. Give me a runnable example and actual test results. Stop after Phase 1B.

## Phase 2A
Verify Phase 1B passed. Explain KV caching with a numerical tensor-shape example. Implement cache-enabled prefill/decode and compare cached versus uncached output on identical IDs. Add reset, mask-offset, overflow and request-isolation tests. Measure a small matched CPU workload. Report errors and results and stop.

## Phase 2B
Follow docs/BENCHMARKS.md exactly. Build benchmark runner, collect raw measurements on this machine and compare with equivalent HF greedy loops. Explain timing semantics and save JSON/CSV results. Consider preallocation only if measured bottleneck warrants it. Stop with an honest report.

## Phase 3A / 3B (separate requests)
Implement only the named phase following SPEC.md and ROADMAP.md. Explain quantization formulas, show one hand-worked example, add tests, compare quality/storage/memory/latency. Do not claim speedups without measurements or publish weights.

## Phase 4
Check my actual GPU, OS, installed software and supported runtime before recommending GPU setup. Do not install system components or WSL without permission. Profile existing implementation, identify one bottleneck, propose one kernel and implement it if feasible. Compare correctness and timings, add fallback. Stop and report.

## Phase 5
Prepare local CLI, documentation and packaging. Run clean-install smoke tests; review naming and license implications. Do not upload to PyPI, Hugging Face or GitHub without explicit approval.

## When debugging
Read the failing test and relevant implementation. Explain the root cause, reproduce with smallest input, propose a minimal fix, run the targeted test and then broader regression tests. Never remove assertions to hide failure.

## When learning
Explain the selected function line by line, trace tensor shapes and show a small hand-calculated example. Ask me one conceptual question at the end. Do not modify files for explanation-only requests.
