# Contributing to InferGrain

Thank you for helping people learn how GPT-2 inference works. A confusing
example, a reproducible bug or a benchmark that behaves differently on your
machine is worth sharing. You can contribute without writing code.

## Report a problem or suggest a change

1. [Search open and closed issues](https://github.com/Mohitmhatre32/InferGrain/issues?q=is%3Aissue).
   If someone has reported the same problem, add new evidence to that thread.
2. Choose [bug report](https://github.com/Mohitmhatre32/InferGrain/issues/new?template=bug_report.yml),
   [feature request](https://github.com/Mohitmhatre32/InferGrain/issues/new?template=feature_request.yml)
   or [usage question](https://github.com/Mohitmhatre32/InferGrain/issues/new?template=question.yml).
   For a documentation fix, link to the section and suggest clearer wording.
3. For a bug, include a minimal command or Python snippet, expected and actual
   results, and a short, redacted traceback if available. Include the device
   and cache setting. A useful example title is “Cached CPU generation returns
   different token IDs on the second call”.

For a larger change, describe the use case in an issue before investing in
implementation. Small fixes can go straight to a pull request.

Public reports should use synthetic prompts. Remove tokens, private paths,
personal information and sensitive logs. For a suspected vulnerability,
use **Security → Report a vulnerability** if available. Otherwise ask the
maintainer for a private contact channel without posting technical details.

## Make your first pull request

### 1. Fork and create a branch

[Fork InferGrain](https://github.com/Mohitmhatre32/InferGrain/fork). Replace
`YOUR_USERNAME` with your GitHub username and choose a descriptive branch name.

```sh
git clone https://github.com/YOUR_USERNAME/InferGrain.git
cd InferGrain
git switch -c docs/clarify-cache-example
```

### 2. Set up Python

For a documentation-only change, you can skip installation and use the
Markdown preview to check formatting and links. For code, use Python 3.11
or newer. The Windows and Linux CPU workflow uses Python 3.12.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
```

From the repository root, install CPU PyTorch with the first command below.
For CUDA, replace that command with the one from the
[PyTorch installation selector](https://pytorch.org/get-started/locally/).
Then install the editable package and development tools.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python scripts/preflight.py
```

The editable install uses your local source changes immediately. Review
preflight output for personal paths before sharing excerpts.

### 3. Make and test one focused change

- For a bug, start with a small failing test. Use deterministic inputs and
  tiny synthetic models so the default suite stays offline.
- Keep the forward pass and decoding loop independent. Use Hugging Face
  models only for reference checks. Preserve API behavior and numerical
  tolerances. Explain any proposed dependency or API changes in the PR.
- For performance changes, check output correctness first. Compare identical
  workloads and include hardware, versions, dtype, token counts, cache mode,
  warmups, repeats and baseline. Follow the [benchmark guide](docs/BENCHMARKS.md)
  for synchronized CUDA timings and memory reporting.

Run the offline checks from the project root after installing dependencies.

```sh
python -m ruff check .
python -m pytest -q
```

For a focused example, run `python -m pytest -q tests/test_cache.py`.
The following checks are optional. The first uses a local checkpoint in
`weights/gpt2/`. The second needs compatible CUDA hardware and may skip
the pretrained check without a checkpoint.

```sh
python -m pytest -q -rs -m "integration and not cuda"
python -m pytest -q -rs -m cuda
```

### 4. Review and submit

Check the files you changed. Replace the example path, message and branch
below with your own. Keep weights, virtual environments, credentials,
generated notebooks and raw benchmark outputs out of Git.

```sh
git status --short
git add README.md
git diff --cached
git diff --cached --check
git commit -m "Clarify the cache example"
git push -u origin docs/clarify-cache-example
```

Open your fork on GitHub and select **Compare & pull request**. Set the
base to `Mohitmhatre32/InferGrain` on `main` and the head to your branch.
Explain the change, link any related issue, and list the checks you ran,
including skips and limitations. Push follow-up commits to the same branch
to update the pull request.

Keep feedback specific and respectful. When reporting a problem with
someone else's change, include an example they can try.
