# Local release checklist

## Install and verify

Use a new Python 3.11+ virtual environment. Install the desired PyTorch build
using the [official selector](https://pytorch.org/get-started/locally/) first.
From the checkout, build with a recent setuptools backend and the standard
Python build frontend in your development environment.

```sh
python -m pip install build
python -m build --outdir dist/infergrain-0.0.1
```

In a separate empty virtual environment, install the resulting wheel with
`python -m pip install /path/to/infergrain-0.0.1-py3-none-any.whl`.
The source archive can also be installed directly with pip. Change to an
unrelated directory, then run the following with an absolute checkpoint path.

```sh
python -m pip check
python -I -c "import infergrain; print(infergrain.__file__)"
infergrain --version
python -m infergrain generate --model /path/to/gpt2 --device cpu --prompt "Artificial intelligence is" --json
infergrain bench --model /path/to/gpt2 --device cpu --cache
```

The import should resolve inside the environment. Verify the package version,
token count, JSON samples and CSV summary. The source archive includes the
repository tests, benchmarks, examples and documentation. The wheel contains
only the runtime package and distribution metadata. Inspect both archives
before any external release. Use the dev extra to run tests from source.

## Verify the wheel on a hosted Linux GPU

From the Git checkout with development dependencies installed, run

```sh
python scripts/build_colab.py --wheel dist/infergrain-0.0.1/infergrain-0.0.1-py3-none-any.whl
```

Upload `notebooks/InferGrain_Wheel.ipynb` to a fresh Colab GPU runtime.
Keep the notebook private because it embeds the wheel. Run the six cells
in order. Cell 2 installs the wheel and checks its SHA-256 against pip's
installation record. Cell 3 downloads about 551 MB of GPT-2 files and
checks automatic CUDA selection with the installed CLI. Cells 4 and 5
exercise the installed Python API. Expect 12 passing parity checks, four
benchmark rows and `PASS Linux + CUDA`. Cell 6 downloads
`InferGrain-Wheel-results.zip`. If a check fails, stop and run cell 6
for available diagnostics. Regenerate after rebuilding the wheel.

## Naming and distribution

The distribution, Python module and console command all use `infergrain`
at version 0.0.1. The [PyPI](https://pypi.org/pypi/infergrain/json) and
[TestPyPI](https://test.pypi.org/pypi/infergrain/json) project lookups
returned HTTP 404 on 2026-12-23. This does not reserve the name or establish
trademark clearance. Recheck before publishing.

Earlier local builds used `nanoinfer-educational` and imported `nanoinfer`.
Use a fresh environment and update scripts to import `infergrain`.
The INT4 loader accepts the original snapshot metadata key, and the CPU
report combiner recognizes earlier NanoInfer benchmark labels.

The owner selected [MIT](../LICENSE) for InferGrain. Check that both
archives contain the license and that their metadata lists MIT. The
[Colab run](../PROGRESS.md) verified the wheel below. Preserve the tested
files and finish the attribution review before uploading.
For local artifact checks use only the two reviewed files under
`dist/infergrain-0.0.1/`. Older builds in `dist/` may share the same version. Publication to either
TestPyPI or PyPI requires separate approval.

| Local candidate | SHA-256 |
|---|---|
| `infergrain-0.0.1-py3-none-any.whl` | `c4cbba51b7505762ad00c801345bc478df0e64d8f89f5a3b293cd9b579ac7645` |
| `infergrain-0.0.1.tar.gz` | `7ed47f02d8c742ea98f4ce0b7773e8de6fcf1b5d7a5e039bdbe3ba88676400ea` |

## TestPyPI rehearsal

Create the GitHub environment `testpypi` in the repository settings and
restrict its deployment branches to `main`. On the [TestPyPI pending publisher
form](https://test.pypi.org/manage/account/publishing/), select GitHub and
enter project `infergrain`, owner `Mohitmhatre32`, repository `InferGrain`,
workflow filename `publish-testpypi.yml` and environment `testpypi`.

Once the workflow is on the default branch, run **Verify and publish to
TestPyPI** on `main` with the upload box unchecked. Review the build log
and the `infergrain-distributions` artifact. Every run builds fresh archives
from the selected commit. Their hashes can differ from the local Colab
candidate. A checked upload box authorizes that run to publish its own
tested build to TestPyPI. Production uses a separate workflow.

### TestPyPI 0.0.1 published files

The [TestPyPI release](https://test.pypi.org/project/infergrain/0.0.1/)
has its own [file digests](https://test.pypi.org/pypi/infergrain/0.0.1/json).
The wheel contains the same Python files as the local Colab candidate.
The build used setuptools 84.2.1 instead of 80.9.0. The wheel metadata
line endings, generator and RECORD differ.

| TestPyPI file | SHA-256 |
|---|---|
| `infergrain-0.0.1-py3-none-any.whl` | `d95e9bfe83406850d8c39d73cac50acca05ec67b5c91a18ab71249b4da1e39b8` |
| `infergrain-0.0.1.tar.gz` | `79ecb94dbac963515182cb0c8d3c5123d9b65f1c29818d0cad5a1f42217f8e3e` |

For a smoke test in a fresh environment with the runtime dependencies
already installed from trusted sources, run outside the checkout

```sh
python -m pip install --index-url https://test.pypi.org/simple/ --only-binary=:all: --no-deps infergrain==0.0.1
python -m pip check
infergrain --version
```

## Production PyPI

Match the pending GitHub publisher on [PyPI](https://pypi.org/manage/account/publishing/)
to project `infergrain`, owner `Mohitmhatre32`, repository `InferGrain`,
filename `publish-pypi.yml` and environment `pypi`. Create that environment
in GitHub repository settings and limit deployments to the `main` branch.

After pushing the workflow, manually run **Verify and publish to PyPI**
on `main` with the checkbox clear. Check that `verify` succeeds with the
two TestPyPI digests above and `publish` is skipped. This dry run does
not test the private publisher configuration. The workflow downloads
the reviewed 0.0.1 files unchanged. A different version needs its own
validation and updated version and digest references.

Only after release approval, start a new run with the production checkbox
selected. Verify the resulting PyPI file digests against the TestPyPI
table and test installation in a fresh environment.

## Dependency and model review

Runtime libraries are installed separately. Review the exact releases,
transitive dependencies and bundled notices again before redistribution.

| Item | Upstream reference and observed terms |
|---|---|
| PyTorch | [Upstream license](https://github.com/pytorch/pytorch/blob/main/LICENSE), BSD-style terms plus additional notices in binary distributions |
| Transformers | [Apache-2.0](https://github.com/huggingface/transformers/blob/main/LICENSE) |
| Safetensors | [Apache-2.0](https://github.com/safetensors/safetensors/blob/main/LICENSE) |
| NumPy | [BSD-style terms and additional bundled licenses](https://numpy.org/doc/stable/license.html) |
| GPT-2 Small | [Model card](https://huggingface.co/openai-community/gpt2) lists MIT. Model, tokenizer and converted snapshots stay separate from the package. |

Development-only pytest and Ruff report MIT, psutil reports BSD-3-Clause.
Preserve applicable notices if redistributing components. No pretrained or
derived model files, environments, notebooks or raw result archives belong
in the release artifacts. This checklist is a preliminary review.
