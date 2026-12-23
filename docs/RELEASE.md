# Local release checklist

## Install and verify

Use a new Python 3.11+ virtual environment. Install the desired PyTorch build
using the [official selector](https://pytorch.org/get-started/locally/) first.
From the checkout, build with a recent setuptools backend and the standard
Python build frontend in your development environment.

```sh
python -m pip install build
python -m build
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

## Naming and distribution

The distribution, Python module and console command all use `infergrain`
at version 0.0.1. The [PyPI project lookup](https://pypi.org/pypi/infergrain/json)
returned HTTP 404 on 2026-12-23. This does not reserve the name or establish
trademark clearance. Recheck before publishing.

Earlier local builds used `nanoinfer-educational` and imported `nanoinfer`.
Use a fresh environment and update scripts to import `infergrain`.
The INT4 loader accepts the original snapshot metadata key, and the CPU
report combiner recognizes earlier NanoInfer benchmark labels.

**No project license has been selected.** Only the owner can choose one.
Keep the artifacts local pending a code and attribution review. Do not
publish or upload to a package registry without separate authorization.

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
