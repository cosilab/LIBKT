# Development

## Set up a checkout

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip install --group lint
python -m ruff check src
python -m pytest
```

Package code lives in `src/libkt/`, example configurations in `configs/`,
and tests in `tests/`. Dependency declarations and package settings are in
`pyproject.toml`. The version is defined in `src/libkt/__init__.py`.

## Make and validate changes

Use small synthetic inputs for tests of model, data, and configuration
behavior. The default suite runs on CPU without downloading pretrained
models or contacting LLM services. Keep optional backend imports lazy and
update the guides for user-facing changes.

The regression suite was ported from the original LIBKT tests and adapted
to this package's APIs, configuration layout, and saved artifact formats.
It covers models, priors, inference, data loading, incremental rubrics,
evaluation, LLM clients, caching, and usage accounting. Dataset fixtures are
created in temporary directories. CUDA and optional pyKT extension checks
skip when their backend is unavailable.

For a focused run:

```bash
python -m pytest tests/test_model.py tests/test_noisy_observation.py
python -m pytest -q -rs
```

The Python package workflow builds the source archive and wheel, validates
metadata, installs the wheel, and runs the tests on Python 3.11, 3.12, and
3.13. GPU inference, fine-tuning, and external grading need integration
checks on the appropriate hardware.

## Build distributions

With an empty `dist/` directory:

```bash
python -m build
python -m twine check --strict dist/*
```

The default build creates a source archive and builds the wheel from that
archive. Before a release, install the wheel in a fresh environment, run
`python -m pip check`, and run the test suite against that installation.

## Documentation

The documentation has its own dependency group and CI workflow. It can
be built without installing PyTorch, vLLM, or the rest of the model stack.

```{toctree}
:maxdepth: 2

documentation
releases
```
