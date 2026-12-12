# Contributing to LIBKT

Use Python 3.11 or newer and work in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip install --group lint
python -m ruff check src
python -m pytest
```

On Windows, activate with `.venv\Scripts\activate` instead. Dependencies and
extras are declared in `pyproject.toml`. The package version is defined in
`src/libkt/__init__.py`.

## Making changes

Keep package code in `src/libkt/` and tests in `tests/`. Add tests for changes
to model behavior, dataset handling, and configuration compatibility. Use
small synthetic inputs so the default suite runs on CPU without datasets,
model downloads, API credentials, or an LLM server. Keep optional backend
imports lazy. Update the README when user-facing behavior changes.

The regression tests in `tests/` were ported from the original LIBKT suite
and adapted to this package's APIs and result formats. See the
[test guide](tests/README.md) for coverage, focused runs, and optional backend
checks. Keep the suite independent of the original checkout and private data.

Do not commit API keys, virtual environments, dataset files, checkpoints, or
generated results. Describe the problem, the resulting behavior, and the
validation performed in a pull request.

## Checking distributions

Start with an empty `dist/` directory so checks only examine the current build:

```bash
python -m build
python -m twine check --strict dist/*
```

The default build creates a source archive and then builds a wheel from that
archive. Before releasing, install the wheel in a fresh environment and run
the tests against that installation:

```bash
python -m venv /tmp/libkt-wheel-check
/tmp/libkt-wheel-check/bin/python -m pip install dist/*.whl pytest
/tmp/libkt-wheel-check/bin/python -m pytest
/tmp/libkt-wheel-check/bin/libkt --help
/tmp/libkt-wheel-check/bin/python -m libkt --version
/tmp/libkt-wheel-check/bin/python -m pip check
```

CI performs build, metadata, installation, and test checks on Python 3.11,
3.12, and 3.13. GPU inference, fine-tuning, and external grading services need
separate integration checks on the appropriate hardware.

## Documentation

Docs use Sphinx, MyST Markdown, and the PyData theme. Install the `docs`
dependency group in a separate environment to build without the ML stack:

```bash
python -m venv .venv-docs
source .venv-docs/bin/activate
python -m pip install --upgrade pip
python -m pip install --group docs
python -m sphinx -W --keep-going -b html docs docs/_build/html
python -m http.server 8000 --directory docs/_build/html
```

Register new pages in a Sphinx `toctree` and fix build warnings before
submitting changes. The documentation workflow checks pull requests and
publishes successful builds from `main`. See the
[documentation guide](docs/development/documentation.md) for the site structure
and one-time GitHub Pages setup.
