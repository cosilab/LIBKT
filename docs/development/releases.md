# Preparing a release

The package version is defined in `src/libkt/__init__.py`. Set the release
version there before building; wheel metadata and the documentation read the
same value.

## Validate a checkout

From an environment with the development dependencies installed:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip install --group lint --group docs
python -m ruff check src
python -m pytest -q -rs
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

The suite uses local synthetic data and mocked services. Optional CUDA and
pyKT extension tests report skips when their backend is unavailable. Test
GPU inference and external LLM services in their intended environment before
releasing changes to those integrations.

## Build and inspect distributions

Use an empty `dist/` directory for each release:

```bash
python -m build
python -m twine check --strict dist/*
```

Install the wheel in a fresh environment, check dependencies with
`python -m pip check`, and run the tests from the source archive against that
installation. The wheel contains importable package modules; the source
archive also includes examples, tests, documentation, and the license.
Generated data, caches, build output, and documentation HTML stay outside
the source archive.

## Publish the repository and site

Create the GitHub repository, configure its remote, and push the source on
`main`. The package and documentation workflows then run on GitHub. Choose
**Settings → Pages → Source: GitHub Actions** once to enable the documentation
deployment described in the [publishing guide](documentation.md).

When the public repository and documentation URLs are known, add them to
the `[project.urls]` table in `pyproject.toml` so package-index users can
find the source, issue tracker, and site.

## Publish a Python distribution

Configure the intended package-index project and publisher account. Upload
only the validated artifacts for the chosen version. The
[Python Packaging User Guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/)
describes TestPyPI and PyPI publication. Repository pushes and documentation
deployments do not upload Python distributions.
