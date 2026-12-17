# LIBKT: Language-Informed Bayesian Knowledge Tracing

LIBKT models student skill mastery from open-ended responses using a dynamic
Bayesian knowledge tracing pipeline with rubric-level observations. It includes
EM and MLE training, knowledge-tracing baselines, LLM integrations, and evaluation.

## Installation

Use **Python 3.11 or newer** in a virtual environment. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

On Windows, activate with `.venv\Scripts\activate`. For development, install
with `python -m pip install -e ".[dev]"`. Dependency versions are maintained
in `pyproject.toml`.

Optional extras:

| Extra | Install command | Purpose |
| --- | --- | --- |
| `dev` | `python -m pip install -e ".[dev]"` | Tests, distribution builds, and metadata checks |
| `llm` | `python -m pip install ".[llm]"` | Local vLLM inference and LoRA fine-tuning |
| `graphics` | `python -m pip install ".[graphics]"` | Pygame support for the bundled pythonGraph helper |

Local vLLM inference requires a supported accelerator and operating system;
use a compatible Linux environment for the `llm` extra. The default install
includes HTTP LLM clients and tokenization support without installing vLLM.
Remote model services need their own endpoint and credentials; the API-key
environment variable is selected in the experiment config. Java grading needs
an installed JDK, and JPlag evaluation needs a CLI JAR configured via `JPLAG_JAR`.

## Quick start

Check the installed entry points:

```bash
libkt --help
python -m libkt --version
```

For a complete example using generated data and the local BKT model:

```bash
libkt --config configs/synthesis.json --seed 42
```

This runs one training epoch without an LLM service or external dataset and
writes generated data under `data/synthesis/` and outputs under `results/`.

Use the Python API to create or inspect experiment settings:

```python
from libkt.config import ExperimentConfig

config = ExperimentConfig(exp_name="example")
config.to_json("experiment.json")
```

The pipeline loads data, constructs a Q-matrix and skill graph, builds priors,
trains a model, and evaluates held-out students. After providing the dataset
and model services required by a config, run it from the repository root:

```bash
libkt --config configs/codeworkouts19/libkt/static/em-approx_gemma4-31b.json --seed 123
```

Run `libkt --help` for checkpoint, offline-cache, and evaluation options.
`--offline` uses existing likelihood caches; those caches must already exist.

For CodeWorkoutS19 and FalconCode62, the run saves code-generation inputs.
Generate and evaluate submissions with the same config and seed:

```bash
python -m libkt.main_eval --config configs/codeworkouts19/libkt/static/em-approx_gemma4-31b.json --seed 123
```

Add `--generate-only` to save code for later evaluation. See
[generated-code evaluation](docs/experiments.md#generated-code-evaluation)
for ground-truth conditioning, reusing saved code, and selective reevaluation.

The experiment configs in `configs/` are included in the source archive.
They are repository examples, not installed package resources. When using a
wheel elsewhere, supply your own JSON config and explicit dataset paths.
Dataset files, model weights, caches, and saved results are external inputs
and are not bundled.

## Repository layout

```text
LIBKT/
├── pyproject.toml          # Build metadata, dependencies, extras, and test settings
├── LICENSE                # MIT license
├── CONTRIBUTING.md        # Development and distribution checks
├── docs/                  # Sphinx documentation site and user/API guides
├── configs/               # Experiment configuration examples
├── tests/                 # CLI, configuration, and CPU model tests
├── .github/workflows/     # Build, installation, and test CI
└── src/
    └── libkt/
        ├── cli.py         # Installed libkt command
        ├── config.py      # Experiment dataclasses and JSON serialization
        ├── analysis/      # Rubric prediction and skill correlation reports
        ├── data/          # Schemas, loading, and synthetic data
        ├── model/         # Bayesian models and baselines
        ├── inference/     # EM and MLE trainers
        ├── evaluation/    # Evaluators and metrics
        ├── llm/           # Model clients, scoring, and fine-tuning
        ├── prerequisites/ # Q-matrix and skill graph construction
        ├── prior/         # Model priors
        └── utils/         # Shared helpers and grading engines
```

## Documentation

The [documentation](docs/index.md) uses Sphinx and the PyData theme, with
installation instructions, user guides, searchable API references, and
light/dark modes. Build it locally without installing the model dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install --group docs
python -m sphinx -W --keep-going -b html docs docs/_build/html
python -m http.server 8000 --directory docs/_build/html
```

Open `http://localhost:8000` to preview the site. The
[Documentation workflow](.github/workflows/docs.yml) checks pull requests
and deploys successful pushes to `main` to GitHub Pages. Enable **Settings →
Pages → Source: GitHub Actions** once in the GitHub repository. See the
[publishing guide](docs/development/documentation.md) for details.

## Development and validation

```bash
python -m pip install -e ".[dev]"
python -m pip install --group lint
python -m ruff check src
python -m pytest
python -m build
python -m twine check --strict dist/*
python -m pip check
```

Tests use synthetic inputs and run on CPU without downloading model weights
or contacting an LLM. CI builds the source archive and wheel and tests the
installed wheel on Python 3.11, 3.12, and 3.13. See
[CONTRIBUTING.md](CONTRIBUTING.md) for checking a wheel in a fresh environment.
The version is defined once in `src/libkt/__init__.py`.

## Experiment notes

[Running experiments](docs/experiments.md) covers training, checkpoints,
generated-code evaluation, and incremental rubrics. Analyze saved predictions
with the bundled tools:

```bash
python -m libkt.analysis.find_wrong_rubric_prediction --help
python -m libkt.analysis.compute_skill_rubric_correlation --help
```

## License

Released under the [MIT license](LICENSE).
