# Getting started

## Installation

LIBKT requires Python 3.11 or newer. Open a terminal in your local checkout
and create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

On Windows, activate with `.venv\Scripts\activate`. To edit the code and run
tests, install with `python -m pip install -e ".[dev]"` instead.

| Install | Use |
| --- | --- |
| `python -m pip install .` | Models, HTTP LLM clients, and evaluation |
| `python -m pip install -e ".[dev]"` | Editable installation, tests, and build tools |
| `python -m pip install ".[llm]"` | Local vLLM inference and fine-tuning tools |
| `python -m pip install ".[graphics]"` | Pygame support for the pythonGraph helper |

Local vLLM inference needs compatible hardware and an operating system
supported by vLLM. Use a compatible Linux environment for that extra. A
remote model server can be used through the HTTP clients in the base install.

## Check the installation

```bash
libkt --help
python -m libkt --version
python -m pip check
```

Both `libkt` and `python -m libkt` invoke the same command-line interface.

## Run an offline example

The bundled synthetic example creates its own data, trains a local BKT model
for one epoch, and evaluates held-out students:

```bash
libkt --config configs/synthesis.json --seed 42
```

It runs on CPU without an LLM service or model download. The CLI uses CUDA
when it is available. Generated inputs go to `data/synthesis/`; metrics,
checkpoints, and predictions go under
`results/baselines/synthesis_bkt_s42/predefined/nonllm/`.

## Inspect an experiment configuration

The repository's `configs/` directory contains examples organized by
dataset, model family, and construction strategy. For example:

```python
from libkt.config import ExperimentConfig

config = ExperimentConfig.from_json(
    "configs/codeworkouts19/libkt/static/em-approx_gemma4-31b.json"
)
print(config.exp_name)
print(config.data.data_path)
print(config.training.method)
```

To save your own settings:

```python
config.training.num_epochs = 10
config.to_json("my_experiment.json")
```

## Run an experiment

Provide the dataset named by `data.data_path` and configure any model
services selected in the JSON file. Then run from the repository root:

```bash
libkt --config my_experiment.json --seed 123
```

The [data guide](user-guide/data.md) describes the input schema. The
[configuration guide](user-guide/configuration.md) explains the model and
backend choices. Datasets, pretrained weights, saved results, and caches are
external experiment inputs.

For a smaller debugging run, add `--mock-run`. For a resumed experiment, use
`--resume` or `--resume-from PATH`; see [running experiments](experiments.md).

```{note}
The supplied configs are examples for research experiments and may select
large models or remote grading services. Review the LLM settings before
running one. Config examples ship in the source archive; wheel users should
provide their own JSON configuration and dataset paths.
```
