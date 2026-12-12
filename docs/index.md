---
html_theme.sidebar_secondary.remove: true
---

# LIBKT

```{div} libkt-intro
Language-Informed Bayesian Knowledge Tracing estimates student skill mastery
from open-ended responses, combining Bayesian models with rubric-level
observations and language model signals.
```

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} Getting started
:link: getting-started
:link-type: doc

Install LIBKT, inspect a configuration, and run your first experiment.
:::

:::{grid-item-card} User guide
:link: user-guide/index
:link-type: doc

Prepare datasets, configure model backends, and analyze saved predictions.
:::

:::{grid-item-card} API reference
:link: reference/index
:link-type: doc

Look up configuration classes, data schemas, and command-line options.
:::

::::

## A configurable research pipeline

LIBKT follows a shared workflow: load a dataset, construct a Q-matrix and
skill graph, build priors, train a model, and evaluate held-out students.
Use the Bayesian model or compare it with local and pyKT baselines.
LLM services can provide rubric grading, structural information, answer
likelihoods, and generated-code evaluation.

The package includes EM and MLE trainers, checkpoint support, incremental
rubric evaluation, and tools for inspecting prediction errors and
skill-rubric correlations. Experiment settings are JSON files backed by
Python dataclasses.

```python
from libkt.config import ExperimentConfig

config = ExperimentConfig(exp_name="my_experiment")
config.training.seed = 123
config.to_json("experiment.json")
```

## Install from source

From a local checkout, using Python 3.11 or newer:

```bash
python -m pip install .
libkt --help
```

Follow the [installation guide](getting-started.md) to choose optional
backends and set up an experiment. The [development guide](development/index.md)
describes testing, building packages, and contributing documentation.

```{toctree}
:hidden:
:maxdepth: 2

getting-started
user-guide/index
reference/index
development/index
license
```
