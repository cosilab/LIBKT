# Configuration

Every experiment is described by an `ExperimentConfig`. The same settings
can be constructed in Python or loaded from JSON.

## Configuration sections

| Section | Purpose |
| --- | --- |
| `exp_name` | Experiment name used for dataset-specific behavior and outputs |
| `data` | Dataset path, student split, time horizon, and filtering |
| `dbn` | Emission, transition, and prior settings |
| `qmatrix` | Rubric-to-skill mapping construction |
| `skill_graph` | Skill prerequisite construction |
| `training` | Models, optimization, evaluation, and checkpoints |
| `likelihood_llm` | Answer likelihood scoring |
| `generation_llm` | Student answer generation |
| `grading_llm` | Training and validation response grading |
| `test_grading_llm` | Generated-code semantic grading |
| `construction_llm` | Q-matrix and skill graph construction |

## A basic configuration

This example selects the local BKT baseline with predefined structures.
Set the dataset path to your own schema-compatible JSON file.

```json
{
  "exp_name": "my_dataset",
  "data": {
    "data_path": "data/my_dataset/dataset.json",
    "random_seed": 42
  },
  "likelihood_llm": {"mode": "nonllm"},
  "qmatrix": {"construction_method": "predefined"},
  "skill_graph": {"construction_method": "predefined"},
  "training": {
    "models": "BKT",
    "method": "MLE",
    "num_epochs": 100,
    "batch_size": 64
  }
}
```

The config file is resolved from the command-line path. Relative dataset
paths are searched from the working directory and the config's ancestor
directories. Absolute dataset paths are also supported.

## Models and estimation

`training.models` accepts a model name or a comma-separated list. Local
models include `LIBKT`, `LIBKT-noisy`, `Majority`, `BKT`, `DBKT`, and `IRT`.
`DBKT_tau` and `IRT_tau` additionally estimate a per-student solution
rationality parameter. The pyKT adapter supplies further baselines.

Select an estimation method such as `MLE`, `EM-Exact`, `EM-Approx`, or
`EM-Approx-V2` appropriate to the selected model. CodeWorkoutS19 and
FalconCode62 LIBKT experiments use the solution-aware `EM-Approx-V2` path.
Direct LLM knowledge tracing uses `training.method="LLMKT"`.

### pyKT model availability

The models available through the adapter depend on the installed pyKT
distribution. The PyPI `pykt-toolkit` 0.0.38 release supplies the classic
models, including DKT, DKVMN, AKT, ATKT, GKT, SAKT, SAINT, SKVMN, Deep-IRT,
and IEKT. Extended models such as QIKT, UKT, HCGKT, RobustKT, and LefoKT-AKT
require a pyKT implementation that includes them. Some research configs
select these extensions; set `training.models` to the available models for
your environment.

## Structures and priors

`qmatrix.construction_method` supports `predefined`, `prompts`, and
`embeddings`. The skill graph supports these methods plus `human`.
Predefined structures come from the dataset metadata or the configured
Q-matrix file. Prompt and embedding construction use `construction_llm`.

`training.update_qmatrix` controls updates during fitting:

| Value | Behavior |
| --- | --- |
| `none` | Keep the constructed mapping fixed |
| `gradient` | Optimize the mapping with the model |
| `llm` | Use validation error and skill-rubric correlation reports for revision |

## Seeds and compatibility

`--seed` selects the run seed and defaults to `42`. It overrides
`training.seed`. The student split seed is configured independently through
`data.random_seed`, which makes matched runs across models possible.

The loader accepts the legacy `llm` section as an alias for
`likelihood_llm`. For older configs, unspecified generation, grading, and
construction settings fall back to the appropriate earlier LLM section.
Set these sections explicitly when different tasks use different models.

See the [configuration API](../reference/configuration.md) for all
dataclasses, defaults, and serialization methods.
