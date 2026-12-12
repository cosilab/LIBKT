# API reference

The configuration and dataset schema references below are generated from
the package's Python docstrings. The command reference covers the installed
CLI and standalone generated-code evaluation.

```{toctree}
:maxdepth: 2

configuration
data
cli
```

## Pipeline entry points

| Import | Purpose |
| --- | --- |
| `libkt.main.run_pipeline` | End-to-end training and held-out evaluation |
| `libkt.data.load_dataset` | Load and normalize a JSON dataset |
| `libkt.data.build_dataloaders` | Create student-based data loaders |
| `libkt.model.build_model` | Construct the selected model |
| `libkt.inference.build_trainer` | Select the matching trainer |
| `libkt.evaluation.build_evaluator` | Select the matching evaluator |

These entry points load the model dependencies when called or imported.
Configuration objects and schema dataclasses can be used independently.
See the [user guide](../user-guide/index.md) for the expected inputs and
experiment workflow.

## Analysis modules

| Module | Purpose |
| --- | --- |
| `libkt.analysis.find_wrong_rubric_prediction` | Rank rubric-level classification errors |
| `libkt.analysis.compute_skill_rubric_correlation` | Analyze learning-rate and prediction associations |

The [analysis guide](../user-guide/analysis.md) shows their command-line usage
and report formats.
