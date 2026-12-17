# Command-line reference

## Training and evaluation

```bash
libkt --config CONFIG.json [OPTIONS]
python -m libkt --config CONFIG.json [OPTIONS]
python -m libkt.main --config CONFIG.json [OPTIONS]
```

| Option | Description |
| --- | --- |
| `--config PATH` | Experiment JSON file |
| `--seed INT` | Run seed; defaults to `42` and overrides `training.seed` |
| `--mock-run` | Debug with approximately 10% of the students |
| `--resume` | Resume from the run's saved checkpoint |
| `--resume-from PATH` | Select a checkpoint file or run directory |
| `--test-only` | Load a checkpoint and run held-out evaluation |
| `--offline` | Require existing answer-likelihood caches |
| `--checkpoint-every INT` | Periodic checkpoint interval; `0` disables it |
| `--version` | Show the installed version |
| `--help` | Show all options and exit |

Without `--config`, the command creates the default experiment settings.
Provide dataset settings before running a real experiment.

## Standalone generated-code evaluation

For CodeWorkoutS19 and FalconCode62, run `libkt.main_eval` after the normal
training or `--test-only` command, using the same config and seed:

```bash
python -m libkt.main_eval --config CONFIG.json --seed 123
```

| Option | Description |
| --- | --- |
| `--config PATH` | Experiment JSON file used for the saved run |
| `--seed INT` | Run seed, default `42` |
| `--use-gt-condition` | Use ground-truth solution and rubric conditions |
| `--generate-only` | Save submissions without execution, grading, or metrics |
| `--recompute-tc` | Recompute executable-testcase results from saved submissions |
| `--recompute_codesim` | Recompute CodeBLEU, JPlag, and CodeBERTScore |
| `--recompute_smt` | Regrade semantic rubrics and recompute semantic metrics |

By default, generation uses the model's predicted solution and rubric scores
from `code_generation_inputs.json`. If `generated_codes.json` already exists,
saved submissions are evaluated directly without generating again.
`--generate-only` is available through this entry point.

Recomputation options preserve unrelated saved metrics and require existing
generated submissions. Use one recomputation option per invocation; they
cannot be combined with `--generate-only`. See
[running experiments](../experiments.md) for the full workflow.

## Analysis

```bash
python -m libkt.analysis.find_wrong_rubric_prediction --help
python -m libkt.analysis.compute_skill_rubric_correlation --help
```

See [analyzing predictions](../user-guide/analysis.md) for input paths,
selection options, and report outputs.
