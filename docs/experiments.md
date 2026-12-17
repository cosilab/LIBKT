# Running experiments

## Pipeline

`libkt.main.run_pipeline` loads data, constructs prerequisite structures,
builds priors, creates the model and data loaders, trains, and evaluates.
The command-line interface exposes this pipeline:

```bash
libkt --config configs/codeworkouts19/libkt/static/em-approx_gemma4-31b.json --seed 123
```

The equivalent module commands are `python -m libkt` and
`python -m libkt.main`. Run from the repository root when using the supplied
configs and relative data paths.

## Checkpoints and debugging

| Option | Behavior |
| --- | --- |
| `--mock-run` | Use a small subset, approximately 10% of the students |
| `--checkpoint-every N` | Save periodic checkpoints every N epochs |
| `--resume` | Resume from a checkpoint in the run directory |
| `--resume-from PATH` | Load a specific checkpoint file or run directory |
| `--test-only` | Load a checkpoint and perform held-out evaluation |
| `--offline` | Require saved answer-likelihood scores and a local tokenizer |

For a saved run:

```bash
libkt --config my_experiment.json --seed 123 --resume
libkt --config my_experiment.json --seed 123 --test-only --resume-from results/my_run
```

The seed, config, and checkpoint must identify compatible model settings.

## Generated-code evaluation

For CodeWorkoutS19 and FalconCode62, a normal evaluation exports
`code_generation_inputs.json`. Use `libkt.main_eval` to generate and evaluate
submissions from those inputs, with the same config and seed as the model run:

```bash
libkt --config my_experiment.json --seed 123
python -m libkt.main_eval --config my_experiment.json --seed 123
```

To refresh model predictions from a checkpoint first, run the normal command
with `--test-only`, then run `libkt.main_eval`.

`generation_llm` controls answer generation; `test_grading_llm` controls
semantic grading. Keep the dataset's starter templates and test harnesses
available. Java execution needs a JDK, and JPlag similarity evaluation needs
a CLI JAR configured through `JPLAG_JAR`.

By default, generation uses the model's predicted solution and rubric scores.
Use `--use-gt-condition` with `libkt.main_eval` to condition generation on the
recorded ground-truth solution and rubric scores. To save code first and
evaluate it later:

```bash
python -m libkt.main_eval --config my_experiment.json --seed 123 --generate-only
python -m libkt.main_eval --config my_experiment.json --seed 123
```

An existing `generated_codes.json` is reevaluated without generating again.
The per-batch response cache supports interrupted generation.

Selective reevaluation is available through `--recompute-tc`,
`--recompute_codesim`, and `--recompute_smt`. See the
[command reference](reference/cli.md) for their scope.

## Fixed observation noise

Select `LIBKT-noisy`, disable answer-likelihood scoring, and provide a
symmetric rubric noise rate:

```json
{
  "dbn": {"emission": {"epsilon": 0.1}},
  "likelihood_llm": {"mode": "nonllm"},
  "training": {"models": "LIBKT-noisy", "method": "EM-Approx-V2"}
}
```

These settings are added to a complete experiment config. The fixed epsilon
must be finite and in `[0, 0.5]`. It applies to semantic rubric observations;
testcase outcomes retain their original likelihood. This is a sensitivity
setting, rather than an estimated grading error rate.

The observation probability is
`P(Z=1 | S) = epsilon + (1 - 2 * epsilon) * P(Y=1 | S)`, where `Y` is the
latent rubric outcome and `Z` is the recorded grade. Saved rubric predictions
target `Z`; generation inputs use the latent probabilities for `Y`.

Example configs are under `configs/<dataset>/libkt_noisy/static/`:

```bash
libkt --config configs/codeworkouts19/libkt_noisy/static/gemma4-31b/epsilon0.1.json --seed 123
```

Use matched seeds and student splits when comparing noise settings.

## Incremental solutions and rubrics

An experiment name ending in `_incorub`, such as `CodeWorkoutS19_incorub`,
enables incremental evaluation. The initial model contains solutions and
rubrics observed in train/validation data. Each test student's model grows
when a new solution is encountered, after predicting that interaction.

Incremental runs save `incremental_rubrics.json` and
`incremental_discoveries.json`. The base model retains its initial rubric
layout because discoveries are student-specific. Some evaluators also save
`incremental_joint_targets.json` for subsequent metric computation.

## Outputs and timing

Outputs are written under `results/`, organized by experiment, model,
estimation method, seed, construction strategy, and generation model.
Baseline models are grouped under `results/baselines/`. A run may contain
checkpoints, fitted parameters, `predictions.json`, `student_predictions.json`,
and generated-code inputs.

`timings.json` records completed phases in seconds:

| Field | Measures |
| --- | --- |
| `training_validation_seconds` | Trainer setup, fitting, validation, and checkpoint/history saving |
| `testing_seconds` | Held-out evaluation and test outputs |
| `code_generation_testing_seconds` | Separately invoked generation, execution, grading, and metrics |

Dataset preparation and prerequisite construction are outside these phase
measurements. Each invocation replaces the phases it runs while preserving
other saved phase timings. Unfinished phases remain `null`.

For reports from saved predictions, see the [analysis guide](user-guide/analysis.md).

