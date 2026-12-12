# Analyze saved predictions

The analysis commands operate on saved model predictions. They can be run
after training and evaluation without starting an LLM server.

## Rank rubric prediction errors

`find_wrong_rubric_prediction` reads `predictions.json`, counts false
negatives and false positives per rubric, and writes JSON and CSV rankings.

```bash
python -m libkt.analysis.find_wrong_rubric_prediction \
  --config configs/codeworkouts19/libkt/static/em-approx_gemma4-31b.json \
  --result-dir results/my_run \
  --threshold 0.5 \
  --split test
```

`--result-dir` selects the directory containing `predictions.json` directly.
Without that override, the command locates results from the config and seed.
Use `--results-dir` to change the base results root, or `--show-top` to choose
how many rows appear in the terminal preview.

The outputs are `wrong_rubric_predictions.json` and
`wrong_rubric_predictions.csv` in the result directory. Rankings use the
total error count, including rubrics with zero errors.

## Correlate skills with rubric predictions

`compute_skill_rubric_correlation` reads `student_predictions.json` and
correlates saved student learning-rate parameters with predicted rubric
probabilities. It ranks candidate rubrics by error rate, then error count.

```bash
python -m libkt.analysis.compute_skill_rubric_correlation \
  --result-dir results/my_run \
  --output-dir results/my_run/correlations \
  --top-k 50 \
  --min-total-pred 20
```

Choose one input source: `--config`, `--result-dir`, or
`--student-predictions PATH`. `--output-dir` is available with an explicit
file or result directory. By default, analysis uses the test split, a `0.5`
decision threshold, and rubrics with at least 20 valid predictions. Use
`--split all` to pool splits or `--top-k -1` to retain every eligible rubric
with an error.

The command writes `skill_rubric_correlations.json`,
`skill_rubric_correlations.csv`, and a `skill_rubric_correlation_plots/`
directory. Plots highlight skills assigned to each rubric. Correlation
summaries describe associations in saved model outputs; use the report's
sample sizes when interpreting them.

## Command help

```bash
python -m libkt.analysis.find_wrong_rubric_prediction --help
python -m libkt.analysis.compute_skill_rubric_correlation --help
```
