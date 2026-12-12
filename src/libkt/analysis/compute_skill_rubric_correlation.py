"""Correlate per-step student learning rates with rubric predictions.

``student_predictions.json`` contains the constrained student beta vector and
the predicted rubric probabilities at each evaluation time step.  This module
computes a Pearson correlation between every skill's beta value and every
selected rubric's predicted probability.  Rubrics are selected by prediction
error rate (descending), then by the number of errors (descending).

Only rubrics with at least one wrong prediction and at least 20 total
predictions are considered by default, and the top 50 are analyzed.  One plot
is written per rubric; required skills are highlighted in orange and with bold
tick labels.

Usage::

    python -m libkt.analysis.compute_skill_rubric_correlation \
        --result-dir results/my_experiment/.../nonllm

    python -m libkt.analysis.compute_skill_rubric_correlation \
        --config configs/codeworkouts19/nonllm/em-approx_human.json \
        --seed 123
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import textwrap
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from libkt.analysis.find_wrong_rubric_prediction import (
    _candidate_result_roots,
    _configure_codeworkout_method,
    _configured_model_names,
    _resolve_config_path,
    _result_dir,
)
from libkt.config import ExperimentConfig

logger = logging.getLogger(__name__)

STUDENT_PREDICTIONS_FILENAME = "student_predictions.json"
OUTPUT_JSON_FILENAME = "skill_rubric_correlations.json"
OUTPUT_CSV_FILENAME = "skill_rubric_correlations.csv"
PLOTS_DIRNAME = "skill_rubric_correlation_plots"
DEFAULT_TOP_K = 50
DEFAULT_MIN_TOTAL_PRED = 20


def _finite_float(value: Any) -> float | None:
    """Return a finite float, rejecting booleans and malformed values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def _probability(value: Any) -> float | None:
    """Return a valid probability in the closed unit interval."""
    converted = _finite_float(value)
    if converted is None or not 0.0 <= converted <= 1.0:
        return None
    return converted


def _predicted_probability(rubric: Mapping[str, Any]) -> float | None:
    """Read the positive-class probability from current or legacy rows."""
    direct = _probability(rubric.get("pred_prob"))
    if direct is not None:
        return direct
    probabilities = rubric.get("probabilities")
    if isinstance(probabilities, Mapping):
        positive_probability = _first_present(
            probabilities.get("1"), probabilities.get(1)
        )
        return _probability(positive_probability)
    return None


def _binary_truth(value: Any) -> int | None:
    """Normalize a binary rubric score without silently thresholding it."""
    converted = _finite_float(value)
    if converted is None or converted not in {0.0, 1.0}:
        return None
    return int(converted)


def _optional_int(value: Any) -> int | None:
    """Return an integer for integral JSON values."""
    converted = _finite_float(value)
    if converted is None or not converted.is_integer():
        return None
    return int(converted)


def _int_values(value: Any) -> list[int]:
    """Convert a JSON list of identifiers to unique integers in order."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    result: list[int] = []
    seen: set[int] = set()
    for item in value:
        converted = _optional_int(item)
        if converted is not None and converted not in seen:
            result.append(converted)
            seen.add(converted)
    return result


def _first_present(*values: Any) -> Any:
    for value in values:
        if value is not None and value != "":
            return value
    return None


def _rubric_key(rubric: Mapping[str, Any]) -> str | None:
    """Return the most stable available identity for one rubric."""
    key = str(rubric.get("rubric_key", "")).strip()
    if key:
        return key

    global_index = _optional_int(
        _first_present(
            rubric.get("question_rubric_idx"),
            rubric.get("global_rubric_index"),
            rubric.get("rubric_global_index"),
        )
    )
    if global_index is not None:
        return f"global__{global_index}"

    question_id = str(rubric.get("source_question_id", "")).strip()
    rubric_index = _optional_int(rubric.get("rubric_index"))
    if question_id and rubric_index is not None:
        return f"{question_id}__{rubric_index}"
    return None


def _rubric_metadata_by_key(
    predictions: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Index top-level rubric metadata from ``student_predictions.json``."""
    indexed: dict[str, dict[str, Any]] = {}
    rubrics = predictions.get("rubrics", [])
    if not isinstance(rubrics, list):
        return indexed
    for rubric in rubrics:
        if not isinstance(rubric, Mapping):
            continue
        key = _rubric_key(rubric)
        if key is not None:
            indexed[key] = dict(rubric)
    return indexed


def _iter_steps(
    predictions: Mapping[str, Any],
    *,
    split: str | None,
) -> Iterable[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """Yield valid ``(student, step)`` pairs for the requested split."""
    students = predictions.get("students", [])
    if not isinstance(students, list):
        raise ValueError("student_predictions.json must contain a 'students' list.")

    for student in students:
        if not isinstance(student, Mapping):
            continue
        if split is not None and student.get("split", split) != split:
            continue
        steps = student.get("time_steps", [])
        if not isinstance(steps, list):
            continue
        for step in steps:
            if isinstance(step, Mapping):
                yield student, step


def _initial_rubric_record(
    key: str,
    rubric: Mapping[str, Any],
    top_level_metadata: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Create one error-ranking record with metadata fallbacks."""
    metadata = top_level_metadata.get(key, {})
    question_id = _first_present(
        rubric.get("source_question_id"), metadata.get("source_question_id")
    )
    rubric_index = _optional_int(
        _first_present(rubric.get("rubric_index"), metadata.get("rubric_index"))
    )
    if rubric_index is None and question_id:
        match = re.match(rf"^{re.escape(str(question_id))}__(\d+)$", key)
        if match:
            rubric_index = int(match.group(1))
    rubric_skill_ids = _int_values(rubric.get("skill_ids"))
    metadata_skill_ids = _int_values(metadata.get("skill_ids"))

    return {
        "rubric_key": key,
        "rubric_id": _first_present(rubric.get("rubric_id"), metadata.get("rubric_id")),
        "source_question_id": str(question_id) if question_id is not None else None,
        "rubric_index": rubric_index,
        "question_rubric_idx": _optional_int(
            _first_present(
                rubric.get("question_rubric_idx"),
                metadata.get("question_rubric_idx"),
            )
        ),
        "description": _first_present(
            rubric.get("description"), metadata.get("description")
        ),
        "criterion": _first_present(rubric.get("criterion"), metadata.get("criterion")),
        "skill_ids": rubric_skill_ids or metadata_skill_ids,
        "false_negative": 0,
        "false_positive": 0,
        "total_predictions": 0,
    }


def _natural_rubric_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    """Provide a deterministic natural tie-breaker for rubric rankings."""
    question_id = str(record.get("source_question_id") or "")
    match = re.search(r"(\d+)", question_id)
    question_number = int(match.group(1)) if match else -1
    question_prefix = question_id[: match.start()] if match else question_id
    rubric_index = _optional_int(record.get("rubric_index"))
    global_index = _optional_int(record.get("question_rubric_idx"))
    return (
        question_prefix.casefold(),
        question_number,
        question_id.casefold(),
        rubric_index if rubric_index is not None else math.inf,
        global_index if global_index is not None else math.inf,
        str(record.get("rubric_key") or ""),
    )


def rank_wrong_rubrics(
    predictions: Mapping[str, Any],
    *,
    threshold: float = 0.5,
    split: str | None = "test",
    top_k: int = DEFAULT_TOP_K,
    min_total_pred: int = DEFAULT_MIN_TOTAL_PRED,
) -> list[dict[str, Any]]:
    """Return the top wrongly predicted rubrics.

    Ranking follows the requested ordering exactly: wrong prediction rate
    first, wrong prediction count second.  Rubrics with no wrong predictions
    are omitted, as are rubrics with fewer than ``min_total_pred`` valid
    predictions.  ``top_k < 0`` retains every remaining rubric with an error.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1; got {threshold}.")
    if min_total_pred < 0:
        raise ValueError(
            f"min_total_pred must be a non-negative integer; got {min_total_pred}."
        )
    if top_k == 0:
        return []

    metadata = _rubric_metadata_by_key(predictions)
    grouped: dict[str, dict[str, Any]] = {}

    for _, step in _iter_steps(predictions, split=split):
        rubric_scores = step.get("rubric_scores", [])
        if not isinstance(rubric_scores, list):
            continue
        for rubric in rubric_scores:
            if not isinstance(rubric, Mapping):
                continue
            truth = _binary_truth(rubric.get("true"))
            probability = _predicted_probability(rubric)
            key = _rubric_key(rubric)
            if truth is None or probability is None or key is None:
                continue

            if key not in grouped:
                grouped[key] = _initial_rubric_record(key, rubric, metadata)
            record = grouped[key]
            record["total_predictions"] += 1
            predicted = int(probability >= threshold)
            if predicted != truth:
                if truth == 1:
                    record["false_negative"] += 1
                else:
                    record["false_positive"] += 1

    ranking: list[dict[str, Any]] = []
    for record in grouped.values():
        if int(record["total_predictions"]) < min_total_pred:
            continue
        wrong_count = int(record["false_negative"]) + int(record["false_positive"])
        if wrong_count == 0:
            continue
        record["wrong_count"] = wrong_count
        record["wrong_rate"] = wrong_count / int(record["total_predictions"])
        ranking.append(record)

    ranking.sort(
        key=lambda record: (
            -float(record["wrong_rate"]),
            -int(record["wrong_count"]),
            _natural_rubric_key(record),
        )
    )
    if top_k > 0:
        ranking = ranking[:top_k]
    for rank, record in enumerate(ranking, start=1):
        record["rank"] = rank
    return ranking


def build_skill_metadata(
    predictions: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Return skill metadata in beta-vector order, filling missing entries."""
    indexed: dict[int, dict[str, Any]] = {}
    skills = predictions.get("skills", [])
    if isinstance(skills, list):
        for fallback_index, skill in enumerate(skills):
            if not isinstance(skill, Mapping):
                continue
            skill_index = _optional_int(skill.get("skill_index"))
            if skill_index is None:
                skill_index = fallback_index
            if skill_index < 0:
                continue
            skill_id = _optional_int(skill.get("skill_id"))
            if skill_id is None:
                skill_id = skill_index
            indexed[skill_index] = {
                "skill_index": skill_index,
                "skill_id": skill_id,
                "skill_name": str(skill.get("name") or f"Skill {skill_id}"),
            }

    max_beta_size = 0
    for _, step in _iter_steps(predictions, split=None):
        parameters = step.get("student_parameters")
        beta = parameters.get("beta") if isinstance(parameters, Mapping) else None
        if isinstance(beta, Sequence) and not isinstance(beta, (str, bytes)):
            max_beta_size = max(max_beta_size, len(beta))

    size = max(max_beta_size, max(indexed, default=-1) + 1)
    return [
        indexed.get(
            skill_index,
            {
                "skill_index": skill_index,
                "skill_id": skill_index,
                "skill_name": f"Skill {skill_index}",
            },
        )
        for skill_index in range(size)
    ]


def _pearson_correlation(
    beta_values: Sequence[float],
    rubric_probabilities: Sequence[float],
) -> float | None:
    """Compute Pearson's r, returning ``None`` when it is undefined."""
    if len(beta_values) < 2 or len(beta_values) != len(rubric_probabilities):
        return None
    x = np.asarray(beta_values, dtype=float)
    y = np.asarray(rubric_probabilities, dtype=float)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None
    if np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return None
    correlation = float(np.corrcoef(x, y)[0, 1])
    if not math.isfinite(correlation):
        return None
    return max(-1.0, min(1.0, correlation))


def compute_correlations(
    predictions: Mapping[str, Any],
    ranked_rubrics: Sequence[Mapping[str, Any]],
    skills: Sequence[Mapping[str, Any]],
    *,
    split: str | None = "test",
) -> list[dict[str, Any]]:
    """Correlate each selected rubric probability with all per-step betas."""
    selected_keys = {str(rubric["rubric_key"]) for rubric in ranked_rubrics}
    pair_values: dict[str, list[tuple[list[float], list[float]]]] = {
        key: [([], []) for _ in skills] for key in selected_keys
    }

    for _, step in _iter_steps(predictions, split=split):
        parameters = step.get("student_parameters")
        beta = parameters.get("beta") if isinstance(parameters, Mapping) else None
        if not isinstance(beta, Sequence) or isinstance(beta, (str, bytes)):
            continue

        rubric_scores = step.get("rubric_scores", [])
        if not isinstance(rubric_scores, list):
            continue
        for rubric in rubric_scores:
            if not isinstance(rubric, Mapping):
                continue
            key = _rubric_key(rubric)
            probability = _predicted_probability(rubric)
            if key not in selected_keys or probability is None:
                continue
            for skill_index in range(min(len(beta), len(skills))):
                beta_value = _finite_float(beta[skill_index])
                if beta_value is None:
                    continue
                pair_values[key][skill_index][0].append(beta_value)
                pair_values[key][skill_index][1].append(probability)

    output: list[dict[str, Any]] = []
    for rubric in ranked_rubrics:
        record = dict(rubric)
        key = str(record["rubric_key"])
        required_skill_ids = set(_int_values(record.get("skill_ids", [])))
        correlations: list[dict[str, Any]] = []
        for skill_index, skill in enumerate(skills):
            beta_values, probabilities = pair_values[key][skill_index]
            skill_id = _optional_int(skill.get("skill_id"))
            correlations.append(
                {
                    "skill_index": skill_index,
                    "skill_id": skill_id,
                    "skill_name": str(
                        skill.get("skill_name") or f"Skill {skill_index}"
                    ),
                    "required_by_rubric": skill_id in required_skill_ids,
                    "correlation": _pearson_correlation(beta_values, probabilities),
                    "sample_size": len(beta_values),
                }
            )
        record["correlations"] = correlations
        output.append(record)
    return output


def build_report(
    predictions: Mapping[str, Any],
    *,
    source_path: str | Path | None = None,
    model_name: str | None = None,
    threshold: float = 0.5,
    split: str | None = "test",
    top_k: int = DEFAULT_TOP_K,
    min_total_pred: int = DEFAULT_MIN_TOTAL_PRED,
) -> dict[str, Any]:
    """Build the complete serializable correlation report."""
    if min_total_pred < 0:
        raise ValueError(
            f"min_total_pred must be a non-negative integer; got {min_total_pred}."
        )
    all_wrong = rank_wrong_rubrics(
        predictions,
        threshold=threshold,
        split=split,
        top_k=-1,
        min_total_pred=0,
    )
    eligible = [
        rubric
        for rubric in all_wrong
        if int(rubric["total_predictions"]) >= min_total_pred
    ]
    selected = eligible if top_k < 0 else eligible[:top_k]
    for rank, record in enumerate(selected, start=1):
        record["rank"] = rank
    skills = build_skill_metadata(predictions)
    correlated = compute_correlations(
        predictions,
        selected,
        skills,
        split=split,
    )
    return {
        "source_student_predictions": str(source_path) if source_path else None,
        "model_name": model_name,
        "split": split if split is not None else "all",
        "prediction_threshold": threshold,
        "correlation_method": "pearson",
        "selection_order": ["wrong_rate_desc", "wrong_count_desc"],
        "top_k": top_k,
        "min_total_pred": min_total_pred,
        "num_skills": len(skills),
        "rubrics_with_wrong_predictions": len(all_wrong),
        "rubrics_meeting_min_total_pred": len(eligible),
        "analyzed_rubrics": len(correlated),
        "rubrics": correlated,
    }


def _safe_filename(value: Any) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return safe.strip("._") or "unknown_rubric"


def plot_rubric_correlations(
    report: Mapping[str, Any],
    plots_dir: str | Path,
) -> list[Path]:
    """Draw one all-skill correlation plot for every selected rubric."""
    output_dir = Path(plots_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    rubrics = report.get("rubrics", [])
    if not isinstance(rubrics, list):
        return paths

    for rubric in rubrics:
        if not isinstance(rubric, Mapping):
            continue
        correlations = rubric.get("correlations", [])
        if not isinstance(correlations, list) or not correlations:
            logger.warning(
                "Skipping plot for %s because no skills were found.",
                rubric.get("rubric_key", "unknown rubric"),
            )
            continue

        order = sorted(
            range(len(correlations)),
            key=lambda index: (
                correlations[index].get("correlation") is not None,
                (
                    correlations[index].get("correlation")
                    if correlations[index].get("correlation") is not None
                    else -math.inf
                ),
            ),
        )
        ordered = [correlations[index] for index in order]
        values = [
            float(item["correlation"]) if item.get("correlation") is not None else 0.0
            for item in ordered
        ]
        required = [bool(item.get("required_by_rubric")) for item in ordered]
        defined = [item.get("correlation") is not None for item in ordered]
        labels = [
            f"{item.get('skill_name', 'Skill')} [id={item.get('skill_id')}]"
            for item in ordered
        ]

        figure_height = max(5.5, 0.36 * len(ordered) + 2.8)
        fig, axis = plt.subplots(figsize=(11, figure_height))
        y_positions = np.arange(len(ordered))
        colors = ["#F28E2B" if is_required else "#4E79A7" for is_required in required]
        bars = axis.barh(y_positions, values, color=colors, alpha=0.9)
        for bar, is_defined in zip(bars, defined):
            if not is_defined:
                bar.set_hatch("///")
                bar.set_alpha(0.35)

        axis.axvline(0.0, color="#333333", linewidth=0.8)
        axis.set_xlim(-1.0, 1.0)
        axis.set_yticks(y_positions, labels=labels)
        axis.set_xlabel(
            "Pearson correlation: student beta vs. predicted rubric probability"
        )
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
        for tick_label, is_required in zip(axis.get_yticklabels(), required):
            if is_required:
                tick_label.set_color("#B45309")
                tick_label.set_fontweight("bold")

        for y_position, value, is_defined in zip(y_positions, values, defined):
            if not is_defined:
                axis.text(
                    0.015,
                    y_position,
                    "N/A",
                    va="center",
                    ha="left",
                    fontsize=8,
                    color="#555555",
                )
            elif abs(value) >= 0.035:
                axis.text(
                    value - math.copysign(0.015, value),
                    y_position,
                    f"{value:.3f}",
                    va="center",
                    ha="right" if value > 0 else "left",
                    fontsize=8,
                    color="white",
                )
            else:
                axis.text(
                    value + 0.015,
                    y_position,
                    f"{value:.3f}",
                    va="center",
                    ha="left",
                    fontsize=8,
                    color="#333333",
                )

        rubric_label = rubric.get("rubric_id") or rubric.get("rubric_key")
        description = rubric.get("description") or rubric.get("criterion") or ""
        title = (
            f"Rank {rubric.get('rank')}: {rubric_label} | "
            f"wrong rate={float(rubric.get('wrong_rate', 0.0)):.1%}, "
            f"wrong={rubric.get('wrong_count', 0)}/"
            f"{rubric.get('total_predictions', 0)}"
        )
        if description:
            title += "\n" + textwrap.shorten(str(description), width=120)
        axis.set_title(title)
        axis.legend(
            handles=[
                Patch(facecolor="#F28E2B", label="Required by rubric"),
                Patch(facecolor="#4E79A7", label="Other skill"),
                Patch(
                    facecolor="#999999",
                    hatch="///",
                    alpha=0.35,
                    label="Undefined correlation",
                ),
            ],
            loc="lower right",
        )
        fig.tight_layout()

        rank = _optional_int(rubric.get("rank")) or len(paths) + 1
        filename = f"{rank:02d}_{_safe_filename(rubric.get('rubric_key'))}.png"
        path = output_dir / filename
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def save_report(
    report: Mapping[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path, list[Path]]:
    """Save the JSON/CSV correlation values and all per-rubric plots."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / OUTPUT_JSON_FILENAME
    csv_path = directory / OUTPUT_CSV_FILENAME

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)

    fieldnames = [
        "rank",
        "rubric_key",
        "rubric_id",
        "source_question_id",
        "rubric_index",
        "question_rubric_idx",
        "wrong_rate",
        "wrong_count",
        "false_negative",
        "false_positive",
        "total_predictions",
        "required_skill_ids",
        "skill_index",
        "skill_id",
        "skill_name",
        "required_by_rubric",
        "correlation",
        "sample_size",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        rubrics = report.get("rubrics", [])
        for rubric in rubrics if isinstance(rubrics, list) else []:
            correlations = rubric.get("correlations", [])
            for correlation in correlations if isinstance(correlations, list) else []:
                writer.writerow(
                    {
                        "rank": rubric.get("rank"),
                        "rubric_key": rubric.get("rubric_key"),
                        "rubric_id": rubric.get("rubric_id"),
                        "source_question_id": rubric.get("source_question_id"),
                        "rubric_index": rubric.get("rubric_index"),
                        "question_rubric_idx": rubric.get("question_rubric_idx"),
                        "wrong_rate": rubric.get("wrong_rate"),
                        "wrong_count": rubric.get("wrong_count"),
                        "false_negative": rubric.get("false_negative"),
                        "false_positive": rubric.get("false_positive"),
                        "total_predictions": rubric.get("total_predictions"),
                        "required_skill_ids": json.dumps(rubric.get("skill_ids", [])),
                        "skill_index": correlation.get("skill_index"),
                        "skill_id": correlation.get("skill_id"),
                        "skill_name": correlation.get("skill_name"),
                        "required_by_rubric": correlation.get("required_by_rubric"),
                        "correlation": correlation.get("correlation"),
                        "sample_size": correlation.get("sample_size"),
                    }
                )

    plot_paths = plot_rubric_correlations(report, directory / PLOTS_DIRNAME)
    return json_path, csv_path, plot_paths


def load_student_predictions(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate ``student_predictions.json``."""
    prediction_path = Path(path)
    with open(prediction_path, encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"{prediction_path} must contain a JSON object.")
    if not isinstance(payload.get("students"), list):
        raise ValueError(f"{prediction_path} must contain a top-level 'students' list.")
    return payload


def analyze_prediction_file(
    prediction_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    model_name: str | None = None,
    threshold: float = 0.5,
    split: str | None = "test",
    top_k: int = DEFAULT_TOP_K,
    min_total_pred: int = DEFAULT_MIN_TOTAL_PRED,
) -> tuple[dict[str, Any], Path, Path, list[Path]]:
    """Analyze one saved student-prediction artifact and write its outputs."""
    path = Path(prediction_path)
    if path.is_dir():
        path = path / STUDENT_PREDICTIONS_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Student predictions not found: {path}")

    predictions = load_student_predictions(path)
    report = build_report(
        predictions,
        source_path=path,
        model_name=model_name,
        threshold=threshold,
        split=split,
        top_k=top_k,
        min_total_pred=min_total_pred,
    )
    json_path, csv_path, plot_paths = save_report(
        report, output_dir if output_dir is not None else path.parent
    )
    return report, json_path, csv_path, plot_paths


def find_student_prediction_files(
    config: ExperimentConfig,
    config_path: str | Path,
    seed: int,
    *,
    results_dir: str | Path | None = None,
) -> list[tuple[str, Path]]:
    """Find student-prediction files using the evaluator's result layout."""
    resolved_config_path = _resolve_config_path(config_path)
    roots = _candidate_result_roots(resolved_config_path, results_dir)
    found: list[tuple[str, Path]] = []
    expected: list[Path] = []
    for model_name in _configured_model_names(config):
        for root in roots:
            path = (
                _result_dir(config, model_name, seed, root)
                / STUDENT_PREDICTIONS_FILENAME
            )
            expected.append(path)
            if path.is_file():
                found.append((model_name, path))
                break
        else:
            logger.warning(
                "No %s found for model %s (seed %d).",
                STUDENT_PREDICTIONS_FILENAME,
                model_name,
                seed,
            )
    if not found:
        checked = "\n  - ".join(str(path) for path in expected)
        raise FileNotFoundError(
            f"Could not find {STUDENT_PREDICTIONS_FILENAME}. Checked:\n  - {checked}"
        )
    return found


def analyze_config(
    config_path: str | Path,
    *,
    seed: int = 42,
    results_dir: str | Path | None = None,
    threshold: float = 0.5,
    split: str | None = "test",
    top_k: int = DEFAULT_TOP_K,
    min_total_pred: int = DEFAULT_MIN_TOTAL_PRED,
) -> list[tuple[dict[str, Any], Path, Path, list[Path]]]:
    """Locate and analyze all models selected by an experiment config."""
    resolved_config_path = _resolve_config_path(config_path)
    config = ExperimentConfig.from_json(resolved_config_path)
    _configure_codeworkout_method(config)
    outputs = []
    for model_name, path in find_student_prediction_files(
        config,
        resolved_config_path,
        seed,
        results_dir=results_dir,
    ):
        outputs.append(
            analyze_prediction_file(
                path,
                model_name=model_name,
                threshold=threshold,
                split=split,
                top_k=top_k,
                min_total_pred=min_total_pred,
            )
        )
    return outputs


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Correlate per-step student betas with predicted rubric probabilities "
            "for the top wrongly predicted rubrics."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--config",
        help="Experiment config used to locate student_predictions.json.",
    )
    source.add_argument(
        "--result-dir",
        help="Explicit result directory containing student_predictions.json.",
    )
    source.add_argument(
        "--student-predictions",
        help="Explicit path to student_predictions.json.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Experiment seed used with --config (default: 42).",
    )
    parser.add_argument(
        "--results-dir",
        help="Override the base results directory used with --config.",
    )
    parser.add_argument(
        "--output-dir",
        help="Output directory for an explicit file/result directory analysis.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for a positive rubric prediction (default: 0.5).",
    )
    parser.add_argument(
        "--split",
        default="test",
        help='Student split to analyze; use "all" for every split (default: test).',
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of wrong rubrics to analyze; -1 means all (default: 50).",
    )
    parser.add_argument(
        "--min_total_pred",
        "--min-total-pred",
        dest="min_total_pred",
        type=int,
        default=DEFAULT_MIN_TOTAL_PRED,
        help=(
            "Exclude rubrics with fewer total predictions than this value "
            "(default: 20)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = _build_argument_parser()
    args = parser.parse_args(argv)
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")
    if args.top_k == 0 or args.top_k < -1:
        parser.error("--top-k must be a positive integer or -1.")
    if args.min_total_pred < 0:
        parser.error("--min_total_pred must be a non-negative integer.")
    if args.config and args.output_dir:
        parser.error(
            "--output-dir is only supported with an explicit prediction source."
        )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    split = None if args.split.casefold() == "all" else args.split
    if args.config:
        outputs = analyze_config(
            args.config,
            seed=args.seed,
            results_dir=args.results_dir,
            threshold=args.threshold,
            split=split,
            top_k=args.top_k,
            min_total_pred=args.min_total_pred,
        )
    else:
        prediction_path = args.student_predictions or args.result_dir
        outputs = [
            analyze_prediction_file(
                prediction_path,
                output_dir=args.output_dir,
                threshold=args.threshold,
                split=split,
                top_k=args.top_k,
                min_total_pred=args.min_total_pred,
            )
        ]

    for report, json_path, csv_path, plot_paths in outputs:
        print(
            f"Analyzed {report['analyzed_rubrics']} of "
            f"{report['rubrics_with_wrong_predictions']} rubrics with errors."
        )
        print(f"Saved JSON correlations: {json_path}")
        print(f"Saved CSV correlations:  {csv_path}")
        print(f"Saved {len(plot_paths)} plot(s): {json_path.parent / PLOTS_DIRNAME}")


if __name__ == "__main__":
    main()
