"""Rank rubrics by false-negative and false-positive prediction counts.

This analysis reads ``predictions.json`` written directly by a LIBKT
evaluator.  It does not use the downstream generated-code or LLM-grading
artifacts.  The result directory is inferred from an experiment config using
the same directory layout as :mod:`libkt.main`.

For every observed rubric, ``pred_prob`` is converted to a binary prediction
with a configurable threshold.  Rubrics are ranked by ``total_wrong`` (false
negatives plus false positives), from highest to lowest.  The complete ranking
is saved as both JSON and CSV in the model result directory.

Usage::

    python -m libkt.analysis.find_wrong_rubric_prediction \
        --config configs/csedm/nonllm/em-approx_human.json \
        --seed 123

    python -m libkt.analysis.find_wrong_rubric_prediction \
        --config configs/codeworkouts19/nonllm/human/em-approx_gemma4-e4b.json \
        --seed 123 --threshold 0.5
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from libkt.config import ExperimentConfig
from libkt.utils.paths import experiment_output_dir

logger = logging.getLogger(__name__)

PREDICTIONS_FILENAME = "predictions.json"
OUTPUT_JSON_FILENAME = "wrong_rubric_predictions.json"
OUTPUT_CSV_FILENAME = "wrong_rubric_predictions.csv"


def _resolve_config_path(path: str | Path) -> Path:
    """Resolve config paths with the same ``src/`` fallback as ``main``."""
    config_path = Path(path)
    if not config_path.exists() and not config_path.is_absolute():
        source_tree_path = Path("src") / config_path
        if source_tree_path.exists():
            config_path = source_tree_path
    return config_path


def _configured_model_names(config: ExperimentConfig) -> list[str]:
    """Return the comma-separated models configured for the experiment."""
    raw_models = config.training.models
    if raw_models is None or not str(raw_models).strip():
        return ["LIBKT"]
    return [name.strip() for name in str(raw_models).split(",") if name.strip()]


def _configure_codeworkout_method(config: ExperimentConfig) -> None:
    """Mirror ``main``'s automatic CodeWorkout LIBKT method selection."""
    candidates = [config.exp_name]
    if config.data.data_path:
        data_path = Path(config.data.data_path)
        candidates.extend([data_path.stem, data_path.parent.name])
    normalized = {
        "".join(
            character
            for character in str(value).lower().replace("_incorub", "")
            if character.isalnum()
        )
        for value in candidates
    }
    if not (
        {"codeworkouts19", "codeworkout", "falconcode", "falconcode62"} & normalized
    ):
        return

    model_names = _configured_model_names(config)
    method = config.training.method.lower()
    if (
        all(name.casefold() in {"libkt", "libkt-noisy"} for name in model_names)
        and not method.startswith("em-approx-v2")
        and method != "llmkt"
    ):
        forward_suffix = "-forward" if "-forward" in method else ""
        config.training.method = f"em-approx-v2{forward_suffix}"


def _result_dir(
    config: ExperimentConfig,
    model_name: str,
    seed: int,
    base_dir: Path,
) -> Path:
    """Construct a result path without creating directories."""
    return experiment_output_dir(model_name, seed, config, base_dir)


def _candidate_result_roots(
    config_path: Path,
    results_dir: str | Path | None = None,
) -> list[Path]:
    """Return likely result roots for root- and ``src``-based execution."""
    if results_dir is not None:
        return [Path(results_dir)]

    candidates = [Path("results"), Path("src/results")]
    for parent in config_path.resolve().parents:
        if parent.name == "configs":
            candidates.append(parent.parent / "results")
            break

    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(candidate)
    return unique


def find_prediction_files(
    config: ExperimentConfig,
    config_path: str | Path,
    seed: int,
    *,
    results_dir: str | Path | None = None,
    result_dir: str | Path | None = None,
) -> list[tuple[str, Path]]:
    """Find model prediction artifacts selected by an experiment config.

    ``result_dir`` is a convenience override for analyzing one already-known
    run directory.  Otherwise all configured model names are considered.
    Missing models are warned about, while an error is raised if no prediction
    artifact can be found at all.
    """
    if result_dir is not None:
        override = Path(result_dir)
        prediction_path = (
            override
            if override.name == PREDICTIONS_FILENAME
            else override / PREDICTIONS_FILENAME
        )
        if not prediction_path.is_file():
            raise FileNotFoundError(f"Predictions not found: {prediction_path}")
        model_names = _configured_model_names(config)
        model_name = (
            model_names[0] if len(model_names) == 1 else prediction_path.parent.name
        )
        return [(model_name, prediction_path)]

    resolved_config_path = _resolve_config_path(config_path)
    roots = _candidate_result_roots(resolved_config_path, results_dir)
    found: list[tuple[str, Path]] = []
    expected: list[Path] = []

    for model_name in _configured_model_names(config):
        model_prediction: Path | None = None
        for root in roots:
            candidate = (
                _result_dir(config, model_name, seed, root) / PREDICTIONS_FILENAME
            )
            expected.append(candidate)
            if candidate.is_file():
                model_prediction = candidate
                break
        if model_prediction is None:
            logger.warning(
                "No %s found for configured model %s (seed %d).",
                PREDICTIONS_FILENAME,
                model_name,
                seed,
            )
        else:
            found.append((model_name, model_prediction))

    if not found:
        checked = "\n  - ".join(str(path) for path in expected)
        raise FileNotFoundError(
            f"Could not find {PREDICTIONS_FILENAME}. Checked:\n  - {checked}"
        )
    return found


def _resolve_dataset_path(data_path: str | Path, config_path: Path) -> Path:
    """Resolve a config's dataset path without requiring a fixed working directory."""
    raw_path = Path(data_path)
    if raw_path.is_file() or raw_path.is_absolute():
        return raw_path

    candidates = [Path("src") / raw_path]
    for parent in config_path.resolve().parents:
        if parent.name == "configs":
            candidates.append(parent.parent / raw_path)
            break
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return raw_path


def load_rubric_metadata(
    config: ExperimentConfig,
    config_path: str | Path,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Load rubric labels and descriptions from the configured dataset.

    CodeWorkout's historical ``semantic_rurbrics`` spelling is supported.  If
    semantic rubrics are present, they are used because the training loader
    replaces testcase rubrics with those semantic criteria.
    """
    if not config.data.data_path:
        return {}

    resolved_config_path = _resolve_config_path(config_path)
    dataset_path = _resolve_dataset_path(config.data.data_path, resolved_config_path)
    if not dataset_path.is_file():
        logger.warning(
            "Dataset not found at %s; ranking will omit rubric descriptions.",
            dataset_path,
        )
        return {}

    with open(dataset_path, encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, Mapping):
        logger.warning(
            "Dataset %s is not a JSON object; rubric metadata is unavailable.",
            dataset_path,
        )
        return {}

    metadata: dict[tuple[str, int], dict[str, Any]] = {}
    questions = payload.get("questions", [])
    if not isinstance(questions, list):
        return metadata

    for question in questions:
        if not isinstance(question, Mapping):
            continue
        question_id = str(question.get("id", ""))
        if not question_id:
            continue

        if "semantic_rurbrics" in question:
            rubrics = question.get("semantic_rurbrics", [])
        elif "semantic_rubrics" in question:
            rubrics = question.get("semantic_rubrics", [])
        else:
            rubrics = question.get("rubrics", [])
        if not isinstance(rubrics, list):
            continue

        for rubric_index, rubric in enumerate(rubrics):
            if not isinstance(rubric, Mapping):
                continue
            solution_index = rubric.get("solution_index", rubric.get("solution"))
            metadata[(question_id, rubric_index)] = {
                "rubric_id": str(rubric.get("id", "")),
                "description": str(rubric.get("description", "")),
                "skill_ids": list(rubric.get("skill_ids", [])),
                "solution_index": solution_index,
                "criterion": rubric.get("criterion"),
                "max_score": rubric.get("max_score"),
            }
    return metadata


def _optional_int(value: Any) -> int | None:
    """Return an integer for integral JSON values, otherwise ``None``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(converted) or not converted.is_integer():
        return None
    return int(converted)


def _binary_truth(value: Any) -> int | None:
    """Normalize a ground-truth score, accepting only binary values."""
    converted = _optional_int(value)
    return converted if converted in {0, 1} else None


def _probability(value: Any) -> float | None:
    """Normalize a finite model probability in the closed unit interval."""
    if value is None or isinstance(value, bool):
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(converted) or not 0.0 <= converted <= 1.0:
        return None
    return converted


def _rubric_group_key(row: Mapping[str, Any]) -> tuple[Any, ...] | None:
    """Build a stable rubric identity across current and baseline schemas."""
    question_id = str(row.get("source_question_id", ""))
    rubric_index = _optional_int(row.get("rubric_index"))
    if question_id and rubric_index is not None:
        return ("question-rubric", question_id, rubric_index)

    rubric_key = str(row.get("rubric_key", "")).strip()
    if rubric_key:
        return ("rubric-key", rubric_key)

    for field in (
        "question_rubric_idx",
        "global_rubric_index",
        "rubric_global_index",
    ):
        global_index = _optional_int(row.get(field))
        if global_index is not None:
            return ("global-rubric", global_index)
    return None


def _first_present(*values: Any) -> Any:
    """Return the first value that is neither ``None`` nor an empty string."""
    for value in values:
        if value is not None and value != "":
            return value
    return None


def _initial_rubric_record(
    row: Mapping[str, Any],
    dataset_metadata: Mapping[tuple[str, int], Mapping[str, Any]],
) -> dict[str, Any]:
    """Create one aggregation record and enrich it with dataset metadata."""
    question_id = str(row.get("source_question_id", ""))
    rubric_index = _optional_int(row.get("rubric_index"))
    metadata = (
        dataset_metadata.get((question_id, rubric_index), {})
        if rubric_index is not None
        else {}
    )
    question_rubric_idx = _first_present(
        row.get("question_rubric_idx"),
        row.get("global_rubric_index"),
        row.get("rubric_global_index"),
    )
    rubric_key = _first_present(
        row.get("rubric_key"),
        (
            f"{question_id}__{rubric_index}"
            if question_id and rubric_index is not None
            else None
        ),
    )

    return {
        "source_question_id": question_id or None,
        "rubric_index": rubric_index,
        "question_rubric_idx": _optional_int(question_rubric_idx),
        "rubric_key": rubric_key,
        "rubric_id": _first_present(row.get("rubric_id"), metadata.get("rubric_id")),
        "description": _first_present(
            row.get("description"), metadata.get("description")
        ),
        "solution_index": _optional_int(
            _first_present(row.get("solution_index"), metadata.get("solution_index"))
        ),
        "criterion": _first_present(row.get("criterion"), metadata.get("criterion")),
        "skill_ids": metadata.get("skill_ids", []),
        "max_score": metadata.get("max_score"),
        "false_negative": 0,
        "false_positive": 0,
        "total_predictions": 0,
    }


def _natural_rubric_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return a deterministic, mostly natural tie-breaking sort key."""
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


def rank_wrong_rubric_predictions(
    rows: Sequence[Mapping[str, Any]],
    *,
    threshold: float = 0.5,
    split: str | None = "test",
    rubric_metadata: Mapping[tuple[str, int], Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Aggregate prediction rows and return a descending rubric ranking.

    A false negative has ``true == 1`` and ``pred_prob < threshold``.  A false
    positive has ``true == 0`` and ``pred_prob >= threshold``.  Every rubric
    with at least one valid row is retained, including rubrics with zero
    mistakes, so the returned list runs from most wrong to least wrong.

    Returns:
        A pair ``(ranked_rubrics, skipped_rows)``.  Rows for other splits do not
        count as skipped; malformed rows in the selected split do.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1; got {threshold}.")

    metadata = rubric_metadata or {}
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    skipped_rows = 0

    for row in rows:
        if not isinstance(row, Mapping):
            skipped_rows += 1
            continue
        if split is not None and row.get("split", split) != split:
            continue

        truth = _binary_truth(row.get("true"))
        pred_prob = _probability(row.get("pred_prob"))
        group_key = _rubric_group_key(row)
        if truth is None or pred_prob is None or group_key is None:
            skipped_rows += 1
            continue

        if group_key not in grouped:
            grouped[group_key] = _initial_rubric_record(row, metadata)
        aggregate = grouped[group_key]
        predicted = int(pred_prob >= threshold)
        aggregate["total_predictions"] += 1
        if truth == 1 and predicted == 0:
            aggregate["false_negative"] += 1
        elif truth == 0 and predicted == 1:
            aggregate["false_positive"] += 1

    ranking = list(grouped.values())
    for aggregate in ranking:
        total_wrong = aggregate["false_negative"] + aggregate["false_positive"]
        aggregate["total_wrong"] = total_wrong
        aggregate["wrong_rate"] = total_wrong / aggregate["total_predictions"]

    ranking.sort(
        key=lambda record: (
            -int(record["total_wrong"]),
            -float(record["wrong_rate"]),
            -int(record["false_negative"]),
            -int(record["false_positive"]),
            _natural_rubric_key(record),
        )
    )
    for rank, aggregate in enumerate(ranking, start=1):
        aggregate["rank"] = rank

    ordered_fields = (
        "rank",
        "source_question_id",
        "rubric_index",
        "question_rubric_idx",
        "rubric_key",
        "rubric_id",
        "description",
        "solution_index",
        "criterion",
        "skill_ids",
        "max_score",
        "false_negative",
        "false_positive",
        "total_wrong",
        "total_predictions",
        "wrong_rate",
    )
    ranking = [
        {field: aggregate.get(field) for field in ordered_fields}
        for aggregate in ranking
    ]
    return ranking, skipped_rows


def load_prediction_rows(path: str | Path) -> list[Mapping[str, Any]]:
    """Load and validate the flat model-prediction list."""
    prediction_path = Path(path)
    with open(prediction_path, encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{prediction_path} must contain a JSON object.")
    rows = payload.get("predictions")
    if not isinstance(rows, list):
        raise ValueError(
            f"{prediction_path} must contain a top-level 'predictions' list."
        )
    return rows


def build_report(
    prediction_path: str | Path,
    *,
    model_name: str,
    threshold: float = 0.5,
    split: str | None = "test",
    rubric_metadata: Mapping[tuple[str, int], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a serializable wrong-prediction report for one model artifact."""
    prediction_path = Path(prediction_path)
    rows = load_prediction_rows(prediction_path)
    ranking, skipped_rows = rank_wrong_rubric_predictions(
        rows,
        threshold=threshold,
        split=split,
        rubric_metadata=rubric_metadata,
    )
    total_predictions = sum(int(row["total_predictions"]) for row in ranking)
    total_false_negative = sum(int(row["false_negative"]) for row in ranking)
    total_false_positive = sum(int(row["false_positive"]) for row in ranking)

    return {
        "model_name": model_name,
        "source_predictions": str(prediction_path),
        "split": split if split is not None else "all",
        "threshold": threshold,
        "total_prediction_rows": total_predictions,
        "skipped_invalid_rows": skipped_rows,
        "total_rubrics": len(ranking),
        "rubrics_with_errors": sum(int(row["total_wrong"] > 0) for row in ranking),
        "total_false_negative": total_false_negative,
        "total_false_positive": total_false_positive,
        "total_wrong": total_false_negative + total_false_positive,
        "ranked_rubrics": ranking,
    }


def _csv_value(value: Any) -> Any:
    """Convert nested metadata to a stable CSV cell."""
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return value


def save_report(
    report: Mapping[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Save a ranking report as JSON and CSV."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    json_path = output_path / OUTPUT_JSON_FILENAME
    csv_path = output_path / OUTPUT_CSV_FILENAME

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    ranking = report.get("ranked_rubrics", [])
    fieldnames = [
        "rank",
        "source_question_id",
        "rubric_index",
        "question_rubric_idx",
        "rubric_key",
        "rubric_id",
        "description",
        "solution_index",
        "criterion",
        "skill_ids",
        "max_score",
        "false_negative",
        "false_positive",
        "total_wrong",
        "total_predictions",
        "wrong_rate",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in ranking if isinstance(ranking, list) else []:
            writer.writerow({field: _csv_value(row.get(field)) for field in fieldnames})
    return json_path, csv_path


def analyze_config(
    config_path: str | Path,
    *,
    seed: int = 42,
    threshold: float = 0.5,
    split: str | None = "test",
    results_dir: str | Path | None = None,
    result_dir: str | Path | None = None,
) -> list[tuple[dict[str, Any], Path, Path]]:
    """Create and save rubric-error rankings for a configured experiment."""
    resolved_config_path = _resolve_config_path(config_path)
    config = ExperimentConfig.from_json(resolved_config_path)
    _configure_codeworkout_method(config)

    prediction_files = find_prediction_files(
        config,
        resolved_config_path,
        seed,
        results_dir=results_dir,
        result_dir=result_dir,
    )
    metadata = load_rubric_metadata(config, resolved_config_path)
    outputs: list[tuple[dict[str, Any], Path, Path]] = []
    for model_name, prediction_path in prediction_files:
        report = build_report(
            prediction_path,
            model_name=model_name,
            threshold=threshold,
            split=split,
            rubric_metadata=metadata,
        )
        json_path, csv_path = save_report(report, prediction_path.parent)
        outputs.append((report, json_path, csv_path))
    return outputs


def _print_summary(report: Mapping[str, Any], *, top_k: int) -> None:
    """Print a compact preview while leaving the complete ranking on disk."""
    print(
        f"\n{report['model_name']}: {report['total_wrong']} wrong predictions "
        f"({report['total_false_negative']} FN, "
        f"{report['total_false_positive']} FP)"
    )
    ranking = report.get("ranked_rubrics", [])
    if not isinstance(ranking, list) or not ranking or top_k == 0:
        return
    shown = ranking if top_k < 0 else ranking[:top_k]
    print("rank\trubric\tFN\tFP\ttotal_wrong\ttotal_predictions\twrong_rate")
    for row in shown:
        rubric_label = row.get("rubric_id") or row.get("rubric_key") or "unknown"
        print(
            f"{row['rank']}\t{rubric_label}\t{row['false_negative']}\t"
            f"{row['false_positive']}\t{row['total_wrong']}\t"
            f"{row['total_predictions']}\t{row['wrong_rate']:.4f}"
        )


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Rank rubrics by false-negative plus false-positive model predictions."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the experiment configuration JSON file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Experiment seed used in the result directory name (default: 42).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for a positive prediction (default: 0.5).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help='Prediction split to analyze; use "all" for every split (default: test).',
    )
    location = parser.add_mutually_exclusive_group()
    location.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Override the base results directory while retaining the standard layout.",
    )
    location.add_argument(
        "--result-dir",
        type=str,
        default=None,
        help="Analyze one explicit result directory containing predictions.json.",
    )
    parser.add_argument(
        "--show-top",
        type=int,
        default=20,
        help=(
            "Number of ranked rubrics to preview; 0 disables the preview (default: 20)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = _build_argument_parser()
    args = parser.parse_args(argv)
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    split = None if args.split.casefold() == "all" else args.split
    outputs = analyze_config(
        args.config,
        seed=args.seed,
        threshold=args.threshold,
        split=split,
        results_dir=args.results_dir,
        result_dir=args.result_dir,
    )
    for report, json_path, csv_path in outputs:
        _print_summary(report, top_k=args.show_top)
        print(f"Saved JSON ranking: {json_path}")
        print(f"Saved CSV ranking:  {csv_path}")


if __name__ == "__main__":
    main()
