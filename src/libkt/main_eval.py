"""Standalone generated-code evaluation for supported programming datasets.

This entry point consumes the ``code_generation_inputs.json`` artifacts written
by a normal LIBKT evaluation.  By default it conditions code generation on
the model's predicted solution and rubric scores.  ``--use-gt-condition``
instead conditions generation on the recorded ground-truth solution and
rubric scores. Predicted-condition artifacts are saved directly in the model
result directory; ground-truth-condition artifacts remain in a dedicated
generation-model subfolder.

When the resolved result folder already contains ``generated_codes.json``, the
saved submissions are evaluated directly and code generation is skipped.
With ``--generate-only``, save generated code and stop before evaluation;
existing generated-code artifacts are left untouched.
Interrupted generation resumes automatically from the per-batch
``code_generation_response_cache.json`` in the generation output directory.

Run it from the workspace root, for example::

    python -m libkt.main_eval --config configs/experiment.json
    python -m libkt.main_eval --config configs/experiment.json \
        --generate-only
    python -m libkt.main_eval --config configs/experiment.json \
        --use-gt-condition
    python -m libkt.main_eval --config configs/experiment.json \
        --recompute-tc
    python -m libkt.main_eval --config configs/experiment.json \
        --recompute_codesim
    python -m libkt.main_eval --config configs/experiment.json \
        --recompute_smt

``--recompute-tc`` reuses the saved generated submissions and updates only
their executable-testcase results and aggregate testcase metrics. Previously
computed model, code-similarity, and semantic-rubric metrics are preserved.
``--recompute_codesim`` reruns only CodeBLEU, JPlag, and CodeBERTScore.
``--recompute_smt`` regrades only semantic rubrics and their aggregate metrics.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import ExperimentConfig
from .evaluation.em_evaluator_code import (
    CODE_GENERATION_INPUTS_FILENAME,
    GENERATED_CODES_FILENAME,
    code_generation_output_dir,
    load_generated_code_submissions,
    load_evaluation_inputs,
)
from .main import (
    _code_language,
    _configure_solution_aware_code_dataset,
    _is_solution_aware_code_dataset,
    _output_model_names,
    _resolve_code_dataset_dir,
    _resolve_config_data_path,
)
from .utils import (
    configure_experiment_devices,
    set_seed,
    setup_logging,
    setup_output_dir,
)

from .utils.timing import ExperimentTimer

logger = logging.getLogger(__name__)

GROUND_TRUTH_OUTPUT_SUFFIX = "_gt-scores"


def _merge_code_generation_metrics(
    output_dir: str | Path,
    generation_output_dir: str | Path,
    code_metrics: dict[str, Any],
) -> Path:
    """Merge model and code metrics in the resolved generation result folder."""
    model_metrics_path = Path(output_dir) / "metrics.json"
    if not model_metrics_path.exists():
        raise FileNotFoundError(
            f"Model metrics were not found at {model_metrics_path}. Run the normal "
            "training/evaluation command before python -m libkt.main_eval."
        )
    with model_metrics_path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)
    if not isinstance(metrics, dict):
        raise ValueError(f"Expected a JSON object in {model_metrics_path}.")
    metrics.update(code_metrics)
    metrics_path = Path(generation_output_dir) / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)
        file.write("\n")
    logger.info("Model and generated-code metrics saved to %s.", metrics_path)
    return metrics_path


def _log_excluded_code_generation_rubrics(
    output_dir: str | Path,
    code_metrics: dict[str, float | int],
) -> None:
    """Report recoverable test-grader failures after an evaluation run."""
    failed_count = int(code_metrics.get("generated_code_failed_rubric_count", 0))
    if failed_count:
        logger.warning(
            "Code-generation evaluation for %s completed with %d rubric "
            "score(s) set to -1 and excluded because test-grading LLM "
            "requests or responses failed.",
            output_dir,
            failed_count,
        )


def use_ground_truth_condition(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return records whose generation condition uses ground-truth values.

    The shared code-generation evaluator reads its condition from the
    ``predicted_solution_index`` and ``predicted_rubric_scores`` fields.  This
    function creates copies of the saved records and replaces only those
    conditioning fields, leaving the original input artifacts untouched.
    """
    conditioned_records: list[dict[str, Any]] = []
    for record_index, record in enumerate(records):
        if "true_solution_index" not in record:
            raise ValueError(
                "Code-generation record "
                f"{record_index} has no 'true_solution_index'."
            )

        ground_truth_rubrics = record.get("ground_truth_rubric_scores")
        if not isinstance(ground_truth_rubrics, Sequence) or isinstance(
            ground_truth_rubrics,
            (str, bytes),
        ):
            raise ValueError(
                "Code-generation record "
                f"{record_index} has no valid 'ground_truth_rubric_scores' list."
            )

        conditioned_rubrics: list[dict[str, Any]] = []
        for rubric_index, rubric in enumerate(ground_truth_rubrics):
            if not isinstance(rubric, Mapping):
                raise ValueError(
                    "Ground-truth rubric "
                    f"{rubric_index} in code-generation record {record_index} "
                    "must be an object."
                )
            if "score" not in rubric:
                raise ValueError(
                    "Ground-truth rubric "
                    f"{rubric_index} in code-generation record {record_index} "
                    "has no 'score'."
                )
            score = float(rubric["score"])
            conditioned_rubrics.append(
                {
                    **rubric,
                    "predicted_probability": score,
                    "predicted_score": int(score >= 0.5),
                }
            )

        conditioned_record = dict(record)
        conditioned_record["predicted_solution_index"] = int(
            record["true_solution_index"]
        )
        conditioned_record["predicted_solution_probability"] = 1.0
        conditioned_record["predicted_rubric_scores"] = conditioned_rubrics
        conditioned_record["generation_condition"] = "ground_truth"
        conditioned_records.append(conditioned_record)

    return conditioned_records


def run_code_generation_evaluation(
    config: ExperimentConfig,
    *,
    use_gt_condition: bool = False,
    recompute_tc: bool = False,
    recompute_codesim: bool = False,
    recompute_smt: bool = False,
    generate_only: bool = False,
    config_path: Path | None = None,
) -> None:
    """Evaluate saved code, generate missing code, or recompute select metrics.

    Test-grading request failures do not stop code generation: affected rubric
    scores are saved as ``-1`` and excluded from semantic metrics.
    ``generate_only`` saves new code without evaluating it or updating metrics.
    """
    recompute_modes = (recompute_tc, recompute_codesim, recompute_smt)
    if sum(recompute_modes) > 1:
        raise ValueError(
            "Use only one recomputation mode at a time: --recompute-tc, "
            "--recompute_codesim, or --recompute_smt."
        )
    recompute = any(recompute_modes)
    if generate_only and recompute:
        raise ValueError("--generate-only cannot be combined with recomputation modes.")

    # Resolve this at call time so callers and tests can replace the shared
    # evaluator without having to patch an import-time alias in this module.
    if recompute_tc:
        from .evaluation.em_evaluator_code import recompute_testcase_metrics
    elif recompute_codesim:
        from .evaluation.em_evaluator_code import recompute_code_similarity_metrics
    elif recompute_smt:
        from .evaluation.em_evaluator_code import recompute_semantic_metrics
    else:
        from .evaluation.em_evaluator_code import (
            evaluate as evaluate_code_generation,
            evaluate_generated_code,
        )

    configure_experiment_devices(config)
    _resolve_config_data_path(config, config_path)
    _configure_solution_aware_code_dataset(config)
    if not _is_solution_aware_code_dataset(config):
        raise ValueError(
            "Code generation is supported only for CodeWorkoutS19 and FalconCode62."
        )
    if not config.data.data_path:
        raise ValueError("config.data.data_path is required for code generation.")

    set_seed(config.training.seed)
    model_names = _output_model_names(config)
    output_dirs = setup_output_dir(model_names, config.training.seed, config)
    output_dir_suffix = GROUND_TRUTH_OUTPUT_SUFFIX if use_gt_condition else ""
    if recompute:
        ready_output_dirs = [
            output_dir
            for output_dir in output_dirs
            if (
                code_generation_output_dir(
                    output_dir,
                    config.generation_llm,
                    suffix=output_dir_suffix,
                )
                / GENERATED_CODES_FILENAME
            ).exists()
        ]
        expected_paths = [
            code_generation_output_dir(
                output_dir,
                config.generation_llm,
                suffix=output_dir_suffix,
            )
            / GENERATED_CODES_FILENAME
            for output_dir in output_dirs
        ]
    else:
        ready_output_dirs = [
            output_dir
            for output_dir in output_dirs
            if (
                code_generation_output_dir(
                    output_dir,
                    config.generation_llm,
                    suffix=output_dir_suffix,
                )
                / GENERATED_CODES_FILENAME
            ).exists()
            or (output_dir / CODE_GENERATION_INPUTS_FILENAME).exists()
        ]
        expected_paths = [
            (
                code_generation_output_dir(
                    output_dir,
                    config.generation_llm,
                    suffix=output_dir_suffix,
                )
                / GENERATED_CODES_FILENAME,
                output_dir / CODE_GENERATION_INPUTS_FILENAME,
            )
            for output_dir in output_dirs
        ]
    if not ready_output_dirs:
        expected = ", ".join(
            (str(path) if not isinstance(path, tuple) else f"{path[0]} or {path[1]}")
            for path in expected_paths
        )
        if recompute:
            recompute_option = next(
                option
                for enabled, option in zip(
                    recompute_modes,
                    ("--recompute-tc", "--recompute_codesim", "--recompute_smt"),
                )
                if enabled
            )
            raise FileNotFoundError(
                "No generated-code results were found. Run code generation "
                f"before using {recompute_option}. Expected one of: {expected}"
            )
        raise FileNotFoundError(
            "No generated code or code-generation inputs were found. Run the "
            f"normal training/evaluation command first. Expected one of: {expected}"
        )

    dataset_dir = (
        _resolve_code_dataset_dir(config, template_dirname="answer_template")
        if generate_only
        else _resolve_code_dataset_dir(config)
    )
    language = _code_language(config)
    language_name = language.title()
    question_template_dir = dataset_dir / "question_template"
    if (
        not (generate_only or recompute_codesim or recompute_smt)
        and not question_template_dir.is_dir()
    ):
        raise FileNotFoundError(
            f"Hidden {language_name} question templates were not found at "
            f"{question_template_dir}."
        )
    answer_template_dir = dataset_dir / "answer_template"
    needs_generation = not recompute and any(
        not (
            code_generation_output_dir(
                output_dir,
                config.generation_llm,
                suffix=output_dir_suffix,
            )
            / GENERATED_CODES_FILENAME
        ).is_file()
        for output_dir in ready_output_dirs
    )
    if needs_generation and not answer_template_dir.is_dir():
        raise FileNotFoundError(
            f"Student-visible {language_name} answer templates were not found at "
            f"{answer_template_dir}."
        )
    testcase_dir = dataset_dir / "testcases"

    for output_dir in ready_output_dirs:
        generation_output_dir = code_generation_output_dir(
            output_dir,
            config.generation_llm,
            suffix=output_dir_suffix,
        )
        timer = ExperimentTimer(generation_output_dir, config.training.device)
        with timer.measure("code_generation_testing"):
            if recompute_tc:
                recompute_kwargs: dict[str, Any] = {
                    "output_dir": generation_output_dir,
                    "template_dir": question_template_dir,
                }
                if language == "python":
                    recompute_kwargs.update(
                        testcase_dir=testcase_dir,
                        language=language,
                    )
                recompute_testcase_metrics(**recompute_kwargs)
                continue
            if recompute_codesim:
                recompute_code_similarity_metrics(
                    output_dir=generation_output_dir,
                    language=language,
                )
                continue
            if recompute_smt:
                semantic_metrics = recompute_semantic_metrics(
                    output_dir=generation_output_dir,
                    test_grading_llm_config=config.test_grading_llm,
                    language=language,
                )
                _log_excluded_code_generation_rubrics(
                    generation_output_dir,
                    semantic_metrics,
                )
                continue

            generated_codes_path = generation_output_dir / GENERATED_CODES_FILENAME
            if generated_codes_path.is_file():
                if generate_only:
                    logger.info(
                        "Generated submissions already exist at %s; nothing to generate.",
                        generated_codes_path,
                    )
                    continue
                logger.info(
                    "Reusing generated submissions from %s; skipping code generation.",
                    generated_codes_path,
                )
                records = load_generated_code_submissions(generation_output_dir)
                code_metrics = evaluate_generated_code(
                    records,
                    test_grading_llm_config=config.test_grading_llm,
                    output_dir=generation_output_dir,
                    template_dir=question_template_dir,
                    testcase_dir=testcase_dir,
                    generation_llm_model=config.generation_llm.model_name,
                    language=language,
                )
                _log_excluded_code_generation_rubrics(
                    generation_output_dir,
                    code_metrics,
                )
                _merge_code_generation_metrics(
                    output_dir,
                    generation_output_dir,
                    code_metrics,
                )
                continue

            records = load_evaluation_inputs(output_dir)
            if use_gt_condition:
                records = use_ground_truth_condition(records)

            evaluation_kwargs: dict[str, Any] = dict(
                generation_llm_config=config.generation_llm,
                test_grading_llm_config=config.test_grading_llm,
                output_dir=output_dir,
                template_dir=question_template_dir,
                answer_template_dir=answer_template_dir,
                output_dir_suffix=output_dir_suffix,
            )
            if generate_only:
                evaluation_kwargs["generate_only"] = True
            if language == "python":
                evaluation_kwargs.update(testcase_dir=testcase_dir, language=language)
            code_metrics = evaluate_code_generation(
                records,
                **evaluation_kwargs,
            )
            if generate_only:
                continue
            _log_excluded_code_generation_rubrics(generation_output_dir, code_metrics)
            _merge_code_generation_metrics(
                output_dir,
                generation_output_dir,
                code_metrics,
            )

    condition_name = "ground truth" if use_gt_condition else "predicted"
    if generate_only:
        action = "Code generation"
    elif recompute_tc:
        action = "Testcase recomputation"
    elif recompute_codesim:
        action = "Code-similarity recomputation"
    elif recompute_smt:
        action = "Semantic-rubric recomputation"
    else:
        action = "Code-generation evaluation"
    logger.info("%s complete (%s condition).", action, condition_name)


def _resolve_config_path(config_path: str) -> Path:
    """Resolve config paths the same way as :mod:`libkt.main`."""
    resolved_path = Path(config_path)
    if not resolved_path.exists():
        alternate_path = Path("src") / resolved_path
        if alternate_path.exists():
            resolved_path = alternate_path
    return resolved_path


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate generated CodeWorkoutS19 or FalconCode62 submissions."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a JSON experiment configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--use-gt-condition",
        action="store_true",
        help=(
            "Condition code generation on the ground-truth solution and rubric "
            "scores instead of the model predictions."
        ),
    )
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Save generated code without running tests, grading, or metrics.",
    )
    parser.add_argument(
        "--recompute-tc",
        action="store_true",
        help=(
            "Recompile saved generated submissions and recompute only testcase "
            "metrics, preserving all other existing metrics."
        ),
    )
    parser.add_argument(
        "--recompute_codesim",
        action="store_true",
        help=(
            "Recompute only CodeBLEU, JPlag, and CodeBERTScore from saved "
            "generated submissions, preserving all other existing results."
        ),
    )
    parser.add_argument(
        "--recompute_smt",
        action="store_true",
        help=(
            "Regrade saved generated submissions and recompute only semantic-"
            "rubric metrics, preserving all other existing results."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point for independent code-generation evaluation."""
    args = _build_argument_parser().parse_args(argv)
    setup_logging()

    if args.config:
        config_path = _resolve_config_path(args.config)
        config = ExperimentConfig.from_json(config_path)
    else:
        config_path = None
        config = ExperimentConfig(exp_name="default")

    config.training.seed = args.seed
    configure_experiment_devices(config, auto_device=True)
    logger.info("Using device: %s", config.training.device)
    run_code_generation_evaluation(
        config,
        use_gt_condition=args.use_gt_condition,
        recompute_tc=args.recompute_tc,
        recompute_codesim=args.recompute_codesim,
        recompute_smt=args.recompute_smt,
        generate_only=args.generate_only,
        config_path=config_path,
    )


if __name__ == "__main__":
    main()
