"""Generate and evaluate Java or Python programming submissions.

The inputs to :func:`evaluate` are produced by the model evaluators after
their autoregressive passes. Each input contains the predicted student skill state,
solution choice, and semantic-rubric probabilities for one observed question.
The generation LLM first turns that state into a plausible student submission.
It is then unloaded before the separately configured test-grading LLM is
loaded to grade the generated code with the semantic rubric. CodeBLEU includes
every generated submission, even when its solution is wrong. Test-grading
failures are recorded as rubric score ``-1`` and excluded from semantic
metrics without stopping the rest of the evaluation.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from ..llm.grading import OpenAIResponsesClient as _OpenAIResponsesClient
from ..llm.grading import batched_llm_call as _batched_llm_call
from ..llm.grading import build_grading_prompt as _build_shared_grading_prompt
from ..llm.grading import build_llm_client as _build_shared_llm_client
from ..llm.grading import close_llm_client as _close_llm_client
from ..llm.grading import llm_call_config as _llm_call_config
from ..llm.grading import llm_model_name as _llm_model_name
from ..llm.grading import normalize_code_language as _normalize_code_language
from ..llm.grading import (
    parse_grading_json,
)
from ..llm.grading import supports_generation as _supports_generation
from ..llm.usage import (
    configure_token_usage_logging,
    response_token_usage,
    submission_token_usage,
)
from ..utils.java_grading_engine import JavaGradingEngine
from ..utils.python_grading_engine import PythonGradingEngine, simple_clean
from .generation_cache import generate_with_cache, write_json_atomically
from .metrics import compute_metrics

logger = logging.getLogger(__name__)

CODE_GENERATION_INPUTS_FILENAME = "code_generation_inputs.json"
GENERATED_CODES_FILENAME = "generated_codes.json"
FAILED_RUBRIC_SCORE = -1
LLM_QMATRIX_MIN_OCCURRENCES = 10
LLM_QMATRIX_MIN_WRONG_RATE = 0.40
LLM_QMATRIX_PREDICTION_THRESHOLD = 0.50
LLM_QMATRIX_UPDATES_DIRNAME = "qmatrix_updates"

GENERATION_PROMPT = """You are simulating the {language_name} code submission that a particular student would write.

Base your simulation entirely on the provided student skill state and rubric scores. The generated code must faithfully represent their solution approach. Ensure the submission successfully meets the criteria for high scores, while deliberately introducing realistic logical errors for criteria with low scores.

The student was given the answer template below. Simulate what the student would submit after editing that template. Preserve its required method declarations and any surrounding starter code. Replace placeholder comments with the student's implementation.

Question:
{question}

Answer template:
```
{answer_template}
```

Student skill state:
{skill_state}

Rubric scores:
{predicted_rubrics}

Return only the {language_name} submission. Do not include any explanations, comments, or extra text.
"""


def _format_skill_state(skills: Sequence[Mapping[str, Any]]) -> str:
    if not skills:
        return "No question-specific skill state is available."
    lines = []
    for skill in skills:
        description = str(skill.get("description", "")).strip()
        suffix = f" — {description}" if description else ""
        lines.append(
            "- {name} (skill {skill_id}): mastery probability "
            "{probability:.6f}{suffix}".format(
                name=skill.get("name", "Unnamed skill"),
                skill_id=skill.get("skill_id", "?"),
                probability=float(skill.get("mastery_probability", 0.0)),
                suffix=suffix,
            )
        )
    return "\n".join(lines)


def _format_predicted_rubrics(rubrics: Sequence[Mapping[str, Any]]) -> str:
    if not rubrics:
        return "No semantic criteria were found for the predicted solution."
    return "\n".join(
        (
            f"- {rubric.get('description', '')}: "
            f"{'PASS' if int(rubric.get('predicted_score', 0)) == 1 else 'FAIL'}"
        )
        for rubric in rubrics
    )


def build_generation_prompt(
    record: Mapping[str, Any],
    answer_template: str | None = None,
    language: str | None = None,
) -> str:
    """Build the skill/rubric-conditioned generation prompt."""
    if answer_template is None:
        answer_template = str(record.get("answer_template", ""))
    normalized_language = _normalize_code_language(
        language or str(record.get("code_language", "java"))
    )
    return GENERATION_PROMPT.format(
        language_name="Python" if normalized_language == "python" else "Java",
        question=str(record.get("question", "")),
        answer_template=answer_template,
        skill_state=_format_skill_state(record.get("student_skill_state", [])),
        predicted_rubrics=_format_predicted_rubrics(
            record.get("predicted_rubric_scores", [])
        ),
    )


def build_grading_prompt(
    record: Mapping[str, Any],
    generated_code: str,
    compiler_response: str,
    language: str | None = None,
) -> str:
    """Build a language-aware semantic code-grading prompt."""
    normalized_language = _normalize_code_language(
        language or str(record.get("code_language", "java"))
    )
    return _build_shared_grading_prompt(
        question=str(record.get("question", "")),
        semantic_rubrics=record.get("semantic_rubrics", []),
        code_submission=generated_code,
        compiler_response=compiler_response,
        language=normalized_language,
    )


def save_evaluation_inputs(
    records: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
) -> Path:
    """Save the model predictions needed by the independent code-gen run."""
    output_path = Path(output_dir) / CODE_GENERATION_INPUTS_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "status": "ready",
                "submissions": [dict(record) for record in records],
            },
            file,
            indent=2,
            ensure_ascii=False,
        )
        file.write("\n")
    logger.info("Code-generation evaluation inputs saved to %s.", output_path)
    return output_path


def build_validation_correlation_report(
    evaluator: Any,
    validation_loader: torch.utils.data.DataLoader,
    *,
    min_occurrences: int = LLM_QMATRIX_MIN_OCCURRENCES,
    min_wrong_rate: float = LLM_QMATRIX_MIN_WRONG_RATE,
    prediction_threshold: float = LLM_QMATRIX_PREDICTION_THRESHOLD,
) -> dict[str, Any]:
    """Compute correlations for validation rubrics that need retagging.

    Eligibility is applied *before* correlation computation: a rubric must
    occur at least ``min_occurrences`` times and have a wrong-prediction rate
    strictly greater than ``min_wrong_rate``.
    """
    if min_occurrences < 0:
        raise ValueError("min_occurrences must be non-negative.")
    if not 0.0 <= min_wrong_rate <= 1.0:
        raise ValueError("min_wrong_rate must be between 0 and 1.")
    if not 0.0 <= prediction_threshold <= 1.0:
        raise ValueError("prediction_threshold must be between 0 and 1.")

    source_dataset = evaluator._source_dataset(validation_loader)
    if source_dataset is None:
        raise ValueError(
            "Validation Q-matrix updates require a LIBKTDataset-backed loader."
        )
    predictions = {
        "students": list(evaluator.student_predictions.values()),
        "skills": evaluator._skill_metadata(source_dataset),
        "rubrics": evaluator._rubric_metadata(source_dataset),
    }

    # Import lazily so normal code-generation evaluation does not eagerly load
    # matplotlib/numpy solely because this module also owns the update pipeline.
    from ..analysis.compute_skill_rubric_correlation import (
        build_skill_metadata,
        compute_correlations,
        rank_wrong_rubrics,
    )

    all_wrong = rank_wrong_rubrics(
        predictions,
        threshold=prediction_threshold,
        split=None,
        top_k=-1,
        min_total_pred=0,
    )
    enough_occurrences = [
        rubric
        for rubric in all_wrong
        if int(rubric["total_predictions"]) >= min_occurrences
    ]
    selected = [
        rubric
        for rubric in enough_occurrences
        if float(rubric["wrong_rate"]) > min_wrong_rate
    ]
    for rank, rubric in enumerate(selected, start=1):
        rubric["rank"] = rank
    skills = build_skill_metadata(predictions)
    correlated = compute_correlations(
        predictions,
        selected,
        skills,
        split=None,
    )
    return {
        "split": "validation",
        "prediction_threshold": prediction_threshold,
        "correlation_method": "pearson",
        "min_occurrences": min_occurrences,
        "min_wrong_rate_exclusive": min_wrong_rate,
        "num_skills": len(skills),
        "rubrics_with_wrong_predictions": len(all_wrong),
        "rubrics_meeting_min_occurrences": len(enough_occurrences),
        "analyzed_rubrics": len(correlated),
        "rubrics": correlated,
    }


def _create_qmatrix_revision_client(config: Any) -> Any:
    """Create the configured construction LLM for one revision pass."""
    llm_config = config.construction_llm
    if llm_config.llm_base_url:
        from ..llm import VLLMClient

        return VLLMClient(llm_config)

    from ..llm import VLLMOfflineClient

    return VLLMOfflineClient(llm_config)


def update_qmatrix_from_validation(
    config: Any,
    model: Any,
    evaluator: Any,
    validation_loader: torch.utils.data.DataLoader,
    *,
    epoch: int,
    output_dir: str | Path,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """Revise and install the Q-matrix after one validation evaluation."""
    from ..model.dbn import normalize_qmatrix_update_mode

    mode = normalize_qmatrix_update_mode(config.training.update_qmatrix)
    if mode != "llm":
        return {
            "mode": mode,
            "epoch": int(epoch),
            "eligible_rubrics": 0,
            "changed_entries": 0,
            "changed_rows": 0,
        }

    report = build_validation_correlation_report(evaluator, validation_loader)
    before = model.qmatrix.detach().cpu().clone()
    report["epoch"] = int(epoch)
    report["qmatrix_before"] = before.tolist()

    source_dataset = evaluator._source_dataset(validation_loader)
    if source_dataset is None:  # guarded by build_validation_correlation_report
        raise ValueError("Could not resolve the validation source dataset.")
    dataset = source_dataset.dataset
    update_root = Path(output_dir) / LLM_QMATRIX_UPDATES_DIRNAME
    epoch_dir = update_root / f"epoch_{int(epoch):04d}"
    epoch_dir.mkdir(parents=True, exist_ok=True)

    owned_client = llm_client is None
    revised = before
    if report["rubrics"]:
        from ..prerequisites import QMatrixConstructor

        constructor = QMatrixConstructor(
            config=config.qmatrix,
            llm_config=config.construction_llm,
            dataset=dataset,
            dataset_dir=epoch_dir,
            device=model.device,
        )
        client = (
            llm_client
            if llm_client is not None
            else _create_qmatrix_revision_client(config)
        )
        configure_token_usage_logging(client, epoch_dir, phase="construction")
        try:
            revised = (
                constructor.revise_from_correlations(
                    before.to(model.device),
                    report["rubrics"],
                    client,
                )
                .detach()
                .cpu()
            )
        finally:
            if owned_client:
                close = getattr(client, "close", None)
                if callable(close):
                    close()
        model.update_qmatrix_from_llm(revised)
    else:
        logger.info(
            "Epoch %d validation found no rubrics eligible for an LLM "
            "Q-matrix update.",
            epoch,
        )

    after = model.qmatrix.detach().cpu().clone()
    changed = before.ne(after)
    stats = {
        "mode": mode,
        "epoch": int(epoch),
        "eligible_rubrics": len(report["rubrics"]),
        "changed_entries": int(changed.sum().item()),
        "changed_rows": int(changed.any(dim=1).sum().item()),
    }
    report["qmatrix_after"] = after.tolist()
    report["update_stats"] = stats
    report_path = epoch_dir / "skill_rubric_correlations.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    stats["report_path"] = str(report_path)
    logger.info(
        "Epoch %d LLM Q-matrix update: %d eligible rubrics, %d changed "
        "entries across %d rows. Report: %s",
        epoch,
        stats["eligible_rubrics"],
        stats["changed_entries"],
        stats["changed_rows"],
        report_path,
    )
    return stats


def load_evaluation_inputs(output_dir: str | Path) -> list[dict[str, Any]]:
    """Load inputs produced by the normal CodeWorkout evaluation command."""
    input_path = Path(output_dir) / CODE_GENERATION_INPUTS_FILENAME
    if not input_path.exists():
        raise FileNotFoundError(
            f"Code-generation inputs were not found at {input_path}. Run the "
            "normal training/evaluation command before python -m libkt.main_eval."
        )
    with input_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    submissions = payload.get("submissions") if isinstance(payload, dict) else None
    if not isinstance(submissions, list):
        raise ValueError(
            f"Invalid code-generation input payload in {input_path}: expected "
            "a 'submissions' list."
        )
    if not all(isinstance(record, dict) for record in submissions):
        raise ValueError(
            f"Invalid code-generation input payload in {input_path}: every "
            "submission must be an object."
        )
    return submissions


def _strip_code_fence(text: str) -> str:
    """Extract code from a fenced response while preserving unfenced output."""
    stripped = str(text).strip()
    matches = list(
        re.finditer(
            r"```(?:java|python3?|py)?\s*(.*?)```",
            stripped,
            flags=re.IGNORECASE | re.DOTALL,
        )
    )
    return (matches[0].group(1) if matches else stripped).strip()


def _resolve_code_language(
    template_dir: str | Path,
    language: str | None = None,
) -> str:
    """Resolve an explicit language or infer it from hidden template files."""
    if language is not None:
        return _normalize_code_language(language)
    directory = Path(template_dir)
    has_python = any(directory.glob("*.py"))
    has_java = any(directory.glob("*.java"))
    if has_python and not has_java:
        return "python"
    return "java"


def _generation_llm_directory_name(generation_llm_config: Any) -> str:
    """Return a safe result-directory name for the generation model."""
    model_name = _llm_model_name(generation_llm_config)
    if model_name is None:
        raise ValueError(
            "generation_llm.model_name is required for generated-code evaluation."
        )
    leaf_name = re.split(r"[/\\]+", model_name.rstrip("/\\"))[-1]
    directory_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", leaf_name)
    directory_name = directory_name.strip(" .").lower()
    if not directory_name or directory_name in {".", ".."}:
        raise ValueError(
            f"generation_llm.model_name={model_name!r} has no usable model name."
        )
    return directory_name


def code_generation_output_dir(
    output_dir: str | Path,
    generation_llm_config: Any,
    *,
    suffix: str = "",
) -> Path:
    """Resolve where generated-code artifacts are stored.

    The normal predicted-condition run shares the model result directory,
    whose level-3 tag already identifies the generation LLM. Suffixed runs
    such as ground-truth conditioning retain a dedicated subfolder.
    """
    if not suffix:
        return Path(output_dir)
    directory_name = _generation_llm_directory_name(generation_llm_config)
    return Path(output_dir) / f"{directory_name}{suffix}"


def _build_llm_client(llm_config: Any, *, purpose: str) -> Any:
    """Compatibility wrapper around the shared grading-client factory."""
    return _build_shared_llm_client(
        llm_config,
        purpose=purpose,
        openai_client_class=_OpenAIResponsesClient,
    )


def _compute_codebleu(
    references: list[str],
    predictions: list[str],
    *,
    language: str = "java",
) -> float:
    """Compute corpus CodeBLEU with the maintained ``codebleu`` package."""
    if not references:
        return 0.0
    try:
        from codebleu import calc_codebleu
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Generated-code evaluation requires the 'codebleu' package. "
            "Install the project dependencies before evaluation."
        ) from exc

    result = calc_codebleu(
        references,
        predictions,
        lang=_normalize_code_language(language),
    )
    if not isinstance(result, Mapping) or "codebleu" not in result:
        raise ValueError("calc_codebleu did not return a 'codebleu' score.")
    return float(result["codebleu"])


def _resolve_jplag_jar(jplag_jar: str | Path | None = None) -> Path:
    """Find a runnable JPlag CLI JAR from config, environment, or the repo."""
    configured_path = jplag_jar or os.environ.get("JPLAG_JAR")
    if configured_path:
        resolved = Path(configured_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"JPlag JAR was not found at {resolved}.")
        return resolved

    project_root = Path(__file__).resolve().parents[3]
    direct_candidates = [
        project_root / "JPlag" / "jplag.jar",
        project_root / "JPlag" / "cli" / "target" / "jplag.jar",
    ]
    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate

    built_jars = sorted(
        (project_root / "JPlag" / "cli" / "target").glob(
            "jplag-*-jar-with-dependencies.jar"
        )
    )
    if built_jars:
        return built_jars[-1]

    raise FileNotFoundError(
        "JPlagSim requires a JPlag CLI JAR. Build the bundled JPlag project "
        "with 'mvn clean package assembly:single', or set JPLAG_JAR to a "
        "released jplag-*-jar-with-dependencies.jar."
    )


def _jplag_submission_source(code: str, language: str = "java") -> str:
    """Return a complete source file for JPlag comparison."""
    if _normalize_code_language(language) == "python":
        return code
    if re.search(
        r"(?m)^\s*(?:public\s+)?(?:class|interface|enum|record)\s+\w+",
        code,
    ):
        return code
    return f"public class Submission {{\n{code}\n}}\n"


def _jplag_submission_name(raw_name: str) -> str:
    return str(raw_name).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _compute_jplag_similarity(
    references: list[str],
    predictions: list[str],
    *,
    output_dir: str | Path,
    jplag_jar: str | Path | None = None,
    language: str = "java",
) -> tuple[float, list[float]]:
    """Run JPlag once and return mean matched-pair average similarity."""
    if len(references) != len(predictions):
        raise ValueError("JPlag references and predictions must have equal lengths.")
    if not references:
        return 0.0, []

    normalized_language = _normalize_code_language(language)
    jplag_language = "python3" if normalized_language == "python" else "java"
    source_filename = (
        "submission.py" if normalized_language == "python" else "Submission.java"
    )
    resolved_jar = _resolve_jplag_jar(jplag_jar)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="jplag_generated_code_",
        dir=output_dir,
    ) as temporary_directory:
        temporary_path = Path(temporary_directory)
        generated_root = temporary_path / "generated"
        reference_root = temporary_path / "reference"
        generated_root.mkdir()
        reference_root.mkdir()

        expected_pairs: dict[frozenset[str], int] = {}
        for index, (reference, prediction) in enumerate(zip(references, predictions)):
            generated_name = f"pair_{index:08d}_generated"
            reference_name = f"pair_{index:08d}_reference"
            generated_directory = generated_root / generated_name
            reference_directory = reference_root / reference_name
            generated_directory.mkdir()
            reference_directory.mkdir()
            (generated_directory / source_filename).write_text(
                _jplag_submission_source(prediction, normalized_language),
                encoding="utf-8",
            )
            (reference_directory / source_filename).write_text(
                _jplag_submission_source(reference, normalized_language),
                encoding="utf-8",
            )
            expected_pairs[frozenset((generated_name, reference_name))] = index

        result_path = temporary_path / "jplag_result.jplag"
        command = [
            os.environ.get("JAVA_BIN", "java"),
            "-jar",
            str(resolved_jar),
            "--mode",
            "RUN",
            "--language",
            jplag_language,
            "--new",
            str(generated_root),
            "--old",
            str(reference_root),
            "--similarity-threshold",
            "0.0",
            "--shown-comparisons",
            "-1",
            "--csv-export",
            "--cluster-skip",
            "--overwrite",
            "--result-file",
            str(result_path),
        ]
        logger.info("Running JPlagSim with command: %s", " ".join(command))
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            details = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(
                f"JPlag exited with code {completed.returncode}: {details[-4000:]}"
            )

        csv_path = result_path.with_suffix("") / "results.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"JPlag completed but did not create its CSV export at {csv_path}."
            )

        similarities = [0.0] * len(references)
        matched_indices: set[int] = set()
        with csv_path.open(newline="", encoding="utf-8") as csv_file:
            for row in csv.DictReader(csv_file):
                pair = frozenset(
                    (
                        _jplag_submission_name(row.get("submissionName1", "")),
                        _jplag_submission_name(row.get("submissionName2", "")),
                    )
                )
                index = expected_pairs.get(pair)
                if index is None:
                    continue
                similarities[index] = float(row["averageSimilarity"])
                matched_indices.add(index)

        missing_count = len(references) - len(matched_indices)
        if missing_count:
            logger.warning(
                "JPlag omitted %d generated/reference pairs; assigning similarity 0.",
                missing_count,
            )
        return float(sum(similarities) / len(similarities)), similarities


def _score_values(values: Any, expected_count: int) -> list[float]:
    """Convert a CodeBERTScore tensor or sequence to plain float values."""
    detach = getattr(values, "detach", None)
    if callable(detach):
        values = detach()
    cpu = getattr(values, "cpu", None)
    if callable(cpu):
        values = cpu()
    tolist = getattr(values, "tolist", None)
    if callable(tolist):
        values = tolist()
    normalized = [float(value) for value in values]
    if len(normalized) != expected_count:
        raise ValueError(
            "CodeBERTScore returned "
            f"{len(normalized)} scores for {expected_count} submissions."
        )
    return normalized


def _compute_codebert_score(
    references: list[str],
    predictions: list[str],
    *,
    sources: list[str],
    language: str = "java",
) -> tuple[float, list[dict[str, float]]]:
    """Return mean CodeBERTScore F1 and per-submission components."""
    if not references:
        return 0.0, []
    if not (len(references) == len(predictions) == len(sources)):
        raise ValueError(
            "CodeBERTScore references, predictions, and sources must have "
            "equal lengths."
        )
    try:
        import code_bert_score
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Generated-code evaluation requires the 'code-bert-score' package."
        ) from exc

    metric_references = [
        reference if reference.strip() else "[empty]" for reference in references
    ]
    metric_predictions = [
        prediction if prediction.strip() else "[empty]" for prediction in predictions
    ]
    try:
        precision, recall, f1, f3 = code_bert_score.score(
            cands=metric_predictions,
            refs=metric_references,
            sources=sources,
            lang=_normalize_code_language(language),
            batch_size=16,
        )
    finally:
        # CodeBERTScore loads a separate encoder model. Release its accelerator
        # cache once all pair scores are materialized.
        from ..utils import torch_gc

        torch_gc()
    score_components = [
        _score_values(component, len(references))
        for component in (precision, recall, f1, f3)
    ]
    per_submission = [
        {
            "precision": score_components[0][index],
            "recall": score_components[1][index],
            "f1": score_components[2][index],
            "f3": score_components[3][index],
        }
        for index in range(len(references))
    ]
    return float(sum(score_components[2]) / len(references)), per_submission


def _compile_submission(
    record: Mapping[str, Any],
    generated_code: str,
    template_dir: str | Path,
    testcase_dir: str | Path | None = None,
    *,
    language: str = "java",
) -> dict[str, Any]:
    """Compile/run one generated submission with any available testcases."""
    normalized_language = _normalize_code_language(language)
    question_id = str(record.get("source_question_id", ""))
    if not question_id:
        raise ValueError("A generated-code record is missing source_question_id.")
    extension = ".py" if normalized_language == "python" else ".java"
    template_path = Path(template_dir) / f"{question_id}{extension}"
    if not template_path.exists():
        raise FileNotFoundError(
            f"{normalized_language.title()} question template was not found at "
            f"{template_path}."
        )
    if testcase_dir is None:
        testcase_dir = Path(template_dir).parent / "testcases"
    testcase_path = Path(testcase_dir) / f"{question_id}.json"
    if testcase_path.exists():
        with testcase_path.open("r", encoding="utf-8") as file:
            testcases = json.load(file)
        if not isinstance(testcases, list):
            raise ValueError(
                f"Invalid testcase payload in {testcase_path}: expected a list."
            )
    else:
        testcases = []
    engine_class = (
        PythonGradingEngine if normalized_language == "python" else JavaGradingEngine
    )
    engine = engine_class(
        template_path.read_text(encoding="utf-8"),
        testcases,
        question_id=question_id,
    )
    return engine.evaluate(generated_code)


def _load_answer_template(
    record: Mapping[str, Any],
    answer_template_dir: str | Path,
    *,
    language: str = "java",
) -> str:
    """Read the starter code shown to the student for one question."""
    normalized_language = _normalize_code_language(language)
    question_id = str(record.get("source_question_id", ""))
    if not question_id:
        raise ValueError("A generated-code record is missing source_question_id.")
    extension = ".py" if normalized_language == "python" else ".java"
    template_path = Path(answer_template_dir) / f"{question_id}{extension}"
    if not template_path.exists():
        raise FileNotFoundError(
            f"Student-visible {normalized_language.title()} answer template was not "
            f"found at {template_path}."
        )
    return template_path.read_text(encoding="utf-8")


def _format_compiler_response(
    result: Mapping[str, Any],
    *,
    language: str = "java",
) -> str:
    """Format Java compiler or Python interpreter output for semantic grading."""
    normalized_language = _normalize_code_language(language)
    if normalized_language == "python":
        stdout = str(result.get("stdout", "")).strip()
        stderr = str(result.get("stderr", "")).strip()
        lines = [
            f"Python grader exit code: {int(result.get('returncode', -1))}",
            "Interpreter stdout:",
            stdout or "(empty)",
            "Interpreter stderr:",
            stderr or "(empty)",
        ]
        if bool(result.get("timed_out", False)):
            lines.append("Execution timed out.")
        return "\n".join(lines)

    compile_stdout = str(result.get("compile_stdout", "")).strip()
    compile_stderr = str(result.get("compile_stderr", "")).strip()
    lines = [
        f"javac exit code: {int(result.get('compile_returncode', -1))}",
        "Compiler stdout:",
        compile_stdout or "(empty)",
        "Compiler stderr:",
        compile_stderr or "(empty)",
    ]
    if bool(result.get("timed_out", False)):
        lines.append("Compilation or execution timed out.")
    return "\n".join(lines)


def _criterion_number(value: Any) -> int | None:
    match = re.fullmatch(
        r"criterion[\s_-]*(\d+)(?:\s*:.*)?",
        str(value).casefold().strip(),
    )
    return int(match.group(1)) if match is not None else None


def _criterion_score(
    scores: Mapping[str, Any],
    criterion: str,
    *,
    missing_score: int = 0,
) -> int:
    if criterion in scores:
        raw_value = scores[criterion]
    else:
        normalized = criterion.casefold().strip()
        criterion_number = _criterion_number(criterion)
        raw_value = next(
            (
                value
                for key, value in scores.items()
                if str(key).casefold().strip() == normalized
                or (
                    criterion_number is not None
                    and _criterion_number(key) == criterion_number
                )
            ),
            missing_score,
        )
    try:
        numeric_value = float(raw_value)
        if numeric_value == FAILED_RUBRIC_SCORE:
            return FAILED_RUBRIC_SCORE
        if not math.isfinite(numeric_value) or not 0.0 <= numeric_value <= 1.0:
            return missing_score
        return int(numeric_value >= 0.5)
    except (TypeError, ValueError):
        return missing_score


def _semantic_metrics(
    submissions: Sequence[Mapping[str, Any]],
) -> tuple[float, float, float, float, float, float, float, int, int]:
    true_scores: list[int] = []
    evaluated_scores: list[int] = []
    failed_count = 0
    for submission in submissions:
        for rubric in submission.get("ground_truth_rubric_scores", []):
            score_by_criterion = submission.get("evaluated_semantic_scores", {})
            evaluated_score = _criterion_score(
                score_by_criterion,
                str(rubric.get("criterion", "")),
                missing_score=FAILED_RUBRIC_SCORE,
            )
            if evaluated_score == FAILED_RUBRIC_SCORE:
                failed_count += 1
                continue
            true_scores.append(int(float(rubric.get("score", 0)) >= 0.5))
            evaluated_scores.append(evaluated_score)
    if not true_scores:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, failed_count

    # Evaluated rubric scores are hard binary labels, so AUC and log-loss are
    # not meaningful here. Reuse only the classification metrics that operate
    # on the thresholded predictions.
    classification_metrics = compute_metrics(
        torch.tensor(true_scores),
        torch.tensor(evaluated_scores),
        verbose=False,
    )
    mae = sum(
        abs(true_score - predicted_score)
        for true_score, predicted_score in zip(true_scores, evaluated_scores)
    ) / len(true_scores)
    return (
        float(classification_metrics["accuracy"]),
        float(classification_metrics["balanced_accuracy"]),
        float(classification_metrics["auc"]),
        float(classification_metrics["precision"]),
        float(classification_metrics["recall"]),
        float(classification_metrics["f1"]),
        float(mae),
        len(true_scores),
        failed_count,
    )


def _testcase_metrics(
    submissions: Sequence[Mapping[str, Any]],
) -> tuple[float, float, float, float, float, int]:
    """Compare generated and original outcomes for each individual testcase."""
    true_scores: list[int] = []
    generated_scores: list[float] = []
    for submission in submissions:
        raw_true_scores = submission.get("ground_truth_testcase_scores")
        compiler_result = submission.get("compiler_result")
        if not isinstance(compiler_result, Mapping):
            continue

        raw_generated_scores = compiler_result.get("testcases")
        if (
            not isinstance(raw_true_scores, Sequence)
            or isinstance(raw_true_scores, (str, bytes))
            or not isinstance(raw_generated_scores, Sequence)
            or isinstance(raw_generated_scores, (str, bytes))
            or not raw_true_scores
            or not raw_generated_scores
        ):
            continue
        if len(raw_true_scores) != len(raw_generated_scores):
            logger.warning(
                "Skipping submission %s with mismatched testcase counts: "
                "ground truth=%d, generated=%d.",
                submission.get("uid", "?"),
                len(raw_true_scores),
                len(raw_generated_scores),
            )
            continue

        try:
            submission_true_scores = [float(score) for score in raw_true_scores]
            submission_generated_scores = [
                float(score) for score in raw_generated_scores
            ]
        except (TypeError, ValueError):
            logger.warning(
                "Skipping invalid testcase scores for submission %s.",
                submission.get("uid", "?"),
            )
            continue
        if not all(
            math.isfinite(score)
            for score in submission_true_scores + submission_generated_scores
        ):
            logger.warning(
                "Skipping non-finite testcase scores for submission %s.",
                submission.get("uid", "?"),
            )
            continue

        true_scores.extend(int(score >= 0.5) for score in submission_true_scores)
        generated_scores.extend(
            min(1.0, max(0.0, score)) for score in submission_generated_scores
        )

    if not true_scores:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0

    classification_metrics = compute_metrics(
        torch.tensor(true_scores),
        torch.tensor(generated_scores),
        verbose=False,
    )
    return (
        float(classification_metrics["accuracy"]),
        float(classification_metrics["auc"]),
        float(classification_metrics["precision"]),
        float(classification_metrics["recall"]),
        float(classification_metrics["f1"]),
        len(true_scores),
    )


def _testcase_metrics_payload(
    submissions: Sequence[Mapping[str, Any]],
) -> dict[str, float | int]:
    (
        accuracy,
        auc,
        precision,
        recall,
        f1,
        count,
    ) = _testcase_metrics(submissions)
    return {
        "generated_code_testcase_accuracy": accuracy,
        "generated_code_testcase_auc": auc,
        "generated_code_testcase_precision": precision,
        "generated_code_testcase_recall": recall,
        "generated_code_testcase_f1": f1,
        "generated_code_testcase_count": count,
    }


def _metrics_payload(
    *,
    codebleu: float,
    jplag_similarity: float,
    codebert_score: float,
    rubric_accuracy: float,
    rubric_balanced_accuracy: float,
    rubric_auc: float,
    rubric_precision: float,
    rubric_recall: float,
    rubric_f1: float,
    rubric_mae: float,
    testcase_accuracy: float,
    testcase_auc: float,
    testcase_precision: float,
    testcase_recall: float,
    testcase_f1: float,
    testcase_count: int,
    requested_count: int,
    generated_count: int,
    graded_count: int,
    rubric_count: int,
    failed_rubric_count: int,
) -> dict[str, float | int]:
    return {
        "codebleu": float(codebleu),
        "jplag_similarity": float(jplag_similarity),
        "codebert_score": float(codebert_score),
        "generated_code_rubric_accuracy": float(rubric_accuracy),
        "generated_code_rubric_balanced_accuracy": float(rubric_balanced_accuracy),
        "generated_code_rubric_auc": float(rubric_auc),
        "generated_code_rubric_precision": float(rubric_precision),
        "generated_code_rubric_recall": float(rubric_recall),
        "generated_code_rubric_f1": float(rubric_f1),
        "generated_code_rubric_mae": float(rubric_mae),
        "generated_code_testcase_accuracy": float(testcase_accuracy),
        "generated_code_testcase_auc": float(testcase_auc),
        "generated_code_testcase_precision": float(testcase_precision),
        "generated_code_testcase_recall": float(testcase_recall),
        "generated_code_testcase_f1": float(testcase_f1),
        "generated_code_testcase_count": int(testcase_count),
        "generated_code_requested_count": int(requested_count),
        "generated_code_count": int(generated_count),
        "generated_code_graded_count": int(graded_count),
        "generated_code_rubric_count": int(rubric_count),
        "generated_code_failed_rubric_count": int(failed_rubric_count),
    }


def _code_similarity_metrics(
    submissions: Sequence[dict[str, Any]],
    *,
    output_dir: str | Path,
    jplag_jar: str | Path | None = None,
    language: str = "java",
) -> dict[str, float]:
    """Compute code-similarity metrics and update per-submission scores."""
    normalized_language = _normalize_code_language(language)
    references = [
        str(submission.get("ground_truth_code", "")) for submission in submissions
    ]
    predictions = [
        str(submission.get("generated_code", "")) for submission in submissions
    ]
    sources = [str(submission.get("question", "")) for submission in submissions]

    if normalized_language == "java":
        # Preserve the historical call shapes for third-party/test hooks.
        codebleu = _compute_codebleu(references, predictions)
        jplag_similarity, submission_jplag_scores = _compute_jplag_similarity(
            references,
            predictions,
            output_dir=output_dir,
            jplag_jar=jplag_jar,
        )
        codebert_score, submission_codebert_scores = _compute_codebert_score(
            references,
            predictions,
            sources=sources,
        )
    elif normalized_language == "python":
        references = [simple_clean(reference) for reference in references]
        predictions = [simple_clean(prediction) for prediction in predictions]
        codebleu = _compute_codebleu(
            references,
            predictions,
            language=normalized_language,
        )
        jplag_similarity, submission_jplag_scores = _compute_jplag_similarity(
            references,
            predictions,
            output_dir=output_dir,
            jplag_jar=jplag_jar,
            language=normalized_language,
        )
        codebert_score, submission_codebert_scores = _compute_codebert_score(
            references,
            predictions,
            sources=sources,
            language=normalized_language,
        )
    else:
        raise ValueError(
            f"Unsupported language '{language}' for generated-code evaluation."
        )

    for submission, jplag_score, codebert_scores in zip(
        submissions,
        submission_jplag_scores,
        submission_codebert_scores,
    ):
        submission["jplag_similarity"] = jplag_score
        submission["codebert_score"] = codebert_scores

    return {
        "codebleu": float(codebleu),
        "jplag_similarity": float(jplag_similarity),
        "codebert_score": float(codebert_score),
    }


def _semantic_metrics_payload(
    submissions: Sequence[Mapping[str, Any]],
    *,
    graded_count: int,
) -> dict[str, float | int]:
    (
        accuracy,
        balanced_accuracy,
        auc,
        precision,
        recall,
        f1,
        mae,
        rubric_count,
        failed_rubric_count,
    ) = _semantic_metrics(submissions)
    return {
        "generated_code_rubric_accuracy": accuracy,
        "generated_code_rubric_balanced_accuracy": balanced_accuracy,
        "generated_code_rubric_auc": auc,
        "generated_code_rubric_precision": precision,
        "generated_code_rubric_recall": recall,
        "generated_code_rubric_f1": f1,
        "generated_code_rubric_mae": mae,
        "generated_code_graded_count": int(graded_count),
        "generated_code_rubric_count": rubric_count,
        "generated_code_failed_rubric_count": failed_rubric_count,
    }


def _save_results(
    output_dir: str | Path,
    submissions: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    *,
    status: str,
    generation_llm_model: str | None,
    test_grading_llm_model: str | None,
    save_metrics: bool = True,
) -> Path:
    output_path = Path(output_dir) / GENERATED_CODES_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": status,
        # Keep llm_model as a compatibility alias for older result readers.
        "llm_model": generation_llm_model,
        "generation_llm_model": generation_llm_model,
        "test_grading_llm_model": test_grading_llm_model,
        # Compatibility alias for result readers predating test_grading_llm.
        "grading_llm_model": test_grading_llm_model,
        "metrics": dict(metrics),
        "llm_token_usage": submission_token_usage(submissions),
        "submissions": list(submissions),
    }
    write_json_atomically(output_path, payload)
    logger.info("Generated code submissions saved to %s.", output_path)
    if not save_metrics:
        return output_path
    metrics_path = output_path.parent / "metrics.json"
    combined_metrics: dict[str, Any] = {}
    if metrics_path.is_file():
        with metrics_path.open(encoding="utf-8") as file:
            existing_metrics = json.load(file)
        if not isinstance(existing_metrics, Mapping):
            raise ValueError(f"Expected a JSON object in {metrics_path}.")
        combined_metrics.update(existing_metrics)
    combined_metrics.update(metrics)
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(combined_metrics, file, indent=4)
        file.write("\n")
    logger.info("Generated code metrics saved to %s.", metrics_path)
    return output_path


def _load_generated_results(
    output_dir: str | Path,
    *,
    recompute_option: str,
) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    """Load and validate a saved generated-code result payload."""
    output_path = Path(output_dir) / GENERATED_CODES_FILENAME
    if not output_path.is_file():
        raise FileNotFoundError(
            f"Generated-code results were not found at {output_path}. Run code "
            f"generation before using {recompute_option}."
        )
    with output_path.open(encoding="utf-8") as file:
        raw_payload = json.load(file)
    if not isinstance(raw_payload, Mapping):
        raise ValueError(f"Expected a JSON object in {output_path}.")
    raw_submissions = raw_payload.get("submissions")
    if not isinstance(raw_submissions, list) or not all(
        isinstance(submission, Mapping) for submission in raw_submissions
    ):
        raise ValueError(
            f"Invalid generated-code payload in {output_path}: expected a "
            "'submissions' list of objects."
        )
    return (
        output_path,
        dict(raw_payload),
        [dict(submission) for submission in raw_submissions],
    )


def load_generated_code_submissions(
    output_dir: str | Path,
) -> list[dict[str, Any]]:
    """Load submissions from an existing ``generated_codes.json`` artifact.

    The presence of this artifact is treated as an explicit request to reuse
    generated code. Invalid or incomplete submissions therefore fail instead
    of silently falling back to another generation pass.
    """
    output_path, _, submissions = _load_generated_results(
        output_dir,
        recompute_option="generated-code metric evaluation",
    )
    missing_code = [
        index
        for index, submission in enumerate(submissions)
        if not isinstance(submission.get("generated_code"), str)
    ]
    if missing_code:
        preview = ", ".join(str(index) for index in missing_code[:5])
        raise ValueError(
            f"Invalid generated-code payload in {output_path}: submission(s) "
            f"{preview} have no string 'generated_code'."
        )
    return submissions


def _save_recomputed_results(
    output_path: Path,
    payload: Mapping[str, Any],
    submissions: Sequence[Mapping[str, Any]],
    recomputed_metrics: Mapping[str, Any],
) -> None:
    """Replace selected metrics while preserving all other saved results."""
    raw_payload_metrics = payload.get("metrics", {})
    if not isinstance(raw_payload_metrics, Mapping):
        raise ValueError(f"Expected a metrics object in {output_path}.")
    payload_metrics = dict(raw_payload_metrics)
    payload_metrics.update(recomputed_metrics)
    payload_metrics["llm_token_usage"] = submission_token_usage(submissions)

    metrics_path = output_path.parent / "metrics.json"
    combined_metrics: dict[str, Any] = dict(payload_metrics)
    if metrics_path.is_file():
        with metrics_path.open(encoding="utf-8") as file:
            raw_combined_metrics = json.load(file)
        if not isinstance(raw_combined_metrics, Mapping):
            raise ValueError(f"Expected a JSON object in {metrics_path}.")
        combined_metrics = dict(raw_combined_metrics)
        combined_metrics.update(recomputed_metrics)
        combined_metrics["llm_token_usage"] = payload_metrics["llm_token_usage"]

    updated_payload = dict(payload)
    updated_payload.update(
        {
            "status": "complete",
            "metrics": payload_metrics,
            "submissions": list(submissions),
            "llm_token_usage": submission_token_usage(submissions),
        }
    )
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(updated_payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(combined_metrics, file, indent=4)
        file.write("\n")


def _compile_generated_submissions(
    submissions: list[dict[str, Any]],
    *,
    template_dir: str | Path,
    testcase_dir: str | Path | None,
    language: str = "java",
) -> None:
    """Recompile generated code and replace its testcase-related results."""
    for index, submission in enumerate(submissions):
        if "generated_code" not in submission:
            raise ValueError(
                f"Generated-code record {index} has no 'generated_code' field."
            )
        normalized_language = _normalize_code_language(language)
        if normalized_language == "java":
            # Preserve the historical call shape for third-party/test hooks.
            compiler_result = _compile_submission(
                submission,
                str(submission["generated_code"]),
                template_dir,
                testcase_dir,
            )
        else:
            compiler_result = _compile_submission(
                submission,
                str(submission["generated_code"]),
                template_dir,
                testcase_dir,
                language=normalized_language,
            )
        submission["compiler_result"] = compiler_result
        testcase_results = compiler_result.get("testcases")
        if isinstance(testcase_results, list) and testcase_results:
            submission["generated_testcase_score"] = float(
                compiler_result.get("score", 0.0)
            )
            submission["generated_testcase_scores"] = list(testcase_results)
        else:
            submission.pop("generated_testcase_score", None)
            submission.pop("generated_testcase_scores", None)
        submission["compiler_response"] = _format_compiler_response(
            compiler_result,
            language=normalized_language,
        )


def recompute_testcase_metrics(
    *,
    output_dir: str | Path,
    template_dir: str | Path,
    testcase_dir: str | Path | None = None,
    language: str | None = None,
) -> dict[str, float | int]:
    """Recompile saved generated code and update only testcase metrics.

    The generated-code payload and the merged ``metrics.json`` may contain
    different non-testcase metrics. Each file keeps its own existing values;
    only the six ``generated_code_testcase_*`` fields are replaced.
    """
    output_path, payload, submissions = _load_generated_results(
        output_dir,
        recompute_option="--recompute-tc",
    )
    resolved_language = _resolve_code_language(template_dir, language)
    _compile_generated_submissions(
        submissions,
        template_dir=template_dir,
        testcase_dir=testcase_dir,
        language=resolved_language,
    )
    testcase_metrics = _testcase_metrics_payload(submissions)
    _save_recomputed_results(
        output_path,
        payload,
        submissions,
        testcase_metrics,
    )

    logger.info(
        "Recomputed testcase metrics for %d generated submission(s) in %s.",
        len(submissions),
        output_path.parent,
    )
    return testcase_metrics


def recompute_code_similarity_metrics(
    *,
    output_dir: str | Path,
    jplag_jar: str | Path | None = None,
    language: str = "java",
) -> dict[str, float]:
    """Recompute only code-similarity results for saved generated code."""
    output_path, payload, submissions = _load_generated_results(
        output_dir,
        recompute_option="--recompute_codesim",
    )
    code_similarity_metrics = _code_similarity_metrics(
        submissions,
        output_dir=output_dir,
        jplag_jar=jplag_jar,
        language=language,
    )
    _save_recomputed_results(
        output_path,
        payload,
        submissions,
        code_similarity_metrics,
    )
    logger.info(
        "Recomputed code-similarity metrics for %d generated submission(s) in %s.",
        len(submissions),
        output_path.parent,
    )
    return code_similarity_metrics


def _grading_error_message(exc: Exception) -> str:
    """Return a useful, JSON-serializable description of a grading failure."""
    details = str(exc).strip()
    exception_name = type(exc).__name__
    return f"{exception_name}: {details}" if details else exception_name


def _request_grades_resiliently(
    grading_llm_client: Any,
    prompts: Sequence[str],
    *,
    batch_size: int,
    max_tokens: int | None,
    temperature: float | None,
) -> list[tuple[str | None, str | None]]:
    """Request grades while isolating a failed batch to individual prompts.

    Successful batches keep the configured throughput. If a batch fails, it is
    split recursively so that only prompts whose individual request still
    fails are marked as errors.
    """
    results: list[tuple[str | None, str | None]] = [
        (None, "The grading request was not attempted.") for _ in prompts
    ]

    def request_range(start: int, end: int) -> None:
        prompt_batch = list(prompts[start:end])
        try:
            responses = _batched_llm_call(
                grading_llm_client,
                prompt_batch,
                batch_size=len(prompt_batch),
                max_tokens=max_tokens,
                temperature=temperature,
                description="Test grading LLM calls",
            )
        except Exception as exc:  # noqa: BLE001 - each failed request is data
            if len(prompt_batch) > 1:
                midpoint = start + len(prompt_batch) // 2
                logger.warning(
                    "Test-grading LLM batch [%d:%d] failed (%s); retrying "
                    "smaller batches.",
                    start,
                    end,
                    _grading_error_message(exc),
                )
                request_range(start, midpoint)
                request_range(midpoint, end)
                return

            error = _grading_error_message(exc)
            logger.warning(
                "Test-grading LLM request %d failed; its rubric scores will "
                "be -1 and excluded from semantic metrics: %s",
                start,
                error,
            )
            results[start] = (None, error)
            return

        results[start:end] = [(response, None) for response in responses]

    for batch_start in range(0, len(prompts), batch_size):
        request_range(batch_start, min(batch_start + batch_size, len(prompts)))
    return results


def _failed_semantic_scores(submission: Mapping[str, Any]) -> dict[str, int]:
    """Return the persisted sentinel score for every affected rubric."""
    return {
        str(rubric.get("criterion", "")): FAILED_RUBRIC_SCORE
        for rubric in submission.get("ground_truth_rubric_scores", [])
    }


def _is_retryable_quota_grading_error(error: Any) -> bool:
    """Return whether a saved error is the retryable insufficient-credit 429."""
    normalized = str(error or "").casefold()
    return "ratelimiterror" in normalized and any(
        marker in normalized
        for marker in (
            "credit_balance_exhausted",
            "insufficient_quota",
            "no credits remaining",
        )
    )


def _apply_semantic_grade(
    submission: dict[str, Any],
    grade: Mapping[str, Any],
) -> None:
    """Validate one semantic grade and derive its metric-facing scores."""
    raw_scores = grade.get("scores", {})
    solution_index = int(grade.get("solution", 0) or 0)
    if not isinstance(raw_scores, Mapping):
        raise TypeError("The grader 'scores' field must be an object.")
    submission["llm_grading"] = {
        "solution": solution_index,
        "scores": dict(raw_scores),
    }
    submission["llm_grading_error"] = None

    # Semantic metrics target the ground-truth solution's criteria. A wrong
    # model solution forces every evaluated score to zero.
    if solution_index != int(submission.get("true_solution_index", 0)):
        evaluated_scores: Mapping[str, Any] = {}
        missing_score = 0
    else:
        evaluated_scores = raw_scores
        missing_score = FAILED_RUBRIC_SCORE
    submission["evaluated_semantic_scores"] = {
        str(rubric.get("criterion", "")): _criterion_score(
            evaluated_scores,
            str(rubric.get("criterion", "")),
            missing_score=missing_score,
        )
        for rubric in submission.get("ground_truth_rubric_scores", [])
    }


def _grade_semantic_submissions(
    submissions: Sequence[dict[str, Any]],
    *,
    test_grading_llm_config: Any,
    client_factory: Callable[..., Any],
    language: str = "java",
    output_dir: str | Path | None = None,
) -> int:
    """Grade missing/retryable semantic rubrics and return the valid count.

    Successful saved ``llm_grading`` objects are reused. A saved failure is
    retried only when it is the insufficient-credit ``RateLimitError``; other
    persisted failures remain excluded from semantic metrics. Submissions with
    no prior grading state are graded normally.
    """
    if not submissions:
        return 0

    normalized_language = _normalize_code_language(language)
    pending_submissions: list[dict[str, Any]] = []
    graded_count = 0
    reused_count = 0
    retained_failure_count = 0
    retry_count = 0
    for submission in submissions:
        existing_grade = submission.get("llm_grading")
        if isinstance(existing_grade, Mapping):
            try:
                _apply_semantic_grade(submission, existing_grade)
                graded_count += 1
                reused_count += 1
                continue
            except (TypeError, ValueError):
                logger.warning(
                    "Saved semantic grade for submission %s is invalid; treating "
                    "it as ungraded.",
                    submission.get("uid", "?"),
                )

        saved_error = submission.get("llm_grading_error")
        if saved_error:
            if _is_retryable_quota_grading_error(saved_error):
                pending_submissions.append(submission)
                retry_count += 1
            else:
                submission["llm_grading"] = None
                submission["evaluated_semantic_scores"] = _failed_semantic_scores(
                    submission
                )
                retained_failure_count += 1
            continue
        pending_submissions.append(submission)

    logger.info(
        "Semantic grading plan: reuse=%d, retry_quota=%d, new=%d, "
        "retain_other_failures=%d.",
        reused_count,
        retry_count,
        len(pending_submissions) - retry_count,
        retained_failure_count,
    )
    if not pending_submissions:
        return graded_count

    grading_prompts = [
        build_grading_prompt(
            submission,
            str(submission.get("generated_code", "")),
            str(submission.get("compiler_response", "")),
            language=normalized_language,
        )
        for submission in pending_submissions
    ]
    grading_batch_size, grading_max_tokens, grading_temperature = _llm_call_config(
        test_grading_llm_config,
        len(pending_submissions),
    )
    test_grading_llm_model = _llm_model_name(test_grading_llm_config)
    logger.info("Loading test-grading LLM %s.", test_grading_llm_model)
    grading_llm_client = None
    try:
        grading_llm_client = client_factory(
            test_grading_llm_config,
            purpose="grading",
        )
        if output_dir is not None:
            configure_token_usage_logging(
                grading_llm_client, output_dir, phase="grading"
            )
        if not _supports_generation(grading_llm_client):
            raise TypeError("The grading LLM client cannot generate text.")
        grading_results = _request_grades_resiliently(
            grading_llm_client,
            grading_prompts,
            batch_size=grading_batch_size,
            max_tokens=grading_max_tokens,
            temperature=grading_temperature,
        )
    except Exception as exc:  # noqa: BLE001 - all rubric failures are retained
        error = _grading_error_message(exc)
        logger.warning(
            "Test-grading LLM could not be used; all affected rubric scores "
            "will be -1 and excluded from semantic metrics: %s",
            error,
        )
        grading_results = [(None, error) for _ in pending_submissions]
    finally:
        if grading_llm_client is not None:
            logger.info("Unloading test-grading LLM.")
            try:
                _close_llm_client(grading_llm_client)
            except Exception as exc:  # noqa: BLE001 - results are already available
                logger.warning(
                    "Could not unload the test-grading LLM cleanly: %s",
                    _grading_error_message(exc),
                )

    for submission, (raw_grade, request_error) in zip(
        pending_submissions,
        grading_results,
    ):
        submission["llm_raw_grading"] = raw_grade
        submission["llm_grading_token_usage"] = response_token_usage(raw_grade)
        if request_error is not None:
            submission["llm_grading"] = None
            submission["llm_grading_error"] = request_error
            submission["evaluated_semantic_scores"] = _failed_semantic_scores(
                submission
            )
            continue

        try:
            grade = parse_grading_json(
                raw_grade,
                submission.get("semantic_rubrics", []),
            )
            _apply_semantic_grade(submission, grade)
            graded_count += 1
        except Exception as exc:  # noqa: BLE001 - malformed output is one failure
            submission["llm_grading"] = None
            submission["llm_grading_error"] = _grading_error_message(exc)
            submission["evaluated_semantic_scores"] = _failed_semantic_scores(
                submission
            )
            continue
    return graded_count


def recompute_semantic_metrics(
    *,
    output_dir: str | Path,
    test_grading_llm_config: Any,
    llm_client_factory: Callable[..., Any] | None = None,
    language: str = "java",
) -> dict[str, Any]:
    """Regrade saved code and replace only semantic-rubric results."""
    output_path, payload, submissions = _load_generated_results(
        output_dir,
        recompute_option="--recompute_smt",
    )
    graded_count = _grade_semantic_submissions(
        submissions,
        test_grading_llm_config=test_grading_llm_config,
        client_factory=llm_client_factory or _build_llm_client,
        language=language,
        output_dir=output_dir,
    )
    semantic_metrics = _semantic_metrics_payload(
        submissions,
        graded_count=graded_count,
    )
    semantic_metrics["llm_token_usage"] = submission_token_usage(submissions)
    test_grading_llm_model = _llm_model_name(test_grading_llm_config)
    payload["test_grading_llm_model"] = test_grading_llm_model
    payload["grading_llm_model"] = test_grading_llm_model
    payload["llm_token_usage"] = submission_token_usage(submissions)
    _save_recomputed_results(
        output_path,
        payload,
        submissions,
        semantic_metrics,
    )
    logger.info(
        "Recomputed semantic-rubric metrics for %d generated submission(s) in %s.",
        len(submissions),
        output_path.parent,
    )
    return semantic_metrics


def _grade_and_score_generated_code(
    submissions: list[dict[str, Any]],
    *,
    test_grading_llm_config: Any,
    output_dir: str | Path,
    template_dir: str | Path,
    testcase_dir: str | Path | None,
    jplag_jar: str | Path | None,
    client_factory: Callable[..., Any],
    generation_llm_model: str | None,
    language: str = "java",
) -> dict[str, Any]:
    """Grade and score submissions that already contain ``generated_code``."""
    normalized_language = _normalize_code_language(language)
    test_grading_llm_model = _llm_model_name(test_grading_llm_config)
    empty_metrics = _metrics_payload(
        codebleu=0.0,
        jplag_similarity=0.0,
        codebert_score=0.0,
        rubric_accuracy=0.0,
        rubric_balanced_accuracy=0.0,
        rubric_auc=0.0,
        rubric_precision=0.0,
        rubric_recall=0.0,
        rubric_f1=0.0,
        rubric_mae=0.0,
        testcase_accuracy=0.0,
        testcase_auc=0.0,
        testcase_precision=0.0,
        testcase_recall=0.0,
        testcase_f1=0.0,
        testcase_count=0,
        requested_count=len(submissions),
        generated_count=0,
        graded_count=0,
        rubric_count=0,
        failed_rubric_count=0,
    )
    if not submissions:
        empty_metrics["llm_token_usage"] = submission_token_usage(submissions)
        _save_results(
            output_dir,
            submissions,
            empty_metrics,
            status="complete",
            generation_llm_model=generation_llm_model,
            test_grading_llm_model=test_grading_llm_model,
        )
        return empty_metrics

    _compile_generated_submissions(
        submissions,
        template_dir=template_dir,
        testcase_dir=testcase_dir,
        language=normalized_language,
    )

    graded_count = _grade_semantic_submissions(
        submissions,
        test_grading_llm_config=test_grading_llm_config,
        client_factory=client_factory,
        language=normalized_language,
        output_dir=output_dir,
    )
    code_similarity_metrics = _code_similarity_metrics(
        submissions,
        output_dir=output_dir,
        jplag_jar=jplag_jar,
        language=normalized_language,
    )
    semantic_metrics = _semantic_metrics_payload(
        submissions,
        graded_count=graded_count,
    )
    (
        testcase_accuracy,
        testcase_auc,
        testcase_precision,
        testcase_recall,
        testcase_f1,
        testcase_count,
    ) = _testcase_metrics(submissions)
    metrics = _metrics_payload(
        codebleu=code_similarity_metrics["codebleu"],
        jplag_similarity=code_similarity_metrics["jplag_similarity"],
        codebert_score=code_similarity_metrics["codebert_score"],
        rubric_accuracy=semantic_metrics["generated_code_rubric_accuracy"],
        rubric_balanced_accuracy=semantic_metrics[
            "generated_code_rubric_balanced_accuracy"
        ],
        rubric_auc=semantic_metrics["generated_code_rubric_auc"],
        rubric_precision=semantic_metrics["generated_code_rubric_precision"],
        rubric_recall=semantic_metrics["generated_code_rubric_recall"],
        rubric_f1=semantic_metrics["generated_code_rubric_f1"],
        rubric_mae=semantic_metrics["generated_code_rubric_mae"],
        testcase_accuracy=testcase_accuracy,
        testcase_auc=testcase_auc,
        testcase_precision=testcase_precision,
        testcase_recall=testcase_recall,
        testcase_f1=testcase_f1,
        testcase_count=testcase_count,
        requested_count=len(submissions),
        generated_count=len(submissions),
        graded_count=graded_count,
        rubric_count=int(semantic_metrics["generated_code_rubric_count"]),
        failed_rubric_count=int(semantic_metrics["generated_code_failed_rubric_count"]),
    )
    metrics["llm_token_usage"] = submission_token_usage(submissions)
    _save_results(
        output_dir,
        submissions,
        metrics,
        status="complete",
        generation_llm_model=generation_llm_model,
        test_grading_llm_model=test_grading_llm_model,
    )
    logger.info(
        "Generated-code metrics — CodeBLEU: %.4f | JPlagSim: %.4f | "
        "CodeBERTScore: %.4f | Rubric Acc: %.4f | Rubric BAcc: %.4f | "
        "Rubric AUC: %.4f | Rubric Precision: %.4f | Rubric Recall: %.4f | "
        "Rubric F1: %.4f | Rubric MAE: %.4f | Rubric N: %d | "
        "Rubric Failed: %d | Testcase Acc: %.4f | "
        "Testcase AUC: %.4f | Testcase Precision: %.4f | "
        "Testcase Recall: %.4f | Testcase F1: %.4f | Testcase N: %d",
        metrics["codebleu"],
        metrics["jplag_similarity"],
        metrics["codebert_score"],
        metrics["generated_code_rubric_accuracy"],
        metrics["generated_code_rubric_balanced_accuracy"],
        metrics["generated_code_rubric_auc"],
        metrics["generated_code_rubric_precision"],
        metrics["generated_code_rubric_recall"],
        metrics["generated_code_rubric_f1"],
        metrics["generated_code_rubric_mae"],
        metrics["generated_code_rubric_count"],
        metrics["generated_code_failed_rubric_count"],
        metrics["generated_code_testcase_accuracy"],
        metrics["generated_code_testcase_auc"],
        metrics["generated_code_testcase_precision"],
        metrics["generated_code_testcase_recall"],
        metrics["generated_code_testcase_f1"],
        metrics["generated_code_testcase_count"],
    )
    return metrics


def _resolve_test_grading_llm_config(
    test_grading_llm_config: Any | None,
    grading_llm_config: Any | None,
) -> Any:
    """Resolve the test grader while accepting the former keyword."""
    if test_grading_llm_config is not None:
        return test_grading_llm_config
    if grading_llm_config is not None:
        return grading_llm_config
    raise ValueError("test_grading_llm_config is required.")


def evaluate_generated_code(
    records: Sequence[Mapping[str, Any]],
    *,
    output_dir: str | Path,
    template_dir: str | Path,
    test_grading_llm_config: Any | None = None,
    grading_llm_config: Any | None = None,
    testcase_dir: str | Path | None = None,
    generation_llm_model: str | None = None,
    jplag_jar: str | Path | None = None,
    llm_client_factory: Callable[..., Any] | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Grade and evaluate code that was generated by another model.

    Each input record must contain ``generated_code`` plus the question,
    reference code, semantic rubrics, ground-truth rubric scores, and true
    solution index used by the standard CodeWorkout evaluator. If present,
    ``ground_truth_testcase_scores`` is compared element-wise with the generated
    testcase outcomes.

    ``grading_llm_config`` is retained as a compatibility alias for callers
    written before the dedicated ``test_grading_llm`` configuration existed.
    """
    resolved_test_grading_llm_config = _resolve_test_grading_llm_config(
        test_grading_llm_config,
        grading_llm_config,
    )
    resolved_language = _resolve_code_language(template_dir, language)
    submissions = [dict(record) for record in records]
    for submission in submissions:
        submission["code_language"] = resolved_language
    return _grade_and_score_generated_code(
        submissions,
        test_grading_llm_config=resolved_test_grading_llm_config,
        output_dir=output_dir,
        template_dir=template_dir,
        testcase_dir=testcase_dir,
        jplag_jar=jplag_jar,
        client_factory=llm_client_factory or _build_llm_client,
        generation_llm_model=generation_llm_model,
        language=resolved_language,
    )


def evaluate(
    records: Sequence[Mapping[str, Any]],
    *,
    generation_llm_config: Any,
    output_dir: str | Path,
    template_dir: str | Path,
    test_grading_llm_config: Any | None = None,
    grading_llm_config: Any | None = None,
    answer_template_dir: str | Path | None = None,
    testcase_dir: str | Path | None = None,
    jplag_jar: str | Path | None = None,
    llm_client_factory: Callable[..., Any] | None = None,
    output_dir_suffix: str = "",
    language: str | None = None,
    generate_only: bool = False,
) -> dict[str, Any]:
    """Generate code, grade semantic rubrics, compute metrics, and save results.

    Code generation uses ``generation_llm_config`` independently of the
    answer-likelihood LLM. Completed batches are cached in
    ``code_generation_response_cache.json`` so rerunning an interrupted run
    only generates missing responses. After every submission has been
    generated, that client is closed before the compiler runs and before
    ``test_grading_llm_config`` is used to load the grading model.
    Student-visible starter code is read from ``answer_template_dir`` and
    included only in the generation prompt. The separate ``template_dir``
    contains the hidden compilation harness. Testcases are read from
    ``testcase_dir`` or, by default, the sibling ``testcases`` directory. The
    grader supports the OpenAI Responses API, a deployed vLLM API, or an
    in-process vLLM model according to its config. Generated-code metrics use
    CodeBLEU, matched-pair JPlag average similarity, CodeBERTScore F1, semantic
    rubric scores, and individual executable testcase outcomes.

    With ``generate_only=True``, save ``generated_codes.json`` with status
    ``generated`` and return no metrics. No compiler, grading LLM, or metric
    calculation is run, and any existing ``metrics.json`` is left untouched.

    ``grading_llm_config`` is retained as a compatibility alias for callers
    written before the dedicated ``test_grading_llm`` configuration existed.

    ``llm_client_factory`` is an injectable test hook. The default factory
    loads LIBKT's API or offline vLLM client and prepares it for generation.
    """
    resolved_language = _resolve_code_language(template_dir, language)
    submissions = [dict(record) for record in records]
    for submission in submissions:
        submission["code_language"] = resolved_language
    resolved_test_grading_llm_config = (
        None
        if generate_only
        else _resolve_test_grading_llm_config(
            test_grading_llm_config,
            grading_llm_config,
        )
    )
    generation_llm_model = _llm_model_name(generation_llm_config)
    test_grading_llm_model = _llm_model_name(resolved_test_grading_llm_config)
    generation_output_dir = code_generation_output_dir(
        output_dir,
        generation_llm_config,
        suffix=output_dir_suffix,
    )
    empty_metrics = _metrics_payload(
        codebleu=0.0,
        jplag_similarity=0.0,
        codebert_score=0.0,
        rubric_accuracy=0.0,
        rubric_balanced_accuracy=0.0,
        rubric_auc=0.0,
        rubric_precision=0.0,
        rubric_recall=0.0,
        rubric_f1=0.0,
        rubric_mae=0.0,
        testcase_accuracy=0.0,
        testcase_auc=0.0,
        testcase_precision=0.0,
        testcase_recall=0.0,
        testcase_f1=0.0,
        testcase_count=0,
        requested_count=len(submissions),
        generated_count=0,
        graded_count=0,
        rubric_count=0,
        failed_rubric_count=0,
    )
    if not submissions:
        if generate_only:
            _save_results(
                generation_output_dir,
                submissions,
                {},
                status="generated",
                generation_llm_model=generation_llm_model,
                test_grading_llm_model=None,
                save_metrics=False,
            )
            return {}
        empty_metrics["llm_token_usage"] = submission_token_usage(submissions)
        _save_results(
            generation_output_dir,
            submissions,
            empty_metrics,
            status="complete",
            generation_llm_model=generation_llm_model,
            test_grading_llm_model=test_grading_llm_model,
        )
        return empty_metrics

    if answer_template_dir is None:
        answer_template_dir = Path(template_dir).parent / "answer_template"
    answer_templates: dict[str, str] = {}
    for submission in submissions:
        question_id = str(submission.get("source_question_id", ""))
        if question_id not in answer_templates:
            answer_templates[question_id] = _load_answer_template(
                submission,
                answer_template_dir,
                language=resolved_language,
            )
        submission["answer_template"] = answer_templates[question_id]

    client_factory = llm_client_factory or _build_llm_client
    generation_prompts = [
        build_generation_prompt(
            record,
            str(record["answer_template"]),
            language=resolved_language,
        )
        for record in submissions
    ]
    raw_generations = generate_with_cache(
        submissions,
        generation_prompts,
        llm_config=generation_llm_config,
        output_dir=generation_output_dir,
        client_factory=client_factory,
    )

    for submission, raw_generation in zip(submissions, raw_generations):
        submission["llm_raw_generation"] = raw_generation
        submission["llm_generation_token_usage"] = response_token_usage(raw_generation)
        submission["generated_code"] = _strip_code_fence(raw_generation)

    if generate_only:
        _save_results(
            generation_output_dir,
            submissions,
            {},
            status="generated",
            generation_llm_model=generation_llm_model,
            test_grading_llm_model=None,
            save_metrics=False,
        )
        return {}

    return _grade_and_score_generated_code(
        submissions,
        test_grading_llm_config=resolved_test_grading_llm_config,
        output_dir=generation_output_dir,
        template_dir=template_dir,
        testcase_dir=testcase_dir,
        jplag_jar=jplag_jar,
        client_factory=client_factory,
        generation_llm_model=generation_llm_model,
        language=resolved_language,
    )


__all__ = [
    "CODE_GENERATION_INPUTS_FILENAME",
    "GENERATED_CODES_FILENAME",
    "build_generation_prompt",
    "build_grading_prompt",
    "build_validation_correlation_report",
    "code_generation_output_dir",
    "evaluate",
    "evaluate_generated_code",
    "load_generated_code_submissions",
    "load_evaluation_inputs",
    "parse_grading_json",
    "recompute_code_similarity_metrics",
    "recompute_semantic_metrics",
    "recompute_testcase_metrics",
    "save_evaluation_inputs",
    "update_qmatrix_from_validation",
]
