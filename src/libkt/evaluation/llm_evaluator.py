"""Autoregressive LLM-based knowledge-tracing evaluation.

LLMKT predicts the next observed response directly from a bounded window of
the same student's real interaction history.  It has no trainable LIBKT
model: the generation LLM jointly predicts skill mastery, solution choice,
rubric scores, and the student's open-ended response when rubrics are enabled.
Without rubrics, it only generates the response for independent code evaluation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm

from ..config import ExperimentConfig
from ..llm.grading import (
    build_llm_client,
    call_llm,
    close_llm_client,
    llm_call_config,
)
from ..llm.reasoning import vllm_reasoning_settings
from ..llm.usage import (
    LLMResponse,
    configure_token_usage_logging,
    response_token_usage,
    submission_token_usage,
    summarize_token_usage,
)
from .em_evaluator_code import (
    GENERATED_CODES_FILENAME,
    save_evaluation_inputs,
)
from .evaluator import Evaluator
from .metrics import (
    compute_metrics,
    compute_solution_balanced_accuracy,
    compute_testcase_metrics,
)

logger = logging.getLogger(__name__)

LLM_RESPONSE_CACHE_FILENAME = "llm_response_cache.json"
LLM_RESPONSE_CACHE_VERSION = 1


class LLMKTEvaluator(Evaluator):
    """Evaluate held-out trajectories without training a parametric model."""

    def __init__(
        self,
        config: ExperimentConfig,
        model: Any | None = None,
        output_dir: str = "outputs",
        *,
        llm_client_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(config, model, output_dir=output_dir)
        self.llm_client_factory = llm_client_factory or build_llm_client
        self.num_previous_timesteps = int(
            getattr(config.generation_llm, "num_previous_timesteps", -1)
        )
        if self.num_previous_timesteps < -1:
            raise ValueError(
                "generation_llm.num_previous_timesteps must be -1 or >= 0."
            )
        self._answer_template_cache: dict[str, str] = {}

    def setup(self, **kwargs: Any) -> None:
        """Validate the model-free evaluator configuration."""
        explicit_context = kwargs.get("runtime_context")
        if isinstance(explicit_context, dict):
            self.runtime_context.update(explicit_context)
        if not str(self.config.generation_llm.model_name or "").strip():
            raise ValueError("LLMKT requires generation_llm.model_name.")
        logger.info(
            "LLMKT evaluator ready (history window=%s).",
            "all" if self.num_previous_timesteps == -1 else self.num_previous_timesteps,
        )

    @staticmethod
    def _question_rubric_indices(source_dataset: Any, question: Any) -> list[int]:
        indices: list[int] = []
        for rubric_index, _ in enumerate(question.rubrics):
            global_index = source_dataset.rubric_to_idx.get(
                f"{question.id}__{rubric_index}"
            )
            if global_index is not None:
                indices.append(int(global_index))
        return indices

    @staticmethod
    def _skill_lookup(schema_dataset: Any) -> dict[int, Any]:
        return {int(skill.id): skill for skill in schema_dataset.skills}

    @classmethod
    def _question_skill_ids(cls, question: Any) -> list[int]:
        skill_ids = {int(skill_id) for skill_id in question.skill_ids}
        for rubric in question.rubrics:
            skill_ids.update(int(skill_id) for skill_id in rubric.skill_ids)
        return sorted(skill_ids)

    @staticmethod
    def _rubric_is_scored_history(rubric: Any, event: Mapping[str, Any]) -> bool:
        rubric_solution = getattr(rubric, "solution_index", None)
        if rubric_solution is None:
            return True
        response_solution = event.get("solution_index")
        if response_solution is None:
            return False
        try:
            response_solution = int(response_solution)
        except (TypeError, ValueError):
            return False
        return response_solution > 0 and int(rubric_solution) == response_solution

    @classmethod
    def _format_history(
        cls,
        schema_dataset: Any,
        history_steps: Sequence[Sequence[Mapping[str, Any]]],
        *,
        first_time_step: int,
        include_rubrics: bool = True,
    ) -> str:
        question_by_id = {
            str(question.id): question for question in schema_dataset.questions
        }
        skill_by_id = cls._skill_lookup(schema_dataset) if include_rubrics else {}
        blocks: list[str] = []
        for offset, events in enumerate(history_steps):
            time_step = first_time_step + offset
            for event in events:
                if not isinstance(event, Mapping):
                    continue
                question = event.get("question") or question_by_id.get(
                    str(event.get("question_id", ""))
                )
                if question is None:
                    continue
                if include_rubrics:
                    rubric_lines: list[str] = []
                    scores = list(event.get("rubric_scores", []) or [])
                    for rubric_index, rubric in enumerate(question.rubrics):
                        if rubric_index >= len(scores) or (
                            not cls._rubric_is_scored_history(rubric, event)
                        ):
                            continue
                        skill_ids = rubric.skill_ids or question.skill_ids
                        skills = [
                            f"{skill_id}:{getattr(skill_by_id.get(int(skill_id)), 'name', '')}"
                            for skill_id in skill_ids
                        ]
                        rubric_lines.append(
                            "  - rubric_id={rubric_id}; criterion={criterion}; "
                            "score={score}; skills=[{skills}]".format(
                                rubric_id=rubric.id,
                                criterion=getattr(rubric, "criterion", None)
                                or rubric.description,
                                score=int(scores[rubric_index]),
                                skills=", ".join(skills),
                            )
                        )
                    feedback = "Observed rubric scores:\n" + (
                        "\n".join(rubric_lines) or "  (no scored rubrics)"
                    )
                else:
                    score = event.get("score")
                    feedback = "Observed overall correctness (score): " + (
                        str(score) if score is not None else "(unavailable)"
                    )
                blocks.append(
                    "Time step {time_step}\nQuestion: {question}\n"
                    "Real student response:\n{answer}\n"
                    "{feedback}".format(
                        time_step=time_step,
                        question=question.content,
                        answer=event.get("answer_text", ""),
                        feedback=feedback,
                    )
                )
        return "\n\n".join(blocks) or "No previous interactions are included."

    @classmethod
    def build_prompt(
        cls,
        schema_dataset: Any,
        question: Any,
        history_steps: Sequence[Sequence[Mapping[str, Any]]],
        *,
        first_history_time_step: int = 0,
        answer_template: str = "",
        include_rubrics: bool = True,
    ) -> str:
        """Build one next-response prompt from real preceding interactions."""
        template_section = (
            f"\nStudent-visible answer template:\n```\n{answer_template}\n```\n"
            if answer_template
            else ""
        )
        history = cls._format_history(
            schema_dataset,
            history_steps,
            first_time_step=first_history_time_step,
            include_rubrics=include_rubrics,
        )
        if not include_rubrics:
            output_example = {
                "student_response": "the complete code submission the student would submit"
            }
            return (
                "Your task is to model a single student's learning process and predict how they will respond to a new programming problem based on their prior work.\n\n"
                "You will produce a JSON object that predicts the exact open-ended response this student is likely to "
                "submit. Preserve the student's demonstrated response style.\n\n"
                "Previous interactions (chronological):\n"
                f"{history}\n\n"
                "Target question:\n"
                f"{question.content}\n"
                f"{template_section}\n"
                "Return JSON only, with no Markdown fence or explanation, "
                "containing only student_response. Follow this structure:\n"
                f"{json.dumps(output_example, ensure_ascii=False, indent=2)}"
            )

        skill_by_id = cls._skill_lookup(schema_dataset)
        skill_ids = cls._question_skill_ids(question)
        skills = [
            {
                "skill_id": skill_id,
                "name": str(getattr(skill_by_id.get(skill_id), "name", "")),
                "description": str(
                    getattr(skill_by_id.get(skill_id), "description", "")
                ),
            }
            for skill_id in skill_ids
        ]
        rubrics = [
            {
                "rubric_id": str(rubric.id),
                "criterion": str(
                    getattr(rubric, "criterion", None) or rubric.description
                ),
                "description": str(rubric.description),
                "solution_index": getattr(rubric, "solution_index", None),
                "rubric_type": str(getattr(rubric, "rubric_type", "semantic")),
                "skill_ids": [
                    int(skill_id)
                    for skill_id in (rubric.skill_ids or question.skill_ids)
                ],
            }
            for rubric in question.rubrics
        ]
        output_example = {
            "skills": [
                {"skill_id": skill_id, "mastered": "<0/1>"} for skill_id in skill_ids
            ],
            "solution_index": "<solution_index>",
            "rubric_scores": [
                {"rubric_id": str(rubric.id), "score": "<0/1>"}
                for rubric in question.rubrics
            ],
            "student_response": "the exact open-ended response the student would submit",
        }
        return (
            "Your task is to model a single student's learning process and predict how they will respond to a new programming problem based on their prior work.\n\n"
            "You will produce a JSON object that predicts: "
            "(1) binary mastery for every listed target skill, "
            "(2) the target solution index, (3) a binary score for every listed "
            "rubric, and (4) the exact open-ended response this student is likely "
            "to submit. Preserve the student's demonstrated response style. "
            "Do not assume that any rubric or skill must pass.\n\n"
            "Previous interactions (chronological):\n"
            f"{history}\n\n"
            "Target question:\n"
            f"{question.content}\n"
            f"{template_section}\n"
            "Target skills:\n"
            f"{json.dumps(skills, ensure_ascii=False, indent=2)}\n\n"
            "Target rubrics and candidate solutions:\n"
            f"{json.dumps(rubrics, ensure_ascii=False, indent=2)}\n\n"
            "Return JSON only, with no Markdown fence or explanation. Use only 0 "
            "or 1 for mastered and score. Use each skill_id and rubric_id exactly "
            "as listed. The student_response must contain the complete simulated "
            "submission. Follow this structure:\n"
            f"{json.dumps(output_example, ensure_ascii=False, indent=2)}"
        )

    def _history_slice(
        self,
        student_metadata: Sequence[Sequence[Mapping[str, Any]]],
        time_step: int,
    ) -> tuple[Sequence[Sequence[Mapping[str, Any]]], int]:
        if self.num_previous_timesteps == -1:
            start = 0
        else:
            start = max(0, time_step - self.num_previous_timesteps)
        return student_metadata[start:time_step], start

    def _answer_template(self, question_id: str) -> str:
        if question_id in self._answer_template_cache:
            return self._answer_template_cache[question_id]
        data_path = getattr(self.config.data, "data_path", None)
        if not data_path:
            return ""
        template_dir = Path(data_path).parent / "answer_template"
        for extension in (".java", ".py"):
            path = template_dir / f"{question_id}{extension}"
            if path.is_file():
                template = path.read_text(encoding="utf-8")
                self._answer_template_cache[question_id] = template
                return template
        self._answer_template_cache[question_id] = ""
        return ""

    def _build_tasks(
        self,
        source_dataset: Any,
        batch: Mapping[str, Any],
        scored: torch.Tensor,
    ) -> list[dict[str, Any]]:
        schema_dataset = source_dataset.dataset
        question_by_id = {
            str(question.id): question for question in schema_dataset.questions
        }
        question_index = {
            str(question.id): index
            for index, question in enumerate(schema_dataset.questions)
        }
        lengths = batch["length"].detach().cpu().tolist()
        student_indices = batch["index"].detach().cpu().tolist()
        metadata = batch.get("metadata") or []
        tasks: list[dict[str, Any]] = []
        include_rubrics = self.config.training.include_rubrics
        incremental = include_rubrics and hasattr(
            schema_dataset, "incorub_initial_rows"
        )

        for batch_index, length in enumerate(lengths):
            if batch_index >= len(metadata):
                continue
            student_metadata = metadata[batch_index]
            student_index = int(student_indices[batch_index])
            student = schema_dataset.students[student_index]
            available_rows = set(getattr(schema_dataset, "incorub_initial_rows", []))
            for time_step in range(1, int(length)):
                if time_step >= len(student_metadata):
                    continue
                history_steps, history_start = self._history_slice(
                    student_metadata, time_step
                )
                visible_schema = schema_dataset
                if incremental:
                    from ..data.incremental import discover_rows, rubric_view

                    available_rows.update(
                        discover_rows(
                            source_dataset,
                            student_metadata[time_step - 1],
                            available_rows,
                        )
                    )
                    visible_schema = rubric_view(schema_dataset, available_rows)
                    visible_questions = {q.id: q for q in visible_schema.questions}
                    visible_history = []
                    for events in history_steps:
                        visible_events = []
                        for event in events:
                            qid = str(event["question_id"])
                            full_question = question_by_id[qid]
                            local = [
                                i
                                for i in range(len(full_question.rubrics))
                                if source_dataset.rubric_to_idx[f"{qid}__{i}"]
                                in available_rows
                            ]
                            visible_events.append(
                                {
                                    **event,
                                    "question": visible_questions[qid],
                                    "rubric_scores": [
                                        event["rubric_scores"][i]
                                        for i in local
                                        if i < len(event["rubric_scores"])
                                    ],
                                }
                            )
                        visible_history.append(visible_events)
                    history_steps = visible_history
                seen_questions: set[str] = set()
                for event in student_metadata[time_step]:
                    if not isinstance(event, Mapping):
                        continue
                    question = event.get("question") or question_by_id.get(
                        str(event.get("question_id", ""))
                    )
                    if question is None:
                        continue
                    qid = str(question.id)
                    full_question = question
                    if incremental:
                        question = visible_questions[qid]
                    if qid in seen_questions:
                        continue
                    seen_questions.add(qid)
                    full_indices = (
                        self._question_rubric_indices(source_dataset, full_question)
                        if include_rubrics
                        else []
                    )
                    global_indices = (
                        [i for i in full_indices if i in available_rows]
                        if incremental
                        else full_indices
                    )
                    if include_rubrics and (
                        not full_indices
                        or not bool(scored[batch_index, time_step, full_indices].any())
                    ):
                        continue
                    tasks.append(
                        {
                            "batch_index": batch_index,
                            "student_index": student_index,
                            "uid": str(student.student_id),
                            "time_step": time_step,
                            "question": question,
                            "full_question": full_question,
                            "full_global_indices": full_indices,
                            "incremental": incremental,
                            "question_index": int(question_index[qid]),
                            "event": event,
                            "global_indices": global_indices,
                            "prompt": self.build_prompt(
                                visible_schema,
                                question,
                                history_steps,
                                first_history_time_step=history_start,
                                answer_template=self._answer_template(qid),
                                include_rubrics=include_rubrics,
                            ),
                        }
                    )
                    if incremental:
                        tasks[-1]["prompt"] += (
                            "\nOnly the listed solution indices are available. "
                            "If no solution is listed, return solution_index=0."
                        )
        return tasks

    @staticmethod
    def _extract_json_object(text: str) -> dict[str, Any] | None:
        stripped = str(text).strip()
        fenced = re.fullmatch(
            r"```(?:json)?\s*(.*?)\s*```",
            stripped,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if fenced:
            stripped = fenced.group(1).strip()
        try:
            value = json.loads(stripped)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass

        decoder = json.JSONDecoder()
        objects: list[dict[str, Any]] = []
        for position, character in enumerate(stripped):
            if character != "{":
                continue
            try:
                value, _ = decoder.raw_decode(stripped[position:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                objects.append(value)
        if not objects:
            return None
        prediction_keys = {
            "skills",
            "skill_mastery",
            "estimated_skills",
            "solution_index",
            "predicted_solution_index",
            "rubric_scores",
            "semantic_scores",
            "student_response",
            "simulated_response",
            "generated_code",
        }
        # Prefer the last object with the strongest match to the requested
        # schema. This avoids selecting a nested rubric item from a valid JSON
        # object that is surrounded by explanatory text.
        return max(
            enumerate(objects),
            key=lambda item: (len(prediction_keys & item[1].keys()), item[0]),
        )[1]

    @staticmethod
    def _binary(value: Any) -> int:
        if isinstance(value, str):
            normalized = value.strip().casefold()
            if normalized in {"true", "mastered", "pass", "passed", "yes"}:
                return 1
            if normalized in {
                "false",
                "not mastered",
                "fail",
                "failed",
                "no",
            }:
                return 0
        try:
            return int(float(value) >= 0.5)
        except (TypeError, ValueError):
            return 0

    @classmethod
    def _score_mapping(
        cls,
        value: Any,
        *,
        id_fields: Sequence[str],
        score_fields: Sequence[str],
    ) -> dict[str, int]:
        if isinstance(value, Mapping):
            scores: dict[str, int] = {}
            for key, score in value.items():
                if isinstance(score, Mapping):
                    score = next(
                        (
                            score.get(field)
                            for field in score_fields
                            if score.get(field) is not None
                        ),
                        None,
                    )
                scores[str(key)] = cls._binary(score)
            return scores
        scores: dict[str, int] = {}
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            return scores
        for item in value:
            if not isinstance(item, Mapping):
                continue
            identifier = next(
                (item.get(field) for field in id_fields if item.get(field) is not None),
                None,
            )
            score = next(
                (
                    item.get(field)
                    for field in score_fields
                    if item.get(field) is not None
                ),
                None,
            )
            if identifier is not None:
                scores[str(identifier)] = cls._binary(score)
        return scores

    @classmethod
    def parse_prediction(
        cls,
        raw_response: str,
        question: Any,
        *,
        include_rubrics: bool = True,
    ) -> dict[str, Any]:
        """Parse one backend response into the common LLMKT prediction schema."""
        payload = cls._extract_json_object(raw_response)
        errors: list[str] = []
        if payload is None:
            payload = {}
            errors.append("No valid JSON object was found.")

        student_response = payload.get(
            "student_response",
            payload.get(
                "simulated_response",
                payload.get("generated_code", payload.get("answer", "")),
            ),
        )
        if not isinstance(student_response, str):
            student_response = str(student_response or "")
        if not student_response.strip():
            errors.append("student_response is missing or empty.")
        response_fields = {
            "student_response": student_response,
            "raw_response": str(raw_response),
            "token_usage": response_token_usage(raw_response),
        }
        if not include_rubrics:
            return {
                **response_fields,
                "parse_error": " ".join(errors) if errors else None,
            }

        raw_skills = payload.get(
            "skills",
            payload.get("skill_mastery", payload.get("estimated_skills", {})),
        )
        skill_scores = cls._score_mapping(
            raw_skills,
            id_fields=("skill_id", "id"),
            score_fields=("mastered", "score", "value"),
        )
        raw_rubrics = payload.get(
            "rubric_scores",
            payload.get("semantic_scores", payload.get("scores", {})),
        )
        rubric_scores = cls._score_mapping(
            raw_rubrics,
            id_fields=("rubric_id", "id", "criterion"),
            score_fields=("score", "correct", "value"),
        )

        candidates = sorted(
            {
                int(rubric.solution_index)
                for rubric in question.rubrics
                if getattr(rubric, "solution_index", None) is not None
                and int(rubric.solution_index) > 0
            }
        )
        try:
            solution_index = int(
                payload.get(
                    "solution_index",
                    payload.get("predicted_solution_index", payload.get("solution", 0)),
                )
                or 0
            )
        except (TypeError, ValueError):
            solution_index = 0
        if candidates and solution_index not in candidates:
            errors.append("solution_index is missing or is not a candidate solution.")
            solution_index = 0

        missing_skills = [
            str(skill_id)
            for skill_id in cls._question_skill_ids(question)
            if str(skill_id) not in skill_scores
        ]
        if missing_skills:
            errors.append(f"Missing skill predictions: {', '.join(missing_skills)}.")
        missing_rubrics = [
            str(rubric.id)
            for rubric in question.rubrics
            if str(rubric.id) not in rubric_scores
        ]
        if missing_rubrics:
            errors.append(f"Missing rubric predictions: {', '.join(missing_rubrics)}.")

        return {
            "skill_scores": skill_scores,
            "rubric_scores": rubric_scores,
            "solution_index": solution_index,
            **response_fields,
            "parse_error": " ".join(errors) if errors else None,
        }

    @staticmethod
    def _strip_code_fence(response: str) -> str:
        stripped = str(response).strip()
        match = re.fullmatch(
            r"```(?:java|python3?|py)?\s*(.*?)\s*```",
            stripped,
            flags=re.IGNORECASE | re.DOTALL,
        )
        return (match.group(1) if match else stripped).strip()

    @staticmethod
    def _solution_metrics(
        truth: list[int], prediction: list[int]
    ) -> tuple[float, float, float, float]:
        if not truth:
            return 0.0, 0.0, 0.0, 0.0
        true_tensor = torch.tensor(truth, dtype=torch.long)
        pred_tensor = torch.tensor(prediction, dtype=torch.long)
        return (
            float(true_tensor.eq(pred_tensor).float().mean().item()),
            float(
                precision_score(
                    true_tensor.numpy(),
                    pred_tensor.numpy(),
                    average="macro",
                    zero_division=0,
                )
            ),
            float(
                recall_score(
                    true_tensor.numpy(),
                    pred_tensor.numpy(),
                    average="macro",
                    zero_division=0,
                )
            ),
            float(
                f1_score(
                    true_tensor.numpy(),
                    pred_tensor.numpy(),
                    average="macro",
                    zero_division=0,
                )
            ),
        )

    @classmethod
    def _prediction_for_rubric(cls, parsed: Mapping[str, Any], rubric: Any) -> int:
        scores = parsed.get("rubric_scores", {})
        aliases = (
            str(rubric.id),
            str(getattr(rubric, "criterion", "") or ""),
        )
        for alias in aliases:
            if alias and alias in scores:
                return int(scores[alias])
        return 0

    @classmethod
    def _skill_prediction(cls, parsed: Mapping[str, Any], skill_id: int) -> int:
        scores = parsed.get("skill_scores", {})
        return int(scores.get(str(skill_id), 0))

    def _annotate_serialized_predictions(
        self,
        tasks: Sequence[Mapping[str, Any]],
        *,
        prediction_start: int,
    ) -> None:
        by_key = {(str(task["uid"]), str(task["question"].id)): task for task in tasks}
        for row in self.predictions[prediction_start:]:
            task = by_key.get(
                (str(row.get("uid", "")), str(row.get("source_question_id", "")))
            )
            if task is None:
                continue
            parsed = task["parsed"]
            row.update(
                {
                    "predicted_solution_index": int(parsed["solution_index"]),
                    "simulated_response": parsed["student_response"],
                    "llm_raw_response": parsed["raw_response"],
                    "llm_generation_token_usage": parsed["token_usage"],
                    "llm_parse_error": parsed["parse_error"],
                }
            )

        tasks_by_student: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for task in tasks:
            parsed = task["parsed"]
            question = task["question"]
            skill_predictions = [
                {
                    "skill_id": skill_id,
                    "mastered": self._skill_prediction(parsed, skill_id),
                }
                for skill_id in self._question_skill_ids(question)
            ]
            tasks_by_student.setdefault(
                (str(task["uid"]), int(task["time_step"])), []
            ).append(
                {
                    "source_question_id": str(question.id),
                    "predicted_solution_index": int(parsed["solution_index"]),
                    "skill_predictions": skill_predictions,
                    "simulated_response": parsed["student_response"],
                    "llm_raw_response": parsed["raw_response"],
                    "llm_generation_token_usage": parsed["token_usage"],
                    "llm_parse_error": parsed["parse_error"],
                    **(
                        {
                            "solution_available": int(
                                task["event"].get("solution_index") or 0
                            )
                            in {r.solution_index for r in question.rubrics}
                        }
                        if task.get("incremental")
                        else {}
                    ),
                }
            )
        for (uid, time_step), task_payloads in tasks_by_student.items():
            student = self.student_predictions.get(uid)
            if student is None:
                continue
            for step in reversed(student.get("time_steps", [])):
                if int(step.get("time_step", -1)) == time_step:
                    step["llmkt_predictions"] = task_payloads
                    break

    def _code_generation_record(
        self,
        source_dataset: Any,
        batch: Mapping[str, Any],
        task: Mapping[str, Any],
        predicted_probabilities: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        # Rubrics below are reference metadata for the independent grader;
        # they are never passed to the norubric generation prompt or parser.
        include_rubrics = self.config.training.include_rubrics
        question = task.get("full_question", task["question"])
        parsed = task["parsed"]
        event = task["event"]
        try:
            true_solution = int(event.get("solution_index") or 0)
        except (TypeError, ValueError):
            true_solution = 0
        semantic_rubrics = [
            rubric
            for rubric in question.rubrics
            if getattr(rubric, "solution_index", None) is not None
        ]
        if include_rubrics and (true_solution <= 0 or not semantic_rubrics):
            return None

        predicted_solution = int(parsed["solution_index"]) if include_rubrics else 0
        predicted_rubrics: list[dict[str, Any]] = []
        all_rubrics: list[dict[str, Any]] = []
        ground_truth_rubrics: list[dict[str, Any]] = []
        observations = batch["observations"].detach().cpu()
        for rubric_index, rubric in enumerate(question.rubrics):
            solution_index = getattr(rubric, "solution_index", None)
            if solution_index is None:
                continue
            payload = {
                "criterion": str(getattr(rubric, "criterion", "") or rubric.id),
                "description": str(rubric.description),
                "solution_index": int(solution_index),
                "max_score": float(getattr(rubric, "max_score", 1.0)),
            }
            global_index = source_dataset.rubric_to_idx.get(
                f"{question.id}__{rubric_index}"
            )
            if global_index is None:
                continue
            if not include_rubrics or global_index in task["global_indices"]:
                all_rubrics.append(payload)
            if include_rubrics and int(solution_index) == predicted_solution:
                probability = float(
                    predicted_probabilities[
                        int(task["batch_index"]), int(global_index)
                    ].item()
                )
                predicted_rubrics.append(
                    {
                        **payload,
                        "predicted_probability": probability,
                        "predicted_score": int(probability >= 0.5),
                    }
                )
            if int(solution_index) == true_solution:
                ground_truth_rubrics.append(
                    {
                        **payload,
                        "score": int(
                            observations[
                                int(task["batch_index"]),
                                int(task["time_step"]),
                                int(global_index),
                            ].item()
                        ),
                    }
                )

        schema_dataset = source_dataset.dataset
        skill_by_id = self._skill_lookup(schema_dataset) if include_rubrics else {}
        skills = [
            {
                "skill_id": skill_id,
                "name": str(getattr(skill_by_id.get(skill_id), "name", "")),
                "description": str(
                    getattr(skill_by_id.get(skill_id), "description", "")
                ),
                "mastery_probability": float(self._skill_prediction(parsed, skill_id)),
            }
            for skill_id in (
                self._question_skill_ids(question) if include_rubrics else []
            )
        ]
        simulated_response = str(parsed["student_response"])
        return {
            "uid": str(task["uid"]),
            "student_index": int(task["student_index"]),
            "time_step": int(task["time_step"]),
            "source_question_id": str(question.id),
            "question": str(question.content),
            "true_solution_index": true_solution,
            **(
                {
                    "student_skill_state": skills,
                    "predicted_solution_index": predicted_solution,
                    "predicted_solution_probability": float(predicted_solution > 0),
                    "predicted_rubric_scores": predicted_rubrics,
                }
                if include_rubrics
                else {}
            ),
            "semantic_rubrics": all_rubrics,
            "ground_truth_rubric_scores": ground_truth_rubrics,
            "ground_truth_testcase_scores": event.get("testcase_rubric_scores"),
            "ground_truth_testcase_score": event.get("testcase_score"),
            "ground_truth_code": str(event.get("answer_text", "")),
            "generated_code": self._strip_code_fence(simulated_response),
            "llm_raw_generation": parsed["raw_response"],
            "llm_generation_token_usage": parsed["token_usage"],
            "llm_parse_error": parsed["parse_error"],
        }

    def _save_generated_codes(self, records: Sequence[Mapping[str, Any]]) -> None:
        path = self.output_dir / GENERATED_CODES_FILENAME
        payload = {
            "status": "generated",
            "llm_model": self.config.generation_llm.model_name,
            "generation_llm_model": self.config.generation_llm.model_name,
            "test_grading_llm_model": None,
            "grading_llm_model": None,
            "metrics": {},
            "llm_token_usage": (self.metrics or {}).get(
                "llm_token_usage", submission_token_usage(records)
            ),
            "submissions": [dict(record) for record in records],
        }
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)
            file.write("\n")
        logger.info("LLMKT generated responses saved to %s.", path)

    def _response_cache_key(
        self,
        task: Mapping[str, Any],
        *,
        max_tokens: int | None,
        temperature: float | None,
    ) -> str:
        """Return a stable fingerprint for one LLMKT generation request."""
        request = {
            "model_name": str(self.config.generation_llm.model_name),
            "backend": str(getattr(self.config.generation_llm, "backend", "")),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "uid": str(task["uid"]),
            "time_step": int(task["time_step"]),
            "source_question_id": str(task["question"].id),
            "prompt": str(task["prompt"]),
        }
        parser_name, template_kwargs = vllm_reasoning_settings(
            self.config.generation_llm
        )
        if parser_name or template_kwargs:
            request["reasoning_parser"] = parser_name
            request["chat_template_kwargs"] = template_kwargs
            request["reasoning_protocol"] = "vllm-0.29-token-parser-v1"
        serialized = json.dumps(
            request,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @property
    def _response_cache_path(self) -> Path:
        return self.output_dir / LLM_RESPONSE_CACHE_FILENAME

    def _load_response_cache(self) -> dict[str, dict[str, Any]]:
        """Load previously completed LLM requests from the output directory."""
        path = self._response_cache_path
        if not path.is_file():
            return {}
        try:
            with path.open(encoding="utf-8") as file:
                payload = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Could not load LLMKT response cache {path}: {exc}"
            ) from exc

        if not isinstance(payload, Mapping):
            raise ValueError(f"LLMKT response cache {path} must contain an object.")
        if payload.get("version") != LLM_RESPONSE_CACHE_VERSION:
            raise ValueError(
                f"Unsupported LLMKT response cache version in {path}: "
                f"{payload.get('version')!r}."
            )
        entries = payload.get("responses")
        if not isinstance(entries, Mapping):
            raise ValueError(
                f"LLMKT response cache {path} must contain a responses object."
            )

        cache: dict[str, dict[str, Any]] = {}
        for key, entry in entries.items():
            if not isinstance(key, str) or not isinstance(entry, Mapping):
                raise ValueError(f"LLMKT response cache {path} has an invalid entry.")
            raw_response = entry.get("raw_response")
            if not isinstance(raw_response, str):
                raise ValueError(
                    f"LLMKT response cache {path} entry {key!r} has no string "
                    "raw_response."
                )
            cache[key] = dict(entry)
        logger.info("Loaded %d cached LLMKT responses from %s.", len(cache), path)
        return cache

    def _save_response_cache(
        self,
        cache: Mapping[str, Mapping[str, Any]],
    ) -> None:
        """Atomically checkpoint completed LLM requests."""
        path = self._response_cache_path
        temporary_path = path.with_name(f".{path.name}.tmp")
        payload = {
            "version": LLM_RESPONSE_CACHE_VERSION,
            "responses": {key: dict(value) for key, value in cache.items()},
        }
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)
            file.write("\n")
        os.replace(temporary_path, path)

    def _responses_for_tasks(
        self,
        tasks: Sequence[Mapping[str, Any]],
        cache: dict[str, dict[str, Any]],
        llm_client: Any | None,
    ) -> tuple[list[str], Any | None]:
        """Reuse cached responses and checkpoint each newly inferred batch."""
        batch_size, max_tokens, temperature = llm_call_config(
            self.config.generation_llm,
            len(tasks),
        )
        request_keys = [
            self._response_cache_key(
                task,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            for task in tasks
        ]
        missing_indices = [
            index for index, key in enumerate(request_keys) if key not in cache
        ]
        cached_count = len(tasks) - len(missing_indices)
        if cached_count:
            logger.info(
                "Reusing %d cached LLMKT response(s); %d request(s) remain.",
                cached_count,
                len(missing_indices),
            )

        created_client = False
        if missing_indices and llm_client is None:
            llm_client = self.llm_client_factory(
                self.config.generation_llm,
                purpose="LLMKT evaluation",
            )
            configure_token_usage_logging(
                llm_client, self.output_dir, phase="generation"
            )
            created_client = True

        try:
            starts = range(0, len(missing_indices), batch_size)
            for start in tqdm(starts, desc="LLMKT predictions"):
                batch_indices = missing_indices[start : start + batch_size]
                prompt_batch = [str(tasks[index]["prompt"]) for index in batch_indices]
                raw_responses = call_llm(
                    llm_client,
                    prompt_batch,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                for index, raw_response in zip(batch_indices, raw_responses):
                    task = tasks[index]
                    cache[request_keys[index]] = {
                        "uid": str(task["uid"]),
                        "time_step": int(task["time_step"]),
                        "source_question_id": str(task["question"].id),
                        "raw_response": raw_response,
                        "token_usage": response_token_usage(raw_response),
                    }
                self._save_response_cache(cache)
                logger.info(
                    "Cached %d new LLMKT response(s); cache now contains %d at %s.",
                    len(batch_indices),
                    len(cache),
                    self._response_cache_path,
                )
        except BaseException:
            # When construction happened in this helper, an exception prevents
            # the caller from receiving the client to close in its ``finally``.
            if created_client:
                close_llm_client(llm_client)
            raise

        return [
            LLMResponse(cache[key]["raw_response"], cache[key].get("token_usage"))
            for key in request_keys
        ], llm_client

    def evaluate(self, test_loader: torch.utils.data.DataLoader) -> None:
        """Run next-step LLM prediction over the held-out student trajectories."""
        source_dataset = self._source_dataset(test_loader)
        if source_dataset is None:
            raise TypeError("LLMKT requires a LIBKTDataset-backed test loader.")

        start_time = time.time()
        self.predictions = []
        self.student_predictions = {}
        semantic_truth: list[torch.Tensor] = []
        semantic_prediction: list[torch.Tensor] = []
        testcase_truth: list[torch.Tensor] = []
        testcase_prediction: list[torch.Tensor] = []
        joint_truth: list[torch.Tensor] = []
        joint_prediction: list[torch.Tensor] = []
        true_solutions: list[int] = []
        predicted_solutions: list[int] = []
        code_records: list[dict[str, Any]] = []
        prediction_count = 0
        first_encounters = 0
        discoveries: list[dict[str, Any]] = []
        parse_failures = 0
        prediction_usages: list[dict[str, int | None]] = []
        include_rubrics = self.config.training.include_rubrics
        llm_client: Any | None = None
        response_cache = self._load_response_cache()

        try:
            for batch in tqdm(test_loader, desc="Evaluating (LLMKT)"):
                observations = batch["observations"].detach().cpu()
                scored = self.evaluation_observed_mask(dict(batch)).detach().cpu()
                tasks = self._build_tasks(source_dataset, batch, scored)
                if include_rubrics and hasattr(
                    source_dataset.dataset, "incorub_initial_rows"
                ):
                    from ..data.incremental import discover_rows

                    for row, steps in enumerate(batch["metadata"]):
                        available = set(source_dataset.dataset.incorub_initial_rows)
                        index = int(batch["index"][row])
                        uid = str(source_dataset.dataset.students[index].student_id)
                        for t, events in enumerate(steps[: int(batch["length"][row])]):
                            new_rows = discover_rows(source_dataset, events, available)
                            if new_rows:
                                discoveries.append(
                                    {
                                        "uid": uid,
                                        "time_step": t,
                                        "rubric_rows": new_rows,
                                    }
                                )
                                available.update(new_rows)
                if not tasks:
                    continue
                raw_responses, llm_client = self._responses_for_tasks(
                    tasks,
                    response_cache,
                    llm_client,
                )

                if not include_rubrics:
                    for task, raw_response in zip(tasks, raw_responses):
                        parsed = self.parse_prediction(
                            raw_response, task["question"], include_rubrics=False
                        )
                        task["parsed"] = parsed
                        prediction_count += 1
                        parse_failures += int(parsed["parse_error"] is not None)
                        prediction_usages.append(parsed["token_usage"])
                        record = self._code_generation_record(
                            source_dataset, batch, task
                        )
                        if record is not None:
                            code_records.append(record)
                    continue

                predicted = torch.zeros_like(observations, dtype=torch.float32)
                visible_scored = scored.clone()
                tasks_by_time: dict[int, list[dict[str, Any]]] = {}
                for task, raw_response in zip(tasks, raw_responses):
                    question = task["question"]
                    parsed = self.parse_prediction(raw_response, question)
                    if task["incremental"]:
                        candidates = {
                            int(r.solution_index)
                            for r in question.rubrics
                            if r.solution_index
                        }
                        if parsed["solution_index"] not in candidates:
                            parsed["solution_index"] = 0
                        hidden = set(task["full_global_indices"]) - set(
                            task["global_indices"]
                        )
                        for index in hidden:
                            visible_scored[
                                int(task["batch_index"]), int(task["time_step"]), index
                            ] = False
                    prediction_usages.append(parsed["token_usage"])
                    task["parsed"] = parsed
                    prediction_count += 1
                    parse_failures += int(parsed["parse_error"] is not None)
                    tasks_by_time.setdefault(int(task["time_step"]), []).append(task)
                    for rubric, global_index in zip(
                        question.rubrics, task["global_indices"]
                    ):
                        predicted[
                            int(task["batch_index"]),
                            int(task["time_step"]),
                            int(global_index),
                        ] = float(self._prediction_for_rubric(parsed, rubric))

                serialization_batch = dict(batch)
                serialization_batch["mask"] = (~visible_scored).detach().cpu()
                rubric_is_testcase = batch.get("rubric_is_testcase")
                if rubric_is_testcase is None:
                    testcase_rows = torch.zeros(
                        observations.shape[-1], dtype=torch.bool
                    )
                else:
                    testcase_rows = rubric_is_testcase.detach().cpu().bool()
                    if testcase_rows.ndim > 1:
                        testcase_rows = testcase_rows[0]

                for time_step in sorted(tasks_by_time):
                    active_tasks = tasks_by_time[time_step]
                    prediction_start = len(self.predictions)
                    predicted_at_time = predicted[:, time_step, :]
                    self.append_prediction_rows(
                        test_loader,
                        serialization_batch,
                        time_step,
                        predicted_at_time,
                    )
                    for task in active_tasks:
                        if not task["incremental"]:
                            continue
                        student_record = self._student_record(
                            source_dataset, int(task["student_index"]), split="test"
                        )
                        if not any(
                            step["time_step"] == time_step
                            for step in student_record["time_steps"]
                        ):
                            student_record["time_steps"].append(
                                {"time_step": time_step, "rubric_scores": []}
                            )
                    self._annotate_serialized_predictions(
                        active_tasks,
                        prediction_start=prediction_start,
                    )

                    semantic_mask = visible_scored[
                        :, time_step, :
                    ] & ~testcase_rows.unsqueeze(0)
                    if bool(semantic_mask.any()):
                        semantic_truth.append(
                            observations[:, time_step, :].float()[semantic_mask]
                        )
                        semantic_prediction.append(predicted_at_time[semantic_mask])
                    testcase_mask = visible_scored[
                        :, time_step, :
                    ] & testcase_rows.unsqueeze(0)
                    if bool(testcase_mask.any()):
                        testcase_truth.append(
                            observations[:, time_step, :].float()[testcase_mask]
                        )
                        testcase_prediction.append(predicted_at_time[testcase_mask])

                    for task in active_tasks:
                        event = task["event"]
                        parsed = task["parsed"]
                        try:
                            true_solution = int(event.get("solution_index") or 0)
                        except (TypeError, ValueError):
                            true_solution = 0
                        if true_solution > 0:
                            if task["incremental"]:
                                available_solutions = {
                                    r.solution_index for r in task["question"].rubrics
                                }
                                first_encounters += int(
                                    true_solution not in available_solutions
                                )
                            predicted_solution = int(parsed["solution_index"])
                            true_solutions.append(true_solution)
                            predicted_solutions.append(predicted_solution)
                            question = task["full_question"]
                            true_indices = [
                                source_dataset.rubric_to_idx[
                                    f"{question.id}__{rubric_index}"
                                ]
                                for rubric_index, rubric in enumerate(question.rubrics)
                                if getattr(rubric, "solution_index", None)
                                == true_solution
                                and f"{question.id}__{rubric_index}"
                                in source_dataset.rubric_to_idx
                                and bool(
                                    scored[
                                        int(task["batch_index"]),
                                        time_step,
                                        source_dataset.rubric_to_idx[
                                            f"{question.id}__{rubric_index}"
                                        ],
                                    ]
                                )
                            ]
                            if true_indices:
                                truth = observations[
                                    int(task["batch_index"]),
                                    time_step,
                                    true_indices,
                                ].float()
                                pred = predicted_at_time[
                                    int(task["batch_index"]), true_indices
                                ]
                                joint_truth.append(truth)
                                joint_prediction.append(
                                    pred
                                    if predicted_solution == true_solution
                                    else torch.zeros_like(pred)
                                )

                        record = self._code_generation_record(
                            source_dataset,
                            batch,
                            task,
                            predicted_at_time,
                        )
                        if record is not None:
                            code_records.append(record)
        finally:
            close_llm_client(llm_client)

        self.metrics = {
            "llmkt_prediction_count": prediction_count,
            "llmkt_parse_failure_count": parse_failures,
            "evaluation_seconds": time.time() - start_time,
            "llm_token_usage": {
                "generation": summarize_token_usage(prediction_usages),
                "grading": summarize_token_usage([]),
                "total": summarize_token_usage(prediction_usages),
            },
        }
        if not include_rubrics:
            save_evaluation_inputs(code_records, self.output_dir)
            self._save_generated_codes(code_records)
            logger.info(
                "LLMKT code-only evaluation complete: %d generations, "
                "%d parse failures. Run generated-code evaluation to score submissions.",
                prediction_count,
                parse_failures,
            )
            return

        y_true = (
            torch.cat(semantic_truth)
            if semantic_truth
            else torch.empty(0, dtype=torch.float32)
        )
        y_pred = (
            torch.cat(semantic_prediction)
            if semantic_prediction
            else torch.empty(0, dtype=torch.float32)
        )
        self.metrics.update(compute_metrics(y_true, y_pred, verbose=False))
        if hasattr(source_dataset.dataset, "incorub_initial_rows"):
            self.metrics["incremental_first_encounter_count"] = first_encounters
            self.metrics["rubric_count"] = int(y_true.numel())
            self.metrics["joint_count"] = sum(
                int(value.numel()) for value in joint_truth
            )
            self.metrics["incremental_discovery_count"] = len(discoveries)
            (self.output_dir / "incremental_discoveries.json").write_text(
                json.dumps(discoveries, indent=2) + "\n"
            )
        solution_accuracy, solution_precision, solution_recall, solution_f1 = (
            self._solution_metrics(true_solutions, predicted_solutions)
        )
        joint_metrics = compute_metrics(
            (
                torch.cat(joint_truth)
                if joint_truth
                else torch.empty(0, dtype=torch.float32)
            ),
            (
                torch.cat(joint_prediction)
                if joint_prediction
                else torch.empty(0, dtype=torch.float32)
            ),
            verbose=False,
        )
        self.metrics.update(
            {
                "solution_accuracy": solution_accuracy,
                "solution_balanced_accuracy": compute_solution_balanced_accuracy(
                    true_solutions, predicted_solutions
                ),
                "solution_precision": solution_precision,
                "solution_recall": solution_recall,
                "solution_f1": solution_f1,
                "joint_accuracy": joint_metrics["accuracy"],
                "joint_balanced_accuracy": joint_metrics["balanced_accuracy"],
                "joint_precision": joint_metrics["precision"],
                "joint_recall": joint_metrics["recall"],
                "joint_f1": joint_metrics["f1"],
                "joint_auc": joint_metrics["auc"],
            }
        )
        if bool(getattr(self.config.training, "include_testcase_scores", False)):
            testcase_y_true = (
                torch.cat(testcase_truth)
                if testcase_truth
                else torch.empty(0, dtype=torch.float32)
            )
            testcase_y_pred = (
                torch.cat(testcase_prediction)
                if testcase_prediction
                else torch.empty(0, dtype=torch.float32)
            )
            self.metrics.update(
                compute_testcase_metrics(testcase_y_true, testcase_y_pred)
            )
            self.metrics["testcase_count"] = int(testcase_y_true.numel())

        save_evaluation_inputs(code_records, self.output_dir)
        self._save_generated_codes(code_records)
        logger.info(
            "LLMKT evaluation complete: %d predictions, %d parse failures, "
            "rubric accuracy %.4f, solution accuracy %.4f.",
            prediction_count,
            parse_failures,
            self.metrics["accuracy"],
            self.metrics["solution_accuracy"],
        )


__all__ = ["LLMKTEvaluator", "LLM_RESPONSE_CACHE_FILENAME"]
