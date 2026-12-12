"""
PyTorch-compatible dataset and data-loading utilities.

This module converts the JSON-backed :class:`~libkt.data.schema.Dataset` into
PyTorch tensors that can be fed directly into the Bayesian knowledge-tracing pipeline.

The key tensor produced per student is a *flat observation matrix* of shape
``(T, max_rubrics)`` where each entry is a binary rubric score (0 / 1) or
-1 for *missing* (question not answered at that time step).
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import Subset
from torch.utils.data._utils.collate import default_collate

from .schema import Dataset, Question

logger = logging.getLogger(__name__)

PREDEFINED_SPLIT_DATASETS = {
    "csedm",
    "foundationalassist",
    "codeworkouts19",
    "falconcode62",
}

AnswerEvent = Dict[str, Any]
_RAGGED_METADATA_KEYS = ("metadata",)


# ---------------------------------------------------------------------------
# Build a global rubric index
# ---------------------------------------------------------------------------


def _build_rubric_index(questions: List[Question]) -> Tuple[Dict[str, int], int]:
    """Assign every (question_id, rubric_idx) pair a unique integer index.

    Returns:
        rubric_to_idx:  Mapping ``"<question_id>__<rubric_local_idx>" → global_idx``.
        total_rubrics:  Total number of distinct rubric slots across all questions.
    """
    rubric_to_idx: Dict[str, int] = {}
    idx = 0
    for q in questions:
        for r_local, _ in enumerate(q.rubrics):
            key = f"{q.id}__{r_local}"
            rubric_to_idx[key] = idx
            idx += 1
    return rubric_to_idx, idx


def selected_rubric_mask(
    observed: torch.Tensor,
    solution_indices: torch.Tensor,
    rubric_solution_indices: torch.Tensor,
) -> torch.Tensor:
    """Return observed rubrics belonging to each response's selected solution.

    ``observed`` and ``solution_indices`` may be ``(B, R)`` or ``(B, T, R)``.
    Static rubric-solution metadata may be ``(R,)`` or ``(B, R)``.
    """
    if rubric_solution_indices.ndim == 1:
        rubric_solution_indices = rubric_solution_indices.unsqueeze(0)
    while rubric_solution_indices.ndim < solution_indices.ndim:
        rubric_solution_indices = rubric_solution_indices.unsqueeze(1)
    return (
        observed & solution_indices.gt(0) & solution_indices.eq(rubric_solution_indices)
    )


def scored_rubric_mask(
    observed: torch.Tensor,
    solution_indices: torch.Tensor | None = None,
    rubric_solution_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the rubric cells used as supervised ground truth.

    Most datasets score every observed rubric.  Datasets with positive
    rubric-to-solution annotations (currently CodeWorkout) score only the
    rubrics belonging to the response's selected solution.  Keeping this
    policy next to the tensor encoder gives DBN and baseline evaluators one
    shared definition of an evaluation datapoint.
    """
    observed = observed.bool()
    if solution_indices is None or rubric_solution_indices is None:
        return observed
    if not bool(rubric_solution_indices.gt(0).any()):
        return observed
    annotations = rubric_solution_indices
    if annotations.ndim == 1:
        annotations = annotations.unsqueeze(0)
    while annotations.ndim < solution_indices.ndim:
        annotations = annotations.unsqueeze(1)
    selected = selected_rubric_mask(
        observed,
        solution_indices,
        rubric_solution_indices,
    )
    return (observed & ~annotations.gt(0)) | selected


def testcase_rubric_mask(
    observed: torch.Tensor,
    rubric_is_testcase: torch.Tensor | None,
) -> torch.Tensor:
    """Return observed cells explicitly tagged as testcase-score targets."""
    observed = observed.bool()
    if rubric_is_testcase is None:
        return torch.zeros_like(observed)
    testcase_rows = rubric_is_testcase.to(device=observed.device, dtype=torch.bool)
    if testcase_rows.ndim == 1:
        testcase_rows = testcase_rows.unsqueeze(0)
    while testcase_rows.ndim < observed.ndim:
        testcase_rows = testcase_rows.unsqueeze(1)
    return observed & testcase_rows


# ---------------------------------------------------------------------------
# PyTorch dataset
# ---------------------------------------------------------------------------


class LIBKTDataset(TorchDataset):
    """Wraps a :class:`~libkt.data.schema.Dataset` as a PyTorch Dataset.

    Each sample corresponds to a single **student** and contains:

    * ``observations``  – ``LongTensor (T, total_rubrics)`` with values in
      ``{0, 1, -1}``.  ``-1`` denotes a rubric that was not observed at
      the given time step.
    * ``mask``          – ``BoolTensor (T, total_rubrics)`` where ``True``
      indicates a *missing* observation excluded from the likelihood.
    * ``length``        – integer, the actual number of time steps for this
      student (before padding).
    * ``metadata``      – list of length ``T``. Each item is a list of response
      dictionaries containing ``question_id``, ``answer_text``, ``rubric_scores``,
      optional overall ``score``, ``testcase_rubric_scores`` and
      ``testcase_score``, and ``t`` for answers observed at that time step.

    Parameters:
        dataset:         Parsed :class:`Dataset` object.
        max_time_steps:  Pad / truncate all students to this length.
                         If set to ``-1``, use the full (untruncated) horizon
                         inferred from the dataset.
        student_indices: Optionally encode only these global student indices;
                         other indices retain empty trajectories. Used for
                         separate incremental train and test rubric layouts.
    """

    def __init__(
        self,
        dataset: Dataset,
        max_time_steps: int = 50,
        *,
        student_indices: set[int] | None = None,
    ) -> None:
        super().__init__()
        self.dataset = dataset
        self.requested_max_time_steps = max_time_steps
        self.max_time_steps = self._resolve_max_time_steps(max_time_steps)

        # Build global rubric index
        self.rubric_to_idx, self.total_rubrics = _build_rubric_index(dataset.questions)

        # Pre-materialise the question lookup
        self._qid_to_question: Dict[str, Question] = {
            q.id: q for q in dataset.questions
        }

        # Pre-compute tensor representation for every student
        self.observations: List[torch.Tensor] = []
        self.masks: List[torch.Tensor] = []
        self.lengths: List[int] = []
        self.answer_events: List[List[List[AnswerEvent]]] = []
        self.solution_indices: List[torch.Tensor] = []

        rubric_question_indices = torch.full(
            (self.total_rubrics,), -1, dtype=torch.long
        )
        rubric_solution_indices = torch.full(
            (self.total_rubrics,), -1, dtype=torch.long
        )
        rubric_is_testcase = torch.zeros(self.total_rubrics, dtype=torch.bool)
        for question_index, question in enumerate(dataset.questions):
            for rubric_index, rubric in enumerate(question.rubrics):
                global_index = self.rubric_to_idx[f"{question.id}__{rubric_index}"]
                rubric_question_indices[global_index] = question_index
                rubric_is_testcase[global_index] = (
                    str(getattr(rubric, "rubric_type", "semantic")).lower()
                    == "testcase"
                )
                solution_index = getattr(rubric, "solution_index", None)
                if solution_index is not None:
                    rubric_solution_indices[global_index] = int(solution_index)
        self.rubric_question_indices = rubric_question_indices
        self.rubric_solution_indices = rubric_solution_indices
        self.rubric_is_testcase = rubric_is_testcase

        for index, student in enumerate(dataset.students):
            if student_indices is not None and index not in student_indices:
                # Keep global student IDs without duplicating dense trajectories
                # that belong to the other incremental rubric layout.
                self.observations.append(
                    torch.empty((0, self.total_rubrics), dtype=torch.long)
                )
                self.masks.append(
                    torch.empty((0, self.total_rubrics), dtype=torch.bool)
                )
                self.lengths.append(0)
                self.answer_events.append([])
                self.solution_indices.append(
                    torch.empty((0, self.total_rubrics), dtype=torch.long)
                )
                continue
            obs, mask, length, answer_events, solution_indices = self._encode_student(
                student
            )
            self.observations.append(obs)
            self.masks.append(mask)
            self.lengths.append(length)
            self.answer_events.append(answer_events)
            self.solution_indices.append(solution_indices)

    # ------------------------------------------------------------------
    # Encoding helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _student_horizon(student) -> int:
        """Return a robust horizon estimate for one student trajectory."""
        if not student.time_steps:
            return 0

        max_t = max((step.t for step in student.time_steps), default=-1)
        return max(len(student.time_steps), max_t + 1)

    def _resolve_max_time_steps(self, max_time_steps: int) -> int:
        """Resolve ``max_time_steps`` into an effective positive horizon."""
        if max_time_steps == -1:
            inferred_max = max(
                (self._student_horizon(student) for student in self.dataset.students),
                default=0,
            )
            effective_max = max(1, inferred_max)
            logger.info(
                "max_time_steps=-1; using inferred full horizon T=%d.",
                effective_max,
            )
            return effective_max

        if max_time_steps <= 0:
            raise ValueError("max_time_steps must be a positive integer or -1.")

        return max_time_steps

    def _encode_student(
        self,
        student,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        int,
        List[List[AnswerEvent]],
        torch.Tensor,
    ]:
        """Encode a single student record into tensors.

        Returns:
            obs:           Long tensor of shape ``(max_T, total_rubrics)``
            mask:          Bool tensor of shape ``(max_T, total_rubrics)``
            length:        Actual number of time steps.
            answer_events: Time-indexed response metadata.
        """
        # ``length`` is a time-index horizon, not the number of stored rows.
        # Sparse trajectories such as t=0,t=3 therefore have length four.
        # This keeps every encoded observation inside the horizon consumed by
        # DBN training/evaluation and by downstream baseline exports.
        student_max_steps = min(
            self._student_horizon(student),
            self.max_time_steps,
        )

        obs = torch.full(
            (self.max_time_steps, self.total_rubrics), -1, dtype=torch.long
        )
        mask = torch.ones((self.max_time_steps, self.total_rubrics), dtype=torch.bool)
        solution_indices = torch.full(
            (self.max_time_steps, self.total_rubrics), -1, dtype=torch.long
        )
        answer_events: List[List[AnswerEvent]] = [
            [] for _ in range(self.max_time_steps)
        ]
        encoded_question_steps: set[tuple[int, str]] = set()

        for step in student.time_steps:
            t = step.t
            if t < 0 or t >= student_max_steps:
                continue
            for resp in step.responses:
                q = self._qid_to_question.get(resp.question_id)
                if q is None:
                    logger.warning(
                        "Unknown question_id=%s for student=%s, skipping.",
                        resp.question_id,
                        student.student_id,
                    )
                    continue
                # Multiple submissions for the same question can occur within a
                # CodeWorkout time step. Responses are ordered chronologically,
                # so retain the first submission and ignore later ones.
                question_step = (t, q.id)
                if question_step in encoded_question_steps:
                    continue
                encoded_question_steps.add(question_step)

                rubric_scores = [int(score) for score in resp.rubric_scores]
                response_solution = getattr(resp, "solution_index", None)
                answer_events[t].append(
                    {
                        "t": t,
                        "question_id": resp.question_id,
                        "question": q,
                        "answer_text": str(resp.answer_text),
                        "rubric_scores": rubric_scores,
                        "solution_index": response_solution,
                        "testcase_rubric_scores": getattr(
                            resp,
                            "testcase_rubric_scores",
                            None,
                        ),
                        "testcase_score": getattr(resp, "testcase_score", None),
                        "score": getattr(resp, "score", None),
                    }
                )
                for r_local, score in enumerate(rubric_scores):
                    key = f"{q.id}__{r_local}"
                    idx = self.rubric_to_idx.get(key)
                    if idx is not None:
                        rubric_solution = getattr(
                            q.rubrics[r_local], "solution_index", None
                        )
                        if (
                            rubric_solution is not None
                            and response_solution is not None
                            and int(response_solution) <= 0
                        ):
                            # A zero CodeWorkout solution means that semantic
                            # annotations are unavailable. A separately tagged
                            # testcase target can still be observed.
                            continue
                        obs[t, idx] = int(score)
                        mask[t, idx] = False  # observed → not missing
                        if (
                            rubric_solution is not None
                            and response_solution is not None
                        ):
                            solution_indices[t, idx] = int(response_solution)

        return obs, mask, student_max_steps, answer_events, solution_indices

    def _answer_events_for_index(self, index: int) -> List[List[AnswerEvent]]:
        """Return a defensive copy of a student's time-indexed answer metadata."""
        return [
            [dict(event) for event in events_at_t]
            for events_at_t in self.answer_events[index]
        ]

    # ------------------------------------------------------------------
    # PyTorch Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.observations)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        metadata = self._answer_events_for_index(index)
        return {
            "index": torch.tensor(index, dtype=torch.long),
            "observations": self.observations[index],
            "mask": self.masks[index],
            "length": torch.tensor(self.lengths[index], dtype=torch.long),
            "metadata": metadata,
            "solution_indices": self.solution_indices[index],
            "rubric_question_indices": self.rubric_question_indices,
            "rubric_solution_indices": self.rubric_solution_indices,
            "rubric_is_testcase": self.rubric_is_testcase,
        }


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def libkt_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate tensors normally while preserving ragged answer metadata.

    ``metadata`` can contain a variable number of responses per time step, so
    PyTorch's default collator cannot stack this field. This helper leaves
    ``metadata`` as a per-sample list.
    """
    if not batch:
        return {}

    tensor_batch = [
        {
            key: value
            for key, value in sample.items()
            if key not in _RAGGED_METADATA_KEYS
        }
        for sample in batch
    ]
    collated = default_collate(tensor_batch)

    for key in _RAGGED_METADATA_KEYS:
        if key in batch[0]:
            collated[key] = [sample[key] for sample in batch]

    return collated


def load_dataset(
    name: str,
    path: str | Path,
    filter_uninformative: bool = False,
    *,
    grading_llm_config: Any | None = None,
    grading_llm_client_factory: Callable[..., Any] | None = None,
    include_testcase_scores: bool = False,
) -> Dataset:
    """Load and parse the JSON dataset file.

    Parameters:
        name: Name of the dataset.
        path: Path to the JSON file.
        filter_uninformative: If True, filters out questions where all students
                              have the same score vector, and removes their
                              responses from the dataset.
        grading_llm_config: For CodeWorkout semantic data, the LLM used to
                            grade train/validation submissions. Its colocated
                            grading artifact is loaded when complete; otherwise
                            missing grades are generated and saved first. When
                            no grading model is configured, the semantic grades
                            embedded in the dataset file are used instead.
        grading_llm_client_factory: Injectable grading-client factory for tests.
        include_testcase_scores: If true, append each available CodeWorkout
            ``testcase_rubric_scores`` vector as individual binary targets.

    Returns:
        A fully parsed :class:`~libkt.data.schema.Dataset` instance.
    """
    path = Path(path)
    logger.info("Loading dataset from %s", path)
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if _has_codeworkout_semantic_rubrics(raw):
        normalized_name = "".join(
            character for character in str(name).casefold() if character.isalnum()
        )
        grading_model_name = str(getattr(grading_llm_config, "model_name", "") or "")
        if grading_model_name:
            from ..llm.grading import prepare_codeworkout_train_valid_grades

            prepare_codeworkout_train_valid_grades(
                raw,
                dataset_path=path,
                grading_llm_config=grading_llm_config,
                client_factory=grading_llm_client_factory,
                code_language="python" if "falconcode" in normalized_name else None,
            )
        else:
            _prepare_codeworkout_default_train_valid_grades(raw, path)
        raw = _normalise_codeworkout_semantic_data(
            raw,
            include_testcase_scores=include_testcase_scores,
        )

    original_questions = raw.get("questions", [])
    original_question_ids = [
        q["id"] for q in original_questions if isinstance(q, dict) and "id" in q
    ]
    original_question_num_rubrics = {
        q["id"]: len(q.get("rubrics", []))
        for q in original_questions
        if isinstance(q, dict) and "id" in q
    }
    uninformative_qids = set()

    if filter_uninformative:
        from collections import defaultdict

        question_scores = defaultdict(list)
        for student in raw.get("students", []):
            for step in student.get("time_steps", []):
                for response in step.get("responses", []):
                    q_id = response.get("question_id")
                    scores = response.get("rubric_scores")
                    if q_id is not None and scores is not None:
                        question_scores[q_id].append(tuple(scores))

        for q_id, scores_list in question_scores.items():
            if not scores_list:
                continue
            if all(score == scores_list[0] for score in scores_list):
                uninformative_qids.add(q_id)

        if uninformative_qids:
            logger.info(
                "Filtering out %d uninformative questions.", len(uninformative_qids)
            )
            raw["questions"] = [
                q
                for q in raw.get("questions", [])
                if q.get("id") not in uninformative_qids
            ]

            for student in raw.get("students", []):
                for step in student.get("time_steps", []):
                    step["responses"] = [
                        r
                        for r in step.get("responses", [])
                        if r.get("question_id") not in uninformative_qids
                    ]

    ds = Dataset.from_dict(name, raw)
    ds.original_question_ids = original_question_ids
    ds.original_question_num_rubrics = original_question_num_rubrics
    ds.removed_uninformative_question_ids = [
        qid for qid in original_question_ids if qid in uninformative_qids
    ]
    logger.info(
        "Loaded %d skills, %d questions, %d students.",
        ds.num_skills,
        ds.num_questions,
        ds.num_students,
    )
    return ds


def _has_codeworkout_semantic_rubrics(raw: Dict[str, Any]) -> bool:
    """Whether a raw dataset uses the CodeWorkout semantic-rubric schema."""
    return any(
        isinstance(question, dict)
        and ("semantic_rurbrics" in question or "semantic_rubrics" in question)
        for question in raw.get("questions", [])
    )


def _prepare_codeworkout_default_train_valid_grades(
    raw: Dict[str, Any],
    dataset_path: Path,
) -> None:
    """Filter train/valid trajectories using grades embedded in the dataset.

    A nonzero ``semantic_rubric_solution`` denotes a successfully graded
    response. For each train/validation student, retain the first such response
    per question, remove empty time steps, and renumber the remaining steps.

    Some unit-sized or converted CodeWorkout files are intentionally loaded
    without predefined split files. In that case the embedded grades are still
    normalised by :func:`_normalise_codeworkout_semantic_data`, but no students
    can safely be identified as train/validation students for filtering.
    """
    data_dir = str(dataset_path.parent)
    train_candidates = ["trainset.json", "train.json"]
    valid_candidates = [
        "validset.json",
        "valset.json",
        "validation.json",
        "valid.json",
        "devset.json",
    ]
    split_candidates = train_candidates + valid_candidates
    if not any(
        (dataset_path.parent / filename).is_file() for filename in split_candidates
    ):
        logger.debug(
            "No CodeWorkout train/validation split files found beside %s; "
            "using embedded semantic grades without trajectory filtering.",
            dataset_path,
        )
        return

    included_ids = _load_split_ids(
        data_dir,
        split_name="train",
        candidates=train_candidates,
    ) | _load_split_ids(
        data_dir,
        split_name="valid",
        candidates=valid_candidates,
    )

    selected_students = [
        student
        for student in raw.get("students", [])
        if str(student.get("student_id", "")) in included_ids
    ]
    selected_ids = {str(student.get("student_id", "")) for student in selected_students}
    missing_ids = included_ids - selected_ids
    if missing_ids:
        preview = ", ".join(repr(value) for value in sorted(missing_ids)[:5])
        raise ValueError(
            f"Dataset {dataset_path} is missing {len(missing_ids)} train/valid "
            f"student(s): {preview}."
        )

    responses_before = 0
    responses_after = 0
    for student in selected_students:
        retained_questions: set[str] = set()
        compacted_steps: List[Dict[str, Any]] = []
        for time_step in student.get("time_steps", []):
            retained_responses: List[Dict[str, Any]] = []
            for response in time_step.get("responses", []):
                responses_before += 1
                question_id = str(response.get("question_id", ""))
                solution_index = int(response.get("semantic_rubric_solution", 0) or 0)
                if solution_index != 0 and question_id not in retained_questions:
                    retained_responses.append(response)
                    retained_questions.add(question_id)
                    responses_after += 1
            if retained_responses:
                compacted_steps.append(
                    {"t": len(compacted_steps), "responses": retained_responses}
                )
        student["time_steps"] = compacted_steps

    logger.info(
        "No grading_llm configured; used embedded CodeWorkout grades for %d "
        "train/validation students and retained %d of %d responses.",
        len(selected_students),
        responses_after,
        responses_before,
    )


def _normalise_codeworkout_semantic_data(
    raw: Dict[str, Any],
    *,
    include_testcase_scores: bool = False,
) -> Dict[str, Any]:
    """Convert CodeWorkoutS19 to the generic semantic-rubric schema.

    CodeWorkout stores testcase rubrics in ``rubrics`` and solution-specific
    semantic criteria in the historically misspelled ``semantic_rurbrics`` key.
    By default this conversion replaces testcase rubrics with the flattened
    semantic solution criteria. With ``include_testcase_scores``, the original
    testcase rubrics and each response's aligned binary
    ``testcase_rubric_scores`` vector are appended after the semantic targets.
    The overall ``score`` is preserved as auxiliary metadata for LLMKT history
    prompts. The selected semantic solution remains explicit on each response
    so the solution-aware EM engine can mask non-selected criteria.
    """
    # ``raw`` has just been loaded for this call and is not shared with callers,
    # so normalize in place rather than duplicating the large submissions file.
    normalised = raw
    semantic_by_question: Dict[str, List[Dict[str, Any]]] = {}
    testcases_by_question: Dict[str, List[Dict[str, Any]]] = {}

    for question in normalised.get("questions", []):
        testcase_rubrics = question.get("rubrics", [])
        semantic_rubrics = question.pop(
            "semantic_rurbrics",
            question.pop("semantic_rubrics", []),
        )
        converted_rubrics: List[Dict[str, Any]] = []
        for rubric in semantic_rubrics:
            converted_rubrics.append(
                {
                    "id": str(rubric["id"]),
                    "description": str(rubric.get("description", "")),
                    "skill_ids": [int(skill) for skill in rubric.get("skill_ids", [])],
                    "solution_index": int(rubric["solution"]),
                    "criterion": str(rubric.get("criterion", "")),
                    "max_score": float(rubric.get("max_score", 1.0)),
                }
            )
        semantic_by_question[str(question["id"])] = list(converted_rubrics)
        converted_testcases: List[Dict[str, Any]] = []
        for testcase in testcase_rubrics:
            converted_testcase = {
                "id": str(testcase["id"]),
                "description": str(testcase.get("description", "")),
                "skill_ids": [int(skill) for skill in testcase.get("skill_ids", [])],
                "rubric_type": "testcase",
                "max_score": float(testcase.get("max_score", 1.0)),
            }
            for field_name in ("input", "expected"):
                if testcase.get(field_name) is not None:
                    converted_testcase[field_name] = str(testcase[field_name])
            converted_testcases.append(converted_testcase)
        testcases_by_question[str(question["id"])] = converted_testcases
        if include_testcase_scores:
            converted_rubrics.extend(converted_testcases)
        question["rubrics"] = converted_rubrics

    for student in normalised.get("students", []):
        for time_step in student.get("time_steps", []):
            converted_responses = []
            for response in time_step.get("responses", []):
                question_id = str(response.get("question_id", ""))
                semantic_rubrics = semantic_by_question.get(question_id, [])
                testcase_rubrics = testcases_by_question.get(question_id, [])
                solution_index = int(response.get("semantic_rubric_solution", 0) or 0)
                criterion_scores = response.get("semantic_rubric_scores") or {}
                raw_testcase_scores = response.get("testcase_rubric_scores")
                testcase_scores: List[int] = []
                if raw_testcase_scores is not None:
                    if not isinstance(raw_testcase_scores, list):
                        raise ValueError(
                            "CodeWorkout testcase_rubric_scores must be a list for "
                            f"question {question_id!r}."
                        )
                    if len(raw_testcase_scores) != len(testcase_rubrics):
                        raise ValueError(
                            "CodeWorkout testcase_rubric_scores must align with the "
                            f"question rubrics for {question_id!r}: got "
                            f"{len(raw_testcase_scores)}, expected "
                            f"{len(testcase_rubrics)}."
                        )
                    for testcase_index, raw_score in enumerate(raw_testcase_scores):
                        try:
                            numeric_score = float(raw_score)
                        except (TypeError, ValueError) as exc:
                            raise ValueError(
                                "CodeWorkout testcase rubric score must be binary for "
                                f"question {question_id!r}, testcase "
                                f"{testcase_index}: {raw_score!r}."
                            ) from exc
                        if numeric_score not in (0.0, 1.0):
                            raise ValueError(
                                "CodeWorkout testcase rubric score must be binary for "
                                f"question {question_id!r}, testcase "
                                f"{testcase_index}: {raw_score!r}."
                            )
                        testcase_scores.append(int(numeric_score))

                rubric_scores = []
                for rubric in semantic_rubrics:
                    if int(rubric["solution_index"]) == solution_index:
                        raw_score = criterion_scores.get(rubric["criterion"], 0)
                        rubric_scores.append(int(float(raw_score) > 0.0))
                    else:
                        rubric_scores.append(0)
                if include_testcase_scores and raw_testcase_scores is not None:
                    rubric_scores.extend(testcase_scores)

                testcase_score = (
                    sum(testcase_scores) / len(testcase_scores)
                    if testcase_scores
                    else None
                )

                converted_responses.append(
                    {
                        "question_id": question_id,
                        "answer_text": str(response.get("answer_text", "")),
                        "score": response.get("score"),
                        "rubric_scores": rubric_scores,
                        "solution_index": solution_index,
                        "testcase_rubric_scores": (
                            testcase_scores if raw_testcase_scores is not None else None
                        ),
                        "testcase_score": (
                            float(testcase_score)
                            if testcase_score is not None
                            else None
                        ),
                    }
                )
            time_step["responses"] = converted_responses

    return normalised


def random_split(
    dataset: Dataset,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """Randomly split students into training/validation/testing sets.

    Parameters:
    dataset:         Parsed dataset.
    train_ratio:     Fraction of students in the training set.
    valid_ratio:     Fraction of students in the validation set.
    test_ratio:      Fraction of students in the test set.
    random_seed:     Random seed for reproducible splits.
    """
    all_indices = list(range(dataset.num_students))
    return _random_split_indices(
        all_indices,
        train_ratio=train_ratio,
        valid_ratio=valid_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
    )


def _random_split_indices(
    indices: List[int],
    train_ratio: float,
    valid_ratio: float,
    test_ratio: float,
    random_seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    if train_ratio < 0 or valid_ratio < 0 or test_ratio < 0:
        raise ValueError("train/valid/test ratios must be non-negative.")

    total_ratio = train_ratio + valid_ratio + test_ratio
    if total_ratio <= 0:
        raise ValueError("At least one of train/valid/test ratios must be positive.")

    n = len(indices)
    gen = torch.Generator().manual_seed(random_seed)
    perm_positions = torch.randperm(n, generator=gen).tolist()
    shuffled = [indices[pos] for pos in perm_positions]

    norm_train = train_ratio / total_ratio
    norm_valid = valid_ratio / total_ratio

    train_split = int(n * norm_train)
    valid_split = int(n * norm_valid)

    train_indices = shuffled[:train_split]
    valid_indices = shuffled[train_split : train_split + valid_split]
    test_indices = shuffled[train_split + valid_split :]
    return train_indices, valid_indices, test_indices


def _subsample_indices(
    indices: List[int],
    fraction: float,
    random_seed: int,
) -> List[int]:
    if fraction <= 0.0 or fraction > 1.0:
        raise ValueError("mock_fraction must be in (0, 1].")

    if not indices or fraction == 1.0:
        return list(indices)

    keep_count = max(1, int(len(indices) * fraction))
    gen = torch.Generator().manual_seed(random_seed)
    sampled_positions = torch.randperm(len(indices), generator=gen).tolist()[
        :keep_count
    ]
    sampled = [indices[pos] for pos in sampled_positions]
    sampled.sort()
    return sampled


def _submission_count(dataset: Dataset, indices: List[int]) -> int:
    """Return the number of retained responses for a student split."""
    return sum(
        len(time_step.responses)
        for index in indices
        for time_step in dataset.students[index].time_steps
    )


def _load_split_ids(data_dir: str, split_name: str, candidates: List[str]) -> set[str]:
    """Load student IDs for a split from the first existing file candidate."""
    for filename in candidates:
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            continue

        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        if isinstance(raw, list):
            return {str(sid) for sid in raw}

        if isinstance(raw, dict):
            for key in ("student_ids", "students", "ids"):
                values = raw.get(key)
                if isinstance(values, list):
                    return {str(sid) for sid in values}

        raise ValueError(
            f"Unsupported {split_name} split format in {path}. "
            "Expected a JSON list or a dict with one of: "
            "student_ids/students/ids."
        )

    raise FileNotFoundError(
        f"Could not find {split_name} split file in {data_dir}. "
        f"Tried: {', '.join(candidates)}"
    )


def predefined_split(
    dataset: Dataset,
    data_dir: str,
    **_,
) -> Tuple[List[int], List[int], List[int]]:
    # Load predefined train/valid/test splits from the data directory.
    train_students = _load_split_ids(
        data_dir,
        split_name="train",
        candidates=["trainset.json", "train.json"],
    )
    valid_students = _load_split_ids(
        data_dir,
        split_name="valid",
        candidates=[
            "validset.json",
            "valset.json",
            "validation.json",
            "valid.json",
            "devset.json",
        ],
    )
    test_students = _load_split_ids(
        data_dir,
        split_name="test",
        candidates=["testset.json", "test.json"],
    )

    overlap_tv = train_students & valid_students
    overlap_tt = train_students & test_students
    overlap_vt = valid_students & test_students
    if overlap_tv or overlap_tt or overlap_vt:
        logger.warning(
            "Detected overlapping CSEDM split IDs: train∩valid=%d, train∩test=%d, valid∩test=%d",
            len(overlap_tv),
            len(overlap_tt),
            len(overlap_vt),
        )

    train_idx: List[int] = []
    valid_idx: List[int] = []
    test_idx: List[int] = []
    for idx, stu in enumerate(dataset.students):
        student_id = str(stu.student_id)
        if student_id in train_students:
            train_idx.append(idx)
        elif student_id in valid_students:
            valid_idx.append(idx)
        elif student_id in test_students:
            test_idx.append(idx)
        else:
            logger.warning(
                "Student ID %s not found in train/valid/test split! Skipping.",
                stu.student_id,
            )

    return train_idx, valid_idx, test_idx


def resolve_split_indices(
    dataset: Dataset, **kwargs
) -> Tuple[List[int], List[int], List[int]]:
    """Resolve the exact student splits without materializing observation tensors."""
    random_seed = kwargs.get("random_seed", 42)
    mock_run = kwargs.get("mock_run", False)
    mock_fraction = kwargs.get("mock_fraction", 0.1)

    dataset_name = "".join(
        character for character in dataset.name.lower() if character.isalnum()
    )
    if dataset_name in PREDEFINED_SPLIT_DATASETS:
        logger.info(
            "Using predefined train/valid/test split files for dataset '%s'.",
            dataset.name,
        )
        train_indices, valid_indices, test_indices = predefined_split(
            dataset,
            data_dir=kwargs.get("data_dir", ""),
        )

        if mock_run:
            original_train = len(train_indices)
            original_valid = len(valid_indices)
            original_test = len(test_indices)

            train_indices = _subsample_indices(
                train_indices,
                fraction=mock_fraction,
                random_seed=random_seed,
            )
            valid_indices = _subsample_indices(
                valid_indices,
                fraction=mock_fraction,
                random_seed=random_seed + 1,
            )
            test_indices = _subsample_indices(
                test_indices,
                fraction=mock_fraction,
                random_seed=random_seed + 2,
            )

            logger.info(
                "Mock run enabled: kept %.1f%% per predefined split "
                "(train %d→%d, valid %d→%d, test %d→%d).",
                mock_fraction * 100.0,
                original_train,
                len(train_indices),
                original_valid,
                len(valid_indices),
                original_test,
                len(test_indices),
            )
    else:
        train_ratio = kwargs.get("train_ratio", 0.8)
        valid_ratio = kwargs.get("valid_ratio", 0.1)
        test_ratio = kwargs.get("test_ratio", 0.1)
        logger.info(
            "Using random split (train=%.2f, valid=%.2f, test=%.2f, seed=%d).",
            train_ratio,
            valid_ratio,
            test_ratio,
            random_seed,
        )

        random_split_indices = list(range(dataset.num_students))
        if mock_run:
            random_split_indices = _subsample_indices(
                random_split_indices,
                fraction=mock_fraction,
                random_seed=random_seed,
            )
            logger.info(
                "Mock run enabled: sampled %d/%d students (%.1f%%) before random split.",
                len(random_split_indices),
                dataset.num_students,
                mock_fraction * 100.0,
            )

        train_indices, valid_indices, test_indices = _random_split_indices(
            random_split_indices,
            train_ratio=kwargs.get("train_ratio", 0.8),
            valid_ratio=kwargs.get("valid_ratio", 0.1),
            test_ratio=kwargs.get("test_ratio", 0.1),
            random_seed=random_seed,
        )
    return train_indices, valid_indices, test_indices


def build_dataloaders(
    dataset: Dataset,
    max_time_steps: int = 50,
    batch_size: int = 64,
    **kwargs,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/validation/test DataLoaders from a :class:`Dataset`.

    The split is done at the **student** level.

    Parameters:
        dataset:         Parsed dataset.
        train_ratio:     Fraction of students in the training set.
        valid_ratio:     Fraction of students in the validation set.
        test_ratio:      Fraction of students in the test set.
        max_time_steps:  Maximum time steps per student.
                         If ``-1``, all student time steps are kept.
        batch_size:      Mini-batch size.
        random_seed:     Random seed for reproducible splits.
        mock_run:        If True, use a 10% subset for fast debugging runs.
        mock_fraction:   Fraction of students to keep when ``mock_run=True``.

    Returns:
        train_loader, valid_loader, test_loader
    """
    train_indices, valid_indices, test_indices = resolve_split_indices(
        dataset, **kwargs
    )
    test_schema = getattr(dataset, "incorub_full_dataset", None)
    full_ds = LIBKTDataset(
        dataset,
        max_time_steps=max_time_steps,
        student_indices=(
            set(train_indices + valid_indices) if test_schema is not None else None
        ),
    )
    train_split = len(train_indices)
    valid_split = len(valid_indices)
    test_split = len(test_indices)
    shuffle_train = kwargs.get("shuffle_train", True)

    train_loader = DataLoader(
        Subset(full_ds, train_indices),
        batch_size=batch_size,
        shuffle=shuffle_train,
        drop_last=False,
        collate_fn=libkt_collate,
    )
    valid_loader = DataLoader(
        Subset(full_ds, valid_indices),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=libkt_collate,
    )
    test_ds = (
        LIBKTDataset(
            test_schema,
            max_time_steps=max_time_steps,
            student_indices=set(test_indices),
        )
        if test_schema is not None
        else full_ds
    )
    test_loader = DataLoader(
        Subset(test_ds, test_indices),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=libkt_collate,
    )

    logger.info(
        "DataLoaders ready — %d train / %d valid / %d test students.",
        train_split,
        valid_split,
        test_split,
    )
    logger.info(
        "Submission totals after filtering — train: %d, valid: %d, test: %d.",
        _submission_count(dataset, train_indices),
        _submission_count(dataset, valid_indices),
        _submission_count(dataset, test_indices),
    )
    return train_loader, valid_loader, test_loader
