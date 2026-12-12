"""Causal solution/rubric layouts for experiments tagged ``_incorub``."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, Iterable

from .dataset import resolve_split_indices
from .schema import Dataset


def is_incremental(config: Any) -> bool:
    return "_incorub" in str(config.exp_name).lower()


def rubric_view(
    dataset: Dataset, rows: Iterable[int], *, students: bool = False
) -> Dataset:
    """Select rubric rows, retaining question/student IDs and source row provenance."""
    selected = set(rows)
    view = copy.copy(dataset)
    view.questions = []
    local_rows: dict[str, list[int]] = {}
    source_rows = []
    cursor = 0
    for question in dataset.questions:
        local = [i for i in range(len(question.rubrics)) if cursor + i in selected]
        local_rows[question.id] = local
        source_rows.extend(cursor + i for i in local)
        view.questions.append(
            replace(question, rubrics=[question.rubrics[i] for i in local])
        )
        cursor += len(question.rubrics)
    view.incorub_source_layout = getattr(dataset, "incorub_source_layout", dataset)
    previous_rows = getattr(dataset, "incorub_source_rows", list(range(cursor)))
    view.incorub_source_rows = [previous_rows[i] for i in source_rows]
    if students:
        view.students = [
            replace(
                student,
                time_steps=[
                    replace(
                        step,
                        responses=[
                            replace(
                                response,
                                rubric_scores=[
                                    response.rubric_scores[i]
                                    for i in local_rows[response.question_id]
                                    if i < len(response.rubric_scores)
                                ],
                            )
                            for response in step.responses
                        ],
                    )
                    for step in student.time_steps
                ],
            )
            for student in dataset.students
        ]
    return view


def prepare_incremental_dataset(
    dataset: Dataset, config: Any, **split_kwargs: Any
) -> Dataset:
    """Reindex solutions stably and return the train/validation-only rubric view.

    The full reordered layout is retained outside the model for test targets.
    Coverage uses the same split, horizon, and first-response-per-question rule
    as the tensor encoder. A rubric with no solution (e.g. a testcase) stays
    available throughout.
    """
    train, valid, test = resolve_split_indices(dataset, **split_kwargs)
    known: dict[str, set[int]] = {question.id: set() for question in dataset.questions}
    horizon = config.data.max_time_steps
    for index in train + valid:
        seen = set()
        for step in dataset.students[index].time_steps:
            if step.t < 0 or (horizon != -1 and step.t >= horizon):
                continue
            for response in step.responses:
                key = (step.t, response.question_id)
                if key in seen:
                    continue
                seen.add(key)
                solution = int(response.solution_index or 0)
                if solution > 0:
                    known[response.question_id].add(solution)

    source = copy.copy(dataset)
    source.questions = list(dataset.questions)
    permutations = {}
    mappings = {}
    initial_rows = []
    source_rows = []
    source_cursor = 0
    cursor = 0
    questions = []
    for question in dataset.questions:
        candidates = sorted(
            {
                int(r.solution_index)
                for r in question.rubrics
                if r.solution_index is not None and r.solution_index > 0
            }
        )
        unknown_labels = known[question.id] - set(candidates)
        if unknown_labels:
            raise ValueError(
                f"Undefined solutions for {question.id}: {sorted(unknown_labels)}"
            )
        order = [s for s in candidates if s in known[question.id]]
        order += [s for s in candidates if s not in known[question.id]]
        mapping = {old: new for new, old in enumerate(order, 1)}
        mappings[question.id] = mapping
        permutation = sorted(
            range(len(question.rubrics)),
            key=lambda i: (
                mapping.get(question.rubrics[i].solution_index, len(mapping) + 1),
                i,
            ),
        )
        permutations[question.id] = permutation
        rubrics = [
            replace(
                question.rubrics[i],
                solution_index=mapping.get(
                    question.rubrics[i].solution_index,
                    question.rubrics[i].solution_index,
                ),
            )
            for i in permutation
        ]
        questions.append(replace(question, rubrics=rubrics))
        for new_local, old_local in enumerate(permutation):
            source_rows.append(source_cursor + old_local)
            solution = question.rubrics[old_local].solution_index
            if not solution or solution in known[question.id]:
                initial_rows.append(cursor + new_local)
        cursor += len(rubrics)
        source_cursor += len(rubrics)
    dataset.questions = questions
    for student in dataset.students:
        for step in student.time_steps:
            for response in step.responses:
                permutation = permutations[response.question_id]
                response.rubric_scores = [
                    response.rubric_scores[i]
                    for i in permutation
                    if i < len(response.rubric_scores)
                ]
                response.solution_index = mappings[response.question_id].get(
                    response.solution_index, response.solution_index
                )
    dataset.incorub_source_layout = source
    dataset.incorub_source_rows = source_rows
    dataset.incorub_initial_rows = initial_rows
    dataset.incorub_manifest = {
        "solution_index_mapping": {
            qid: {str(k): v for k, v in mapping.items()}
            for qid, mapping in mappings.items()
        },
        "rubric_source_rows": source_rows,
        "initial_rubric_rows": initial_rows,
        "student_splits": {"train": train, "valid": valid, "test": test},
        "discovery_scope": "student",
        "prediction_before_discovery": True,
    }
    training_view = rubric_view(dataset, initial_rows, students=True)
    training_view.incorub_full_dataset = dataset
    return training_view


def discover_rows(
    source: Any, events: Iterable[dict], active_rows: Iterable[int]
) -> list[int]:
    """Return the rubric rows revealed by completed events, in full-layout order."""
    active = set(active_rows)
    discovered = set()
    for event in events:
        question = source.dataset.question_by_id(str(event.get("question_id", "")))
        if question is None:
            continue
        solution = int(event.get("solution_index") or 0)
        if solution <= 0:
            continue
        for i, rubric in enumerate(question.rubrics):
            row = source.rubric_to_idx[f"{question.id}__{i}"]
            if rubric.solution_index == solution and row not in active:
                discovered.add(row)
    return sorted(discovered)
