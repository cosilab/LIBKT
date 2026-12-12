from __future__ import annotations

import torch

from libkt.data.dataset import LIBKTDataset, scored_rubric_mask
from libkt.data.schema import Dataset
from libkt.evaluation.pykt_evaluator import PyKTEvaluator
from libkt.evaluation.metrics import compute_metrics, compute_testcase_metrics
from libkt.model.baselines.pykt import (
    Interaction,
    SequenceRecord,
    _evaluate_dense_concept_time_steps,
    _export_pykt_data,
)


def _dataset_with_irregular_steps() -> Dataset:
    return Dataset.from_dict(
        "irregular",
        {
            "skills": [{"id": 0, "name": "skill"}],
            "questions": [
                {
                    "id": "q1",
                    "content": "question",
                    "skill_ids": [0],
                    "rubrics": [
                        {"id": "r0", "description": "r0", "skill_ids": [0]},
                        {"id": "r1", "description": "r1", "skill_ids": [0]},
                    ],
                }
            ],
            "students": [
                {
                    "student_id": "student",
                    # Deliberately sparse and out of storage order.  The later
                    # duplicate at t=0 must be ignored by both model paths.
                    "time_steps": [
                        {
                            "t": 3,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "late",
                                    "rubric_scores": [0, 1],
                                }
                            ],
                        },
                        {
                            "t": 0,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "first",
                                    "rubric_scores": [1, 0],
                                },
                                {
                                    "question_id": "q1",
                                    "answer_text": "duplicate",
                                    "rubric_scores": [0, 1],
                                },
                            ],
                        },
                    ],
                }
            ],
        },
    )


def test_pykt_training_export_is_exact_dbn_tensor_view(tmp_path) -> None:
    dataset = _dataset_with_irregular_steps()
    encoded = LIBKTDataset(dataset, max_time_steps=-1)
    export = _export_pykt_data(
        dataset,
        output_dir=tmp_path,
        split_indices={"train": [0]},
        libkt_dataset=encoded,
    )

    length = encoded.lengths[0]
    expected = []
    for time_step in range(length):
        for rubric_index in (
            torch.nonzero(~encoded.masks[0][time_step], as_tuple=False)
            .flatten()
            .tolist()
        ):
            expected.append(
                (
                    time_step,
                    rubric_index,
                    int(encoded.observations[0][time_step, rubric_index].item()),
                )
            )

    actual = [
        (item.time_step, item.question_idx, item.response)
        for item in export.train_records[0].interactions
    ]
    assert encoded.lengths[0] == 4
    assert actual == expected


def test_pykt_metrics_use_every_dbn_groundtruth_cell_after_t0(tmp_path) -> None:
    dataset = Dataset.from_dict(
        "cold_start",
        {
            "skills": [{"id": 0, "name": "skill"}],
            "questions": [
                {
                    "id": "q1",
                    "content": "question",
                    "skill_ids": [0],
                    "rubrics": [
                        {"id": "r0", "description": "r0", "skill_ids": [0]},
                        {"id": "r1", "description": "r1", "skill_ids": [0]},
                    ],
                }
            ],
            "students": [
                {
                    "student_id": "student",
                    "time_steps": [
                        {"t": 0, "responses": []},
                        {
                            "t": 1,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "answer",
                                    "rubric_scores": [1, 0],
                                }
                            ],
                        },
                    ],
                }
            ],
        },
    )
    encoded = LIBKTDataset(dataset, max_time_steps=-1)
    export = _export_pykt_data(
        dataset,
        output_dir=tmp_path,
        split_indices={"test": [0]},
        libkt_dataset=encoded,
    )

    class MustNotRunWithoutHistory(torch.nn.Module):
        def forward(self, concepts, responses):  # noqa: ANN001
            raise AssertionError("Cold-start targets have no PyKT history")

    metrics, rows = _evaluate_dense_concept_time_steps(
        MustNotRunWithoutHistory(),
        export.test_records,
        device=torch.device("cpu"),
    )

    scored = scored_rubric_mask(
        ~encoded.masks[0],
        encoded.solution_indices[0],
        encoded.rubric_solution_indices,
    )
    expected_keys = {
        (time_step, rubric_index)
        for time_step in range(1, encoded.lengths[0])
        for rubric_index in torch.nonzero(scored[time_step], as_tuple=False)
        .flatten()
        .tolist()
    }
    actual_keys = {(row["time_step"], row["question_idx"]) for row in rows}

    assert actual_keys == expected_keys == {(1, 0), (1, 1)}
    assert metrics == compute_metrics(
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.5, 0.5]),
    )


def test_pykt_solution_candidates_do_not_enter_rubric_metrics() -> None:
    def interaction(
        rubric_index: int,
        *,
        time_step: int,
        response: int,
        solution: int,
        selected: bool,
    ) -> Interaction:
        return Interaction(
            question_idx=rubric_index,
            concept_idx=rubric_index,
            concept_indices=(rubric_index,),
            response=response,
            timestamp=time_step * 1000 + rubric_index,
            use_time=0,
            rubric_key=f"q1__{rubric_index}",
            source_question_id="q1",
            rubric_index=rubric_index,
            student_id="student",
            time_step=time_step,
            response_solution_index=1,
            rubric_solution_index=solution,
            selected_rubric=selected,
        )

    record = SequenceRecord(
        split="test",
        fold=-1,
        uid="student",
        interactions=[
            interaction(0, time_step=0, response=1, solution=1, selected=True),
            interaction(0, time_step=1, response=1, solution=1, selected=True),
            interaction(1, time_step=1, response=0, solution=1, selected=True),
            interaction(2, time_step=1, response=0, solution=2, selected=False),
        ],
    )

    class ConstantDKT(torch.nn.Module):
        def forward(self, concepts, responses):  # noqa: ANN001
            del responses
            scores = torch.tensor([0.9, 0.7, 0.95], device=concepts.device)
            return scores.expand(*concepts.shape, -1)

    metrics, rows = _evaluate_dense_concept_time_steps(
        ConstantDKT(),
        [record],
        device=torch.device("cpu"),
        include_solution_candidates=True,
    )

    assert len(rows) == 3
    assert metrics == compute_metrics(
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.9, 0.7]),
    )


def test_pykt_testcase_metrics_are_separate_from_semantic_metrics() -> None:
    def interaction(
        rubric_index: int,
        *,
        time_step: int,
        response: int,
        is_testcase: bool = False,
    ) -> Interaction:
        return Interaction(
            question_idx=rubric_index,
            concept_idx=rubric_index,
            concept_indices=(rubric_index,),
            response=response,
            timestamp=time_step * 1000 + rubric_index,
            use_time=0,
            rubric_key=f"q1__{rubric_index}",
            source_question_id="q1",
            rubric_index=rubric_index,
            student_id="student",
            time_step=time_step,
            selected_rubric=True,
            is_testcase=is_testcase,
        )

    record = SequenceRecord(
        split="test",
        fold=-1,
        uid="student",
        interactions=[
            interaction(0, time_step=0, response=1),
            interaction(0, time_step=1, response=1),
            interaction(1, time_step=1, response=0),
            interaction(2, time_step=1, response=1, is_testcase=True),
        ],
    )

    class ConstantDKT(torch.nn.Module):
        def forward(self, concepts, responses):  # noqa: ANN001
            del responses
            scores = torch.tensor([0.9, 0.7, 0.2], device=concepts.device)
            return scores.expand(*concepts.shape, -1)

    metrics, rows = _evaluate_dense_concept_time_steps(
        ConstantDKT(),
        [record],
        device=torch.device("cpu"),
        include_testcase_scores=True,
    )

    expected = compute_metrics(
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.9, 0.7]),
    )
    expected.update(
        compute_testcase_metrics(
            torch.tensor([1.0]),
            torch.tensor([0.2]),
        )
    )
    assert metrics == expected
    assert [row["is_testcase"] for row in rows] == [False, False, True]


def test_pykt_solution_and_joint_metrics_use_fixed_rationality_softmax() -> None:
    rows = [
        {
            "split": "test",
            "uid": "student",
            "time_step": 1,
            "source_question_id": "q1",
            "rubric_index": 0,
            "true": 1,
            "pred_prob": 0.9,
            "solution_index": 1,
            "response_solution_index": 1,
        },
        {
            "split": "test",
            "uid": "student",
            "time_step": 1,
            "source_question_id": "q1",
            "rubric_index": 1,
            "true": 0,
            "pred_prob": 0.7,
            "solution_index": 1,
            "response_solution_index": 1,
        },
        {
            "split": "test",
            "uid": "student",
            "time_step": 1,
            "source_question_id": "q1",
            "rubric_index": 2,
            "true": 0,
            "pred_prob": 0.95,
            "solution_index": 2,
            "response_solution_index": 1,
        },
    ]

    metrics, selected_rows = PyKTEvaluator._solution_and_joint_metrics(rows)
    expected_probability = torch.softmax(
        torch.tensor([0.8, 0.95], dtype=torch.float64), dim=0
    )[1]

    assert metrics["solution_accuracy"] == 0.0
    assert metrics["solution_balanced_accuracy"] == 0.0
    assert metrics["solution_f1"] == 0.0
    assert metrics["joint_accuracy"] == 0.5
    assert len(selected_rows) == 2
    assert {row["solution_index"] for row in selected_rows} == {1}
    assert all(row["predicted_solution"] == 2 for row in selected_rows)
    assert all(
        row["predicted_solution_probability"] == expected_probability.item()
        for row in selected_rows
    )
