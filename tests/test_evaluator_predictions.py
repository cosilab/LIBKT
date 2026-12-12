from __future__ import annotations

import csv
import json

import pytest
import torch
from torch.utils.data import DataLoader

from libkt.config import ExperimentConfig
from libkt.data.dataset import LIBKTDataset, libkt_collate
from libkt.data.schema import Dataset
from libkt.evaluation.mle_evaluator import MLEEvaluator
from libkt.model.dbn import LIBKTModel


def _tiny_sequence_dataset() -> Dataset:
    return Dataset.from_dict(
        "tiny_eval",
        {
            "skills": [
                {"id": 0, "name": "A", "description": "A"},
                {"id": 1, "name": "B", "description": "B"},
            ],
            "questions": [
                {
                    "id": "q1",
                    "content": "q1",
                    "skill_ids": [0, 1],
                    "rubrics": [
                        {"id": "q1_r0", "description": "r0", "skill_ids": [0]},
                        {"id": "q1_r1", "description": "r1", "skill_ids": [1]},
                    ],
                },
                {
                    "id": "q2",
                    "content": "q2",
                    "skill_ids": [0],
                    "rubrics": [
                        {"id": "q2_r0", "description": "r0", "skill_ids": [0]},
                    ],
                },
            ],
            "students": [
                {
                    "student_id": "s1",
                    "time_steps": [
                        {
                            "t": 0,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "a0",
                                    "rubric_scores": [1, 0],
                                }
                            ],
                        },
                        {
                            "t": 1,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "a1",
                                    "rubric_scores": [0, 1],
                                }
                            ],
                        },
                    ],
                }
            ],
        },
    )


def _tiny_solution_dataset() -> Dataset:
    return Dataset.from_dict(
        "tiny_solution_eval",
        {
            "skills": [
                {"id": 0, "name": "A"},
                {"id": 1, "name": "B"},
            ],
            "questions": [
                {
                    "id": "q1",
                    "content": "q1",
                    "skill_ids": [0, 1],
                    "rubrics": [
                        {
                            "id": "s1_r0",
                            "description": "solution 1 rubric 0",
                            "skill_ids": [0],
                            "solution_index": 1,
                        },
                        {
                            "id": "s1_r1",
                            "description": "solution 1 rubric 1",
                            "skill_ids": [1],
                            "solution_index": 1,
                        },
                        {
                            "id": "s2_r0",
                            "description": "solution 2 rubric 0",
                            "skill_ids": [0, 1],
                            "solution_index": 2,
                        },
                    ],
                }
            ],
            "students": [
                {
                    "student_id": "s1",
                    "time_steps": [
                        {
                            "t": 0,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "solution 1",
                                    "rubric_scores": [1, 0, 0],
                                    "solution_index": 1,
                                }
                            ],
                        },
                        {
                            "t": 1,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "solution 2",
                                    "rubric_scores": [0, 0, 1],
                                    "solution_index": 2,
                                }
                            ],
                        },
                    ],
                }
            ],
        },
    )


def _tiny_model() -> LIBKTModel:
    priors = {
        "discrimination": torch.tensor([0.7, 1.1, 0.9]),
        "difficulty": torch.tensor([-0.2, 0.3, 0.1]),
        "guessing": torch.tensor([-2.2, -1.8, -2.0]),
        "slipping": torch.tensor([-2.0, -1.7, -1.9]),
        "prior": torch.tensor([[-0.6, 0.2]]),
        "beta": torch.tensor([[-1.1, -0.4]]),
        "eta": torch.tensor([[-2.3, -2.0]]),
        "gamma": {},
    }
    return LIBKTModel(
        num_students=1,
        num_skills=2,
        num_rubrics=3,
        qmatrix=torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        skill_graph={},
        priors=priors,
        device=torch.device("cpu"),
    )


def test_mle_evaluator_saves_student_step_predictions(tmp_path) -> None:
    config = ExperimentConfig(exp_name="tiny_eval")
    config.training.device = "cpu"
    config.training.method = "MLE"
    config.training.test_num_epochs = 0

    dataset = LIBKTDataset(_tiny_sequence_dataset(), max_time_steps=-1)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=libkt_collate,
    )
    evaluator = MLEEvaluator(config, _tiny_model(), output_dir=tmp_path)

    evaluator.evaluate(loader)
    evaluator.save_predictions()

    student_payload = json.loads((tmp_path / "student_predictions.json").read_text())
    assert [student["uid"] for student in student_payload["students"]] == ["s1"]
    student = student_payload["students"][0]
    assert len(student["time_steps"]) == 1

    step = student["time_steps"][0]
    assert step["time_step"] == 1
    assert len(step["rubric_scores"]) == 2
    assert {rubric["rubric_key"] for rubric in step["rubric_scores"]} == {
        "q1__0",
        "q1__1",
    }
    assert len(step["skill_posterior_probability"]) == 2
    assert set(step["student_parameters"]) == {"prior", "beta", "eta", "gamma"}
    assert all("probabilities" in rubric for rubric in step["rubric_scores"])

    predictions_payload = json.loads((tmp_path / "predictions.json").read_text())
    assert predictions_payload["predictions"][0]["uid"] == "s1"
    assert len(predictions_payload["predictions"]) == 2
    assert len(student_payload["rubrics"]) == 3


def test_mle_evaluator_uses_forward_emissions_for_local_baselines(tmp_path) -> None:
    from libkt.model.baselines.bkt import BayesianKnowledgeTracing

    config = ExperimentConfig(exp_name="tiny_eval")
    config.training.device = "cpu"
    config.training.method = "MLE"
    config.training.test_num_epochs = 0

    dataset = LIBKTDataset(_tiny_sequence_dataset(), max_time_steps=-1)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=libkt_collate,
    )
    model = BayesianKnowledgeTracing(
        num_students=1,
        num_skills=2,
        num_rubrics=3,
        device=torch.device("cpu"),
    )
    evaluator = MLEEvaluator(config, model, output_dir=tmp_path)

    evaluator.evaluate(loader)

    assert evaluator.metrics is not None
    assert evaluator.predictions


def test_mle_solution_prediction_uses_fixed_rationality_softmax() -> None:
    records = MLEEvaluator._predict_solution_records(
        predicted_rubric_scores=torch.tensor([[0.9, 0.7, 0.95]]),
        observed=torch.ones((1, 3), dtype=torch.bool),
        solution_indices=torch.ones((1, 3), dtype=torch.long),
        question_indices=torch.zeros((1, 3), dtype=torch.long),
        rubric_solution_indices=torch.tensor([[1, 1, 2]], dtype=torch.long),
    )
    expected_probability = torch.softmax(torch.tensor([0.8, 0.95]), dim=0)[1]

    assert len(records) == 1
    assert records[0]["predicted_solution"] == 2
    assert records[0]["predicted_probability"] == pytest.approx(
        expected_probability.item()
    )


@pytest.mark.parametrize("model_name", ["BKT", "DBKT", "IRT"])
def test_local_baselines_compute_solution_and_joint_metrics(
    tmp_path,
    model_name,
) -> None:
    from libkt.model import build_model

    config = ExperimentConfig(exp_name="tiny_solution_eval")
    config.training.device = "cpu"
    config.training.method = "MLE"
    config.training.test_num_epochs = 0

    schema_dataset = _tiny_solution_dataset()
    dataset = LIBKTDataset(schema_dataset, max_time_steps=-1)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=libkt_collate,
    )
    model = build_model(
        model_name,
        config,
        schema_dataset,
        qmatrix=torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.5, 0.5],
            ]
        ),
        skill_graph={},
        priors={},
    )
    evaluator = MLEEvaluator(config, model, output_dir=tmp_path / model_name)

    evaluator.evaluate(loader)

    assert evaluator.metrics is not None
    assert {
        "solution_accuracy",
        "solution_balanced_accuracy",
        "solution_f1",
        "joint_accuracy",
        "joint_balanced_accuracy",
        "joint_f1",
        "joint_auc",
    } <= evaluator.metrics.keys()
    assert len(evaluator.predictions) == 1
    assert evaluator.predictions[0]["solution_index"] == 2
    assert "predicted_solution" in evaluator.predictions[0]
    assert "predicted_solution_probability" in evaluator.predictions[0]
    if model_name == "BKT":
        # BKT emits one shared probability for every rubric, so the sorted
        # solution tie resolves to solution 1 while the truth is solution 2.
        assert evaluator.metrics["solution_accuracy"] == 0.0
        assert evaluator.metrics["solution_balanced_accuracy"] == 0.0
        assert evaluator.metrics["joint_accuracy"] == 0.0


def test_save_predictions_writes_model_specific_extra_columns(tmp_path) -> None:
    config = ExperimentConfig(exp_name="tiny_eval")
    evaluator = MLEEvaluator(config, _tiny_model(), output_dir=tmp_path)
    evaluator.predictions = [
        {
            "split": "test",
            "uid": "s1",
            "time_step": 1,
            "source_question_id": "q1",
            "rubric_index": 0,
            "question_rubric_idx": 0,
            "rubric_key": "q1__0",
            "question_idx": 0,
            "concept_idx": 2,
            "concept_indices": [2, 3],
            "true": 1,
            "pred_prob": 0.75,
        }
    ]

    evaluator.save_predictions()

    with open(tmp_path / "predictions.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert rows[0]["rubric_key"] == "q1__0"
    assert rows[0]["question_idx"] == "0"
    assert rows[0]["concept_idx"] == "2"
    assert rows[0]["concept_indices"] == "[2, 3]"
