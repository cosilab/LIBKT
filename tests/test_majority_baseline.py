from __future__ import annotations

import json
from collections import Counter

import pytest
import torch
from torch.utils.data import DataLoader, Subset

from libkt.config import ExperimentConfig
from libkt.data.dataset import LIBKTDataset, libkt_collate
from libkt.data.schema import Dataset
from libkt.evaluation.evaluator import build_evaluator
from libkt.inference.trainer import build_trainer
from libkt.model import build_model, configured_model_names
from libkt.model.baselines.majority import (
    MajorityBaseline,
    MajorityEvaluator,
    MajorityTrainer,
)


def _dataset() -> Dataset:
    return Dataset.from_dict(
        "majority_test",
        {
            "skills": [{"id": 0, "name": "Skill"}],
            "questions": [
                {
                    "id": "q1",
                    "content": "Question",
                    "skill_ids": [0],
                    "rubrics": [
                        {
                            "id": "q1_s1",
                            "description": "solution 1",
                            "skill_ids": [0],
                            "solution_index": 1,
                        },
                        {
                            "id": "q1_s2",
                            "description": "solution 2",
                            "skill_ids": [0],
                            "solution_index": 2,
                        },
                    ],
                }
            ],
            "students": [
                {
                    "student_id": "train_1",
                    "time_steps": [
                        {
                            "t": 0,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "a",
                                    "rubric_scores": [0, 1],
                                    "solution_index": 2,
                                }
                            ],
                        },
                        {
                            "t": 1,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "b",
                                    "rubric_scores": [0, 1],
                                    "solution_index": 2,
                                }
                            ],
                        },
                    ],
                },
                {
                    "student_id": "train_2",
                    "time_steps": [
                        {
                            "t": 0,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "c",
                                    "rubric_scores": [1, 0],
                                    "solution_index": 1,
                                }
                            ],
                        }
                    ],
                },
                {
                    "student_id": "test",
                    "time_steps": [
                        {
                            "t": 0,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "history",
                                    "rubric_scores": [1, 0],
                                    "solution_index": 1,
                                }
                            ],
                        },
                        {
                            "t": 1,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "target",
                                    "rubric_scores": [0, 1],
                                    "solution_index": 2,
                                }
                            ],
                        },
                    ],
                },
            ],
        },
    )


def _loaders() -> tuple[DataLoader, DataLoader]:
    encoded = LIBKTDataset(_dataset(), max_time_steps=-1)
    train_loader = DataLoader(
        Subset(encoded, [0, 1]),
        batch_size=2,
        shuffle=False,
        collate_fn=libkt_collate,
    )
    test_loader = DataLoader(
        Subset(encoded, [2]),
        batch_size=1,
        shuffle=False,
        collate_fn=libkt_collate,
    )
    return train_loader, test_loader


def test_majority_fits_rubric_mode_and_samples_available_solutions(
    monkeypatch,
) -> None:
    train_loader, _ = _loaders()
    model = MajorityBaseline(num_rubrics=2)

    model.fit(train_loader)

    # Only the selected solution rubric is scored: train labels are 1, 1, 1.
    assert model.rubric_counts == {1: 3}
    assert model.majority_rubric_label == 1
    assert model.majority_solution_by_question == {"q1": 2}

    seen_candidates: list[list[int]] = []

    def choose_first(candidates: list[int]) -> int:
        seen_candidates.append(candidates)
        return candidates[0]

    monkeypatch.setattr(
        "libkt.model.baselines.majority.random.choice",
        choose_first,
    )
    assert model.predict_solution("q1", [2, 1, 2]) == 1
    assert seen_candidates == [[1, 2]]
    assert model.solution_probability("q1", 1, [1, 2]) == pytest.approx(0.5)


def test_majority_evaluator_emits_shared_baseline_metrics_and_predictions(
    tmp_path,
    monkeypatch,
) -> None:
    train_loader, test_loader = _loaders()
    config = ExperimentConfig(exp_name="majority_test")
    config.training.device = "cpu"
    config.training.method = "MLE"
    model = MajorityBaseline(num_rubrics=2)
    model.fit(train_loader)
    monkeypatch.setattr(
        "libkt.model.baselines.majority.random.choice",
        lambda candidates: candidates[-1],
    )

    evaluator = MajorityEvaluator(config, model, output_dir=tmp_path)
    evaluator.evaluate(test_loader)
    evaluator.save_metrics()
    evaluator.save_predictions()
    model.save_parameters(tmp_path)

    assert evaluator.metrics is not None
    assert {
        "accuracy",
        "balanced_accuracy",
        "auc",
        "precision",
        "recall",
        "f1",
        "log_loss",
        "solution_accuracy",
        "solution_balanced_accuracy",
        "solution_precision",
        "solution_recall",
        "solution_f1",
        "joint_accuracy",
        "joint_balanced_accuracy",
        "joint_precision",
        "joint_recall",
        "joint_f1",
        "joint_auc",
    } <= evaluator.metrics.keys()
    assert evaluator.metrics["accuracy"] == pytest.approx(1.0)
    assert evaluator.metrics["solution_accuracy"] == pytest.approx(1.0)
    assert evaluator.metrics["solution_balanced_accuracy"] == pytest.approx(1.0)
    assert evaluator.metrics["joint_accuracy"] == pytest.approx(1.0)
    assert len(evaluator.predictions) == 1
    assert evaluator.predictions[0]["time_step"] == 1
    assert evaluator.predictions[0]["pred_prob"] == 1.0
    assert evaluator.predictions[0]["predicted_solution"] == 2
    assert evaluator.predictions[0]["predicted_solution_probability"] == 0.5

    statistics = json.loads(
        (tmp_path / "majority_statistics.json").read_text(encoding="utf-8")
    )
    assert statistics["majority_rubric_label"] == 1
    assert statistics["majority_solution_by_question"] == {"q1": 2}


def test_majority_is_available_through_normal_factories(tmp_path) -> None:
    schema_dataset = _dataset()
    config = ExperimentConfig(exp_name="majority_test")
    config.training.device = "cpu"
    config.training.method = "MLE"

    assert configured_model_names("majority") == ["Majority"]
    model = build_model(
        "Majority",
        config,
        schema_dataset,
        qmatrix=None,
        skill_graph={},
        priors={},
    )

    assert isinstance(model, MajorityBaseline)
    assert isinstance(build_trainer(config, model, tmp_path), MajorityTrainer)
    assert isinstance(build_evaluator(config, model, tmp_path), MajorityEvaluator)


def test_majority_rubric_ties_are_deterministic() -> None:
    model = MajorityBaseline(num_rubrics=1)
    model.rubric_counts.update({0: 2, 1: 2})
    model.majority_rubric_label = 0
    model.solution_counts = {"q1": Counter({1: 2, 2: 2})}
    model.majority_solution_by_question = {"q1": 1}
    model.global_solution_counts = Counter({1: 2, 2: 2})
    model.global_majority_solution = 1
    model.fitted = True

    assert model.majority_rubric_label == 0
