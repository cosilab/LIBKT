from __future__ import annotations

import pytest
import torch

from libkt.config import ExperimentConfig
from libkt.evaluation.mle_evaluator import MLEEvaluator
from libkt.evaluation.pykt_evaluator import PyKTEvaluator
from libkt.inference.mle_trainer import MLETrainer
from libkt.inference.pykt_trainer import PyKTTrainer
from libkt.model.baselines.bkt import BayesianKnowledgeTracing
from libkt.model.baselines.dbkt import DynamicBayesianKnowledgeTracing
from libkt.model.baselines.irt import ItemResponseTheory
from libkt.model.baselines.pykt import PyKTKnowledgeTracing


@pytest.mark.parametrize(
    "model",
    [
        BayesianKnowledgeTracing(num_students=3, num_skills=2, num_rubrics=4),
        DynamicBayesianKnowledgeTracing(
            num_students=3,
            num_skills=2,
            num_rubrics=4,
        ),
        ItemResponseTheory(num_students=3, num_skills=2, num_rubrics=4),
        PyKTKnowledgeTracing(
            "dkt",
            sequence_length=3,
            num_students=3,
            num_skills=2,
            num_rubrics=4,
        ),
    ],
    ids=["bkt", "dbkt", "irt", "pykt"],
)
def test_baselines_have_no_student_solution_rationality_parameter(model) -> None:
    assert not hasattr(model, "solution_rationality")
    assert "solution_rationality" not in dict(model.named_parameters())
    assert "solution_rationality" not in model.state_dict()


@pytest.mark.parametrize(
    "model",
    [
        BayesianKnowledgeTracing(num_students=1, num_skills=2, num_rubrics=4),
        DynamicBayesianKnowledgeTracing(
            num_students=1,
            num_skills=2,
            num_rubrics=4,
            qmatrix=torch.tensor(
                [
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.0, 1.0],
                ]
            ),
        ),
        ItemResponseTheory(
            num_students=1,
            num_skills=2,
            num_rubrics=4,
            qmatrix=torch.tensor(
                [
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.0, 1.0],
                ]
            ),
        ),
    ],
    ids=["bkt", "dbkt", "irt"],
)
def test_local_baseline_objective_has_no_solution_choice_term(model) -> None:
    common = {
        "index": torch.tensor([0]),
        "observations": torch.tensor([[[1, 0, 0, 1]]]),
        "mask": torch.zeros((1, 1, 4), dtype=torch.bool),
        "length": torch.tensor([1]),
        "solution_indices": torch.ones((1, 1, 4), dtype=torch.long),
        "rubric_solution_indices": torch.tensor([[1, 1, 2, 2]]),
    }

    grouped_ll, _, _ = model(
        **common,
        rubric_question_indices=torch.zeros((1, 4), dtype=torch.long),
    )
    separated_ll, _, _ = model(
        **common,
        rubric_question_indices=torch.tensor([[0, 0, 1, 1]]),
    )

    # Question grouping changes the former categorical solution-choice loss,
    # but must not affect the rubric-only baseline objective.
    torch.testing.assert_close(grouped_ll, separated_ll)


def test_pykt_trainer_has_no_solution_choice_fit_stage() -> None:
    assert not hasattr(PyKTTrainer, "_fit_solution_rationality")


def test_solution_and_joint_metrics_remain_fixed_post_training_computations() -> None:
    predicted_scores = torch.tensor([[0.9, 0.7, 0.95]])
    records = MLEEvaluator._predict_solution_records(
        predicted_rubric_scores=predicted_scores,
        observed=torch.ones((1, 3), dtype=torch.bool),
        solution_indices=torch.ones((1, 3), dtype=torch.long),
        question_indices=torch.zeros((1, 3), dtype=torch.long),
        rubric_solution_indices=torch.tensor([[1, 1, 2]], dtype=torch.long),
    )
    expected_probability = torch.softmax(torch.tensor([0.8, 0.95]), dim=0)[1]

    assert records[0]["predicted_solution"] == 2
    assert records[0]["predicted_probability"] == pytest.approx(
        expected_probability.item()
    )

    rows = [
        {
            "split": "test",
            "uid": "student",
            "time_step": 1,
            "source_question_id": "q1",
            "true": true,
            "pred_prob": probability,
            "solution_index": solution,
            "response_solution_index": 1,
        }
        for true, probability, solution in [(1, 0.9, 1), (0, 0.7, 1), (0, 0.95, 2)]
    ]
    metrics, selected_rows = PyKTEvaluator._solution_and_joint_metrics(rows)

    assert {"solution_accuracy", "solution_f1", "joint_accuracy", "joint_f1"} <= (
        metrics.keys()
    )
    assert selected_rows[0]["predicted_solution_probability"] == pytest.approx(
        expected_probability.item()
    )


def test_mle_checkpoint_loading_ignores_removed_baseline_parameter(tmp_path) -> None:
    config = ExperimentConfig(exp_name="rationality_baseline_checkpoint")
    model = BayesianKnowledgeTracing(
        num_students=1,
        num_skills=1,
        num_rubrics=2,
    )
    rationality_era_state = dict(model.state_dict())
    rationality_era_state["solution_rationality"] = torch.zeros(1)
    trainer = MLETrainer(config, model, output_dir=tmp_path)

    trainer.restore_checkpoint_model_state("state_dict", rationality_era_state)

    assert "solution_rationality" not in model.state_dict()
