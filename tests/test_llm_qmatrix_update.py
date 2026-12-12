import json
from types import SimpleNamespace

import pytest
import torch

from libkt.config import ExperimentConfig, TrainingConfig
from libkt.data.schema import Dataset
from libkt.evaluation.em_evaluator_code import (
    build_validation_correlation_report,
    update_qmatrix_from_validation,
)
from libkt.model.dbn import LIBKTModel


def _schema() -> Dataset:
    return Dataset.from_dict(
        "toy",
        {
            "skills": [
                {"id": 0, "name": "Skill A", "description": "Use A."},
                {"id": 1, "name": "Skill B", "description": "Use B."},
            ],
            "questions": [
                {
                    "id": "q1",
                    "content": "Solve the task.",
                    "rubrics": [
                        {
                            "id": "r1",
                            "description": "Implements the required behavior.",
                            "skill_ids": [0],
                            "solution_index": 1,
                        },
                        {
                            "id": "r2",
                            "description": "Handles an edge case.",
                            "skill_ids": [1],
                            "solution_index": 1,
                        },
                        {
                            "id": "r3",
                            "description": "Returns the result.",
                            "skill_ids": [0],
                            "solution_index": 1,
                        },
                    ],
                }
            ],
            "students": [],
        },
    )


def _prediction_evaluator():
    rubric_metadata = [
        {
            "rubric_key": f"q1__{index}",
            "rubric_id": f"r{index + 1}",
            "source_question_id": "q1",
            "rubric_index": index,
            "question_rubric_idx": index,
            "skill_ids": [index % 2],
        }
        for index in range(3)
    ]
    steps = []
    for index in range(10):
        scores = [
            {
                **rubric_metadata[0],
                "true": 1,
                "pred_prob": 0.1 if index < 5 else 0.9,
            },
            {
                **rubric_metadata[1],
                "true": 1,
                "pred_prob": 0.1 if index < 4 else 0.9,
            },
        ]
        if index < 9:
            scores.append(
                {
                    **rubric_metadata[2],
                    "true": 1,
                    "pred_prob": 0.1,
                }
            )
        steps.append(
            {
                "student_parameters": {"beta": [index / 10.0, 1.0 - index / 10.0]},
                "rubric_scores": scores,
            }
        )

    source_dataset = SimpleNamespace(dataset=_schema())

    class FakeEvaluator:
        student_predictions = {"student": {"split": "test", "time_steps": steps}}

        @staticmethod
        def _source_dataset(_loader):
            return source_dataset

        @staticmethod
        def _skill_metadata(_source):
            return [
                {"skill_index": 0, "skill_id": 0, "name": "Skill A"},
                {"skill_index": 1, "skill_id": 1, "name": "Skill B"},
            ]

        @staticmethod
        def _rubric_metadata(_source):
            return rubric_metadata

    return FakeEvaluator()


def _model(mode: str) -> LIBKTModel:
    priors = {
        "discrimination": torch.ones(3),
        "difficulty": torch.zeros(3),
        "guessing": torch.zeros(3),
        "slipping": torch.zeros(3),
        "prior": torch.zeros(2),
        "beta": torch.zeros(2),
        "eta": torch.zeros(2),
        "gamma": {},
    }
    return LIBKTModel(
        num_students=1,
        num_skills=2,
        num_rubrics=3,
        qmatrix=torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        skill_graph={},
        priors=priors,
        update_qmatrix=mode,
    )


@pytest.mark.parametrize(
    ("configured", "expected"),
    [(False, "none"), (True, "gradient"), ("none", "none"), ("llm", "llm")],
)
def test_training_config_normalizes_qmatrix_update_modes(configured, expected) -> None:
    assert TrainingConfig(update_qmatrix=configured).update_qmatrix == expected


def test_only_gradient_mode_registers_trainable_loading() -> None:
    assert not isinstance(_model("none").emission_model.loading, torch.nn.Parameter)
    assert isinstance(
        _model("gradient").emission_model.loading,
        torch.nn.Parameter,
    )
    assert not isinstance(_model("llm").emission_model.loading, torch.nn.Parameter)


def test_validation_filter_is_strict_and_precedes_correlation() -> None:
    report = build_validation_correlation_report(_prediction_evaluator(), object())

    assert report["analyzed_rubrics"] == 1
    assert report["rubrics"][0]["rubric_key"] == "q1__0"
    assert report["rubrics"][0]["wrong_rate"] == pytest.approx(0.5)
    assert len(report["rubrics"][0]["correlations"]) == 2


def test_validation_pipeline_revises_and_installs_selected_rows(tmp_path) -> None:
    class FakeClient:
        modes = []

        def prepare_runner(self, mode: str) -> None:
            self.modes.append(mode)

        @staticmethod
        def chat_template(prompts: list[str]) -> list[str]:
            return [
                "False" if "Name: Skill A" in prompt else "True" for prompt in prompts
            ]

    config = ExperimentConfig(exp_name="toy")
    config.training.update_qmatrix = "llm"
    model = _model("llm")
    client = FakeClient()

    stats = update_qmatrix_from_validation(
        config,
        model,
        _prediction_evaluator(),
        object(),
        epoch=5,
        output_dir=tmp_path,
        llm_client=client,
    )

    assert stats["eligible_rubrics"] == 1
    assert stats["changed_rows"] == 1
    torch.testing.assert_close(
        model.qmatrix,
        torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]),
    )
    report = json.loads(
        (
            tmp_path
            / "qmatrix_updates"
            / "epoch_0005"
            / "skill_rubric_correlations.json"
        ).read_text()
    )
    assert report["update_stats"]["changed_rows"] == 1
