"""Regression tests for experiments without a supplied Q-matrix."""

import torch

import libkt.main as main_module
from libkt.config import ExperimentConfig
from libkt.data.schema import Dataset
from libkt.main import step1_construct_prerequisites
from libkt.model import build_model


def _tiny_dataset() -> Dataset:
    return Dataset.from_dict(
        "tiny",
        {
            "skills": [
                {"id": 0, "name": "A"},
                {"id": 1, "name": "B"},
            ],
            "questions": [
                {
                    "id": "q1",
                    "content": "Question",
                    "rubrics": [
                        {"id": "r1", "description": "First rubric"},
                        {"id": "r2", "description": "Second rubric"},
                        {"id": "r3", "description": "Third rubric"},
                    ],
                }
            ],
            "students": [{"student_id": "s1", "time_steps": []}],
        },
    )


def test_models_use_uniform_loadings_when_qmatrix_is_none() -> None:
    config = ExperimentConfig(exp_name="tiny")
    dataset = _tiny_dataset()

    qmatrix, skill_graph, priors = step1_construct_prerequisites(config, dataset)

    assert qmatrix is None
    expected = torch.full(
        (dataset.num_rubrics, dataset.num_skills),
        1.0 / dataset.num_skills,
    )
    for update_qmatrix in (False, True):
        config.training.update_qmatrix = update_qmatrix
        for model_name in ("LIBKT", "BKT", "DBKT", "IRT", "dkt"):
            model = build_model(
                model_name,
                config,
                dataset,
                qmatrix,
                skill_graph,
                priors,
            )
            if model_name == "LIBKT":
                torch.testing.assert_close(
                    model.get_emission_constrained()[-1],
                    expected,
                )
            elif model_name != "BKT":
                torch.testing.assert_close(model.qmatrix, expected)


def test_openai_construction_backend_builds_qmatrix_and_skill_graph(
    tmp_path,
    monkeypatch,
) -> None:
    config = ExperimentConfig.from_dict(
        {
            "exp_name": "tiny",
            "construction_llm": {
                "backend": "openai",
                "model_name": "gpt-constructor",
                "batch_size": 4,
            },
            "qmatrix": {"construction_method": "prompts"},
            "skill_graph": {"construction_method": "prompts"},
        }
    )
    dataset = _tiny_dataset()
    calls = []

    class FakeOpenAIClient:
        def __init__(self) -> None:
            self.prepared = []
            self.closed = False

        def prepare_runner(self, mode: str) -> None:
            self.prepared.append(mode)

        def chat_template(self, prompts: list[str]) -> list[str]:
            calls.append(prompts)
            return ["False"] * len(prompts)

        def close(self) -> None:
            self.closed = True

    client = FakeOpenAIClient()

    def fake_build_llm_client(llm_config, *, purpose):
        assert llm_config is config.construction_llm
        assert purpose == "construction"
        return client

    monkeypatch.setattr(main_module, "build_llm_client", fake_build_llm_client)

    qmatrix, skill_graph, _ = step1_construct_prerequisites(
        config,
        dataset,
        dataset_dir=tmp_path,
    )

    assert qmatrix is not None
    assert not bool(qmatrix.any())
    assert skill_graph == {}
    assert client.prepared == ["generate", "generate"]
    assert len(calls) == 3
    assert client.closed is True
