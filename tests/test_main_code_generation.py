import json

import pytest

import libkt.evaluation.em_evaluator_code as code_evaluator
import libkt.main_eval as main_module
from libkt.config import ExperimentConfig
from libkt.llm.usage import submission_token_usage


@pytest.mark.parametrize(
    "model", ["LIBKT", "IRT", "IRT_tau", "DBKT", "DBKT_tau", "BKT"]
)
def test_independent_code_generation_uses_saved_inputs_and_merges_metrics(
    tmp_path,
    monkeypatch,
    model,
):
    output_dir = tmp_path / "result"
    output_dir.mkdir()
    code_evaluator.save_evaluation_inputs(
        [{"uid": "student", "source_question_id": "q1"}],
        output_dir,
    )
    (output_dir / "metrics.json").write_text(
        json.dumps({"accuracy": 0.75}),
        encoding="utf-8",
    )

    dataset_dir = tmp_path / "CodeWorkoutS19"
    (dataset_dir / "question_template").mkdir(parents=True)
    (dataset_dir / "answer_template").mkdir()
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.data.data_path = str(dataset_dir / "dataset.json")
    config.training.device = "cpu"
    config.training.models = model
    config.training.method = "em-approx-v2"
    config.likelihood_llm.mode = "verbose"
    config.likelihood_llm.model_name = "org/likelihood-model"
    config.generation_llm.model_name = "org/generation-model"
    config.grading_llm.model_name = "org/grading-model"
    config.test_grading_llm.model_name = "org/test-grading-model"
    captured = {}
    usage = submission_token_usage(
        [
            {
                "llm_generation_token_usage": {
                    "input_tokens": 10,
                    "output_tokens": 100,
                    "reasoning_tokens": 80,
                },
                "llm_grading_token_usage": {
                    "input_tokens": 20,
                    "output_tokens": 50,
                    "reasoning_tokens": 40,
                },
            }
        ]
    )

    def fake_evaluate(records, **kwargs):
        captured["records"] = records
        captured.update(kwargs)
        return {
            "codebleu": 0.4,
            "jplag_similarity": 0.6,
            "codebert_score": 0.7,
            "generated_code_rubric_accuracy": 0.5,
            "generated_code_rubric_mae": 0.5,
            "llm_token_usage": usage,
        }

    monkeypatch.setattr(
        main_module,
        "setup_output_dir",
        lambda *args, **kwargs: [output_dir],
    )
    monkeypatch.setattr(code_evaluator, "evaluate", fake_evaluate)

    main_module.run_code_generation_evaluation(config)

    assert captured["records"] == [{"uid": "student", "source_question_id": "q1"}]
    assert captured["generation_llm_config"] is config.generation_llm
    assert captured["test_grading_llm_config"] is config.test_grading_llm
    assert captured["template_dir"] == dataset_dir / "question_template"
    assert captured["answer_template_dir"] == dataset_dir / "answer_template"
    assert captured["output_dir"] == output_dir
    metrics = json.loads((output_dir / "metrics.json").read_text())
    assert metrics == {
        "accuracy": 0.75,
        "codebleu": 0.4,
        "jplag_similarity": 0.6,
        "codebert_score": 0.7,
        "generated_code_rubric_accuracy": 0.5,
        "generated_code_rubric_mae": 0.5,
        "llm_token_usage": usage,
    }
    for phase, expected in {
        "generation": (10, 100, 80),
        "grading": (20, 50, 40),
        "total": (30, 150, 120),
    }.items():
        summary = metrics["llm_token_usage"][phase]
        assert (
            tuple(
                summary[key]
                for key in ("input_tokens", "output_tokens", "reasoning_tokens")
            )
            == expected
        )
        assert "total_tokens" not in summary
    assert not (output_dir / "generation-model").exists()


def test_independent_code_evaluation_reuses_generated_codes_for_llmkt(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "result"
    output_dir.mkdir()
    saved_submission = {
        "uid": "student",
        "source_question_id": "q1",
        "generated_code": "class Answer {}",
    }
    (output_dir / "generated_codes.json").write_text(
        json.dumps({"submissions": [saved_submission], "metrics": {}}),
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps({"accuracy": 0.75}),
        encoding="utf-8",
    )

    dataset_dir = tmp_path / "CodeWorkoutS19"
    (dataset_dir / "question_template").mkdir(parents=True)
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.data.data_path = str(dataset_dir / "dataset.json")
    config.training.method = "LLMKT"
    config.generation_llm.model_name = "org/generation-model"
    config.test_grading_llm.model_name = "org/test-grading-model"
    captured = {}

    def fake_evaluate_generated(records, **kwargs):
        captured["records"] = records
        captured.update(kwargs)
        return {"generated_code_rubric_accuracy": 0.5}

    monkeypatch.setattr(
        main_module,
        "setup_output_dir",
        lambda *args, **kwargs: [output_dir],
    )
    monkeypatch.setattr(
        code_evaluator,
        "evaluate_generated_code",
        fake_evaluate_generated,
    )
    monkeypatch.setattr(
        code_evaluator,
        "evaluate",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("code generation should not run")
        ),
    )

    main_module.run_code_generation_evaluation(config)

    assert captured["records"] == [saved_submission]
    assert captured["output_dir"] == output_dir
    assert captured["generation_llm_model"] == "org/generation-model"
    assert not (dataset_dir / "answer_template").exists()
    assert json.loads((output_dir / "metrics.json").read_text()) == {
        "accuracy": 0.75,
        "generated_code_rubric_accuracy": 0.5,
    }


def test_code_generation_requires_previous_normal_evaluation(tmp_path, monkeypatch):
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.data.data_path = str(tmp_path / "CodeWorkoutS19" / "dataset.json")
    config.training.device = "cpu"
    config.training.method = "em-approx-v2"
    config.likelihood_llm.mode = "verbose"
    config.likelihood_llm.model_name = "org/likelihood-model"
    config.generation_llm.model_name = "org/generation-model"
    output_dir = tmp_path / "missing-result"

    monkeypatch.setattr(
        main_module,
        "setup_output_dir",
        lambda *args, **kwargs: [output_dir],
    )

    try:
        main_module.run_code_generation_evaluation(config)
    except FileNotFoundError as exc:
        assert "normal training/evaluation command first" in str(exc)
    else:
        raise AssertionError("Expected missing code-generation inputs to fail.")


def test_experiment_config_loads_distinct_generation_and_grading_llms():
    config = ExperimentConfig.from_dict(
        {
            "exp_name": "CodeWorkoutS19",
            "likelihood_llm": {
                "model_name": "org/likelihood",
                "llm_base_url": "http://localhost:8000",
            },
            "generation_llm": {
                "model_name": "org/generator",
                "backend": "openai",
                "openai_api_key_env": "GENERATION_API_KEY",
                "batch_size": 8,
            },
            "grading_llm": {
                "model_name": "org/grader",
                "backend": "openai",
                "openai_base_url": "https://api.openai.com/v1",
                "batch_size": 4,
                "openai_api_key_env": "GRADING_API_KEY",
            },
            "test_grading_llm": {
                "model_name": "org/test-grader",
                "backend": "openai",
                "batch_size": 2,
                "openai_api_key_env": "TEST_GRADING_API_KEY",
            },
            "construction_llm": {
                "model_name": "org/constructor",
                "backend": "openai",
                "openai_api_key_env": "CONSTRUCTION_API_KEY",
            },
        }
    )

    assert config.likelihood_llm.model_name == "org/likelihood"
    assert config.generation_llm.model_name == "org/generator"
    assert config.generation_llm.backend == "openai"
    assert config.generation_llm.openai_api_key_env == "GENERATION_API_KEY"
    assert config.generation_llm.batch_size == 8
    assert config.grading_llm.model_name == "org/grader"
    assert config.grading_llm.backend == "openai"
    assert config.grading_llm.llm_base_url == "https://api.openai.com/v1"
    assert config.grading_llm.batch_size == 4
    assert config.grading_llm.openai_api_key_env == "GRADING_API_KEY"
    assert config.test_grading_llm.model_name == "org/test-grader"
    assert config.test_grading_llm.backend == "openai"
    assert config.test_grading_llm.batch_size == 2
    assert config.test_grading_llm.openai_api_key_env == "TEST_GRADING_API_KEY"
    assert config.construction_llm.model_name == "org/constructor"
    assert config.construction_llm.backend == "openai"
    assert config.construction_llm.openai_api_key_env == "CONSTRUCTION_API_KEY"
    assert config.to_dict()["generation_llm"]["model_name"] == "org/generator"
    assert config.to_dict()["grading_llm"]["model_name"] == "org/grader"
    assert config.to_dict()["test_grading_llm"]["model_name"] == "org/test-grader"


def test_experiment_config_falls_back_for_old_shared_llm_configs():
    legacy = ExperimentConfig.from_dict(
        {"exp_name": "CodeWorkoutS19", "llm": {"model_name": "org/shared"}}
    )

    assert legacy.likelihood_llm.model_name == "org/shared"
    assert legacy.generation_llm.model_name == "org/shared"
    assert legacy.grading_llm.model_name == "org/shared"
    assert legacy.test_grading_llm.model_name == "org/shared"
    assert legacy.generation_llm is not legacy.likelihood_llm
    assert legacy.grading_llm is not legacy.likelihood_llm
    assert legacy.test_grading_llm is not legacy.grading_llm
