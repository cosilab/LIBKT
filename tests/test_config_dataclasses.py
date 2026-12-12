"""Tests for configuration dataclasses and JSON serialization."""

import tempfile
from pathlib import Path

import pytest

from libkt.config import DataConfig, ExperimentConfig, LLMConfig, TrainingConfig


class TestExperimentConfig:
    @pytest.mark.parametrize("backend", ["anthropic", " Claude "])
    def test_claude_config_round_trip(self, backend):
        config = ExperimentConfig.from_dict(
            {
                "generation_llm": {
                    "backend": backend,
                    "model_name": "claude-sonnet-5-5",
                    "anthropic_base_url": "https://claude.example",
                    "anthropic_api_key_env": "CLAUDE_KEY",
                    "anthropic_timeout": "45",
                    "anthropic_max_retries": "2",
                }
            }
        )
        loaded = ExperimentConfig.from_dict(config.to_dict())
        assert loaded.generation_llm.backend == "anthropic"
        assert loaded.generation_llm.llm_base_url == "https://claude.example"
        assert loaded.generation_llm.anthropic_api_key_env == "CLAUDE_KEY"
        assert loaded.generation_llm.anthropic_timeout == 45.0
        assert loaded.generation_llm.anthropic_max_retries == 2

    def test_claude_base_url_alias_preserves_explicit_common_url(self):
        config = LLMConfig.from_dict(
            {
                "backend": "anthropic",
                "llm_base_url": "https://explicit.example",
                "anthropic_base_url": "https://alias.example",
            }
        )
        assert config.llm_base_url == "https://explicit.example"

    def test_default_values(self):
        cfg = ExperimentConfig(exp_name="demo")
        assert cfg.exp_name == "demo"
        assert cfg.data.train_ratio == 0.8
        assert cfg.data.filter_uninformative is True
        assert cfg.training.method == "MLE"
        assert cfg.qmatrix.construction_method == "predefined"

    def test_json_roundtrip(self):
        cfg = ExperimentConfig(
            exp_name="unit-test",
            data=DataConfig(data_path="dataset.json", train_ratio=0.7),
            training=TrainingConfig(num_epochs=50, device="cpu"),
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            cfg.to_json(f.name)
            loaded = ExperimentConfig.from_json(f.name)

        assert loaded.exp_name == "unit-test"
        assert loaded.data.data_path == "dataset.json"
        assert loaded.data.train_ratio == 0.7
        assert loaded.training.num_epochs == 50

        Path(f.name).unlink()

    def test_from_dict_sets_defaults_for_missing_sections(self):
        cfg = ExperimentConfig.from_dict(
            {
                "exp_name": "from-dict",
                "data": {"data_path": "foo.json"},
            }
        )
        assert cfg.exp_name == "from-dict"
        assert cfg.data.data_path == "foo.json"
        assert cfg.training.patience == 20
        assert cfg.dbn.transition.init_beta is None

    def test_to_dict(self):
        cfg = ExperimentConfig(exp_name="dump")
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert d["exp_name"] == "dump"
        assert "data" in d
        assert "training" in d
        assert d["training"]["method"] == "MLE"

    def test_include_testcase_scores_round_trip(self):
        cfg = ExperimentConfig.from_dict(
            {
                "exp_name": "CodeWorkoutS19",
                "training": {"include_testcase_scores": True},
            }
        )

        assert cfg.training.include_testcase_scores is True
        assert cfg.to_dict()["training"]["include_testcase_scores"] is True

    @pytest.mark.parametrize("include_rubrics", [False, True])
    def test_include_rubrics_round_trip(self, include_rubrics):
        cfg = ExperimentConfig.from_dict(
            {
                "exp_name": "CodeWorkoutS19",
                "training": {"method": "LLMKT", "include_rubrics": include_rubrics},
            }
        )

        assert cfg.training.include_rubrics is include_rubrics
        loaded = ExperimentConfig.from_dict(cfg.to_dict())
        assert loaded.training.include_rubrics is include_rubrics

    def test_include_rubrics_defaults_to_true(self):
        assert ExperimentConfig.from_dict({}).training.include_rubrics is True

    @pytest.mark.parametrize("value", ["false", 0, None])
    def test_include_rubrics_requires_boolean(self, value):
        with pytest.raises(TypeError, match="training.include_rubrics"):
            TrainingConfig.from_dict({"include_rubrics": value})

    def test_llm_finetune_config_normalizes_lora_targets(self):
        cfg = LLMConfig.from_dict(
            {
                "finetune": True,
                "finetune_frequency": "10",
                "finetune_num_train_epochs": "2",
                "finetune_num_trajectories_per_student": "4",
                "lora_target_modules": "q_proj, v_proj",
                "vllm_lora_max_rank": "32",
            }
        )

        assert cfg.finetune is True
        assert cfg.finetune_frequency == 10
        assert cfg.finetune_num_train_epochs == 2.0
        assert cfg.finetune_num_trajectories_per_student == 4
        assert cfg.lora_target_modules == ["q_proj", "v_proj"]
        assert cfg.vllm_lora_max_rank == 32

    def test_phase_specific_max_model_lengths_are_preserved(self):
        cfg = ExperimentConfig.from_dict(
            {
                "grading_llm": {
                    "model_name": "org/grader",
                    "max_model_len": "32768",
                },
                "construction_llm": {
                    "model_name": "org/constructor",
                    "max_model_len": 65536,
                },
            }
        )

        assert cfg.grading_llm.max_model_len == 32768
        assert cfg.construction_llm.max_model_len == 65536
        assert cfg.to_dict()["grading_llm"]["max_model_len"] == 32768
        assert cfg.to_dict()["construction_llm"]["max_model_len"] == 65536

    def test_llm_max_model_len_must_be_positive(self):
        with pytest.raises(ValueError, match="max_model_len"):
            LLMConfig(max_model_len=0)

    def test_llm_finetune_frequency_alias_and_validation(self):
        cfg = LLMConfig.from_dict({"finetuning_frequency": "3"})
        assert cfg.finetune_frequency == 3

        with pytest.raises(ValueError, match="finetune_frequency"):
            LLMConfig.from_dict({"finetune_frequency": 0})

    def test_llm_finetune_trajectory_count_normalization_and_validation(self):
        cfg = LLMConfig.from_dict({"finetune_num_trajectories_per_student": "3"})
        assert cfg.finetune_num_trajectories_per_student == 3

        with pytest.raises(ValueError, match="finetune_num_trajectories"):
            LLMConfig.from_dict({"finetune_num_trajectories_per_student": 0})
