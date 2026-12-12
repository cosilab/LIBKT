"""Configuration files must remain usable by installed consumers."""

from pathlib import Path

import pytest

from libkt.config import ExperimentConfig

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"
CONFIGS = sorted(CONFIG_ROOT.rglob("*.json"))


def test_example_configs_are_included():
    assert CONFIGS, "The source checkout must include experiment configs"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(CONFIG_ROOT)))
def test_example_config_loads(path):
    config = ExperimentConfig.from_json(path)
    assert config.exp_name
    assert config.data.data_path


def test_config_json_round_trip(tmp_path):
    config = ExperimentConfig.from_dict(
        {
            "exp_name": "round-trip",
            "training": {"gpu_ids": "cuda:0,2", "llm_gpu_mode": "all"},
            "llm": {"model_name": "test-model"},
        }
    )
    path = tmp_path / "nested" / "config.json"
    config.to_json(path)
    restored = ExperimentConfig.from_json(path)

    assert restored.to_dict() == config.to_dict()
    assert restored.training.gpu_ids == [0, 2]
    assert restored.training.llm_gpu_mode == "shared"
    assert restored.generation_llm.model_name == "test-model"
    restored.generation_llm.model_name = "another-model"
    assert restored.likelihood_llm.model_name == "test-model"


@pytest.mark.parametrize("epsilon", [None, -0.1, 0.6, float("nan"), True])
def test_noisy_model_rejects_invalid_noise(epsilon):
    with pytest.raises((TypeError, ValueError), match="epsilon"):
        ExperimentConfig.from_dict(
            {
                "exp_name": "invalid-noise",
                "training": {"models": "LIBKT-noisy"},
                "likelihood_llm": {"mode": "nonllm"},
                "dbn": {"emission": {"epsilon": epsilon}},
            }
        )
