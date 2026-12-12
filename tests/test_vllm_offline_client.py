import sys
import types

from libkt.config import ExperimentConfig, LLMConfig
from libkt.llm import vllm_offline_client
from libkt.llm.vllm_offline_client import VLLMOfflineClient


def test_offline_vllm_uses_spawn_before_loading_vllm(monkeypatch):
    captured = {}
    start_method_calls = []

    class FakeLLM:
        def __init__(self, model, runner, **kwargs):
            captured["method_at_init"] = vllm_offline_client.os.environ.get(
                "VLLM_WORKER_MULTIPROC_METHOD"
            )
            captured["model"] = model
            captured["runner"] = runner
            captured["kwargs"] = kwargs

        def get_tokenizer(self):
            return object()

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = FakeLLM
    fake_vllm.SamplingParams = object

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    monkeypatch.setattr(vllm_offline_client, "_LLM_CLASS", None)
    monkeypatch.setattr(vllm_offline_client, "_SAMPLING_PARAMS_CLASS", None)
    monkeypatch.setattr(
        vllm_offline_client.multiprocessing,
        "get_start_method",
        lambda allow_none=True: None,
    )

    def fake_set_start_method(method, force=False):
        start_method_calls.append((method, force))

    monkeypatch.setattr(
        vllm_offline_client.multiprocessing,
        "set_start_method",
        fake_set_start_method,
    )

    client = VLLMOfflineClient(LLMConfig(model_name="org/model", max_model_len=65536))
    client.prepare_runner("generate")

    assert captured["method_at_init"] == "spawn"
    assert captured["model"] == "org/model"
    assert captured["runner"] == "generate"
    assert captured["kwargs"]["max_model_len"] == 65536
    assert start_method_calls == [("spawn", True)]


def test_offline_vllm_uses_each_phase_max_model_len():
    config = ExperimentConfig.from_dict(
        {
            "grading_llm": {
                "model_name": "org/grader",
                "max_model_len": 32768,
            },
            "construction_llm": {
                "model_name": "org/constructor",
                "max_model_len": 65536,
            },
        }
    )

    grading_client = VLLMOfflineClient(config.grading_llm)
    construction_client = VLLMOfflineClient(config.construction_llm)

    assert grading_client._llm_kwargs()["max_model_len"] == 32768
    assert construction_client._llm_kwargs()["max_model_len"] == 65536
