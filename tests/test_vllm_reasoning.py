"""CPU protocol checks for vLLM 0.29 reasoning configuration and accounting."""

import json
import shlex
from types import SimpleNamespace

import pytest

from libkt.config import ExperimentConfig, LLMConfig
from libkt.evaluation.llm_evaluator import LLMKTEvaluator
from libkt.llm import reasoning, vllm_offline_client
from libkt.llm.grading import call_llm
from libkt.llm.reasoning import parse_vllm_reasoning, vllm_reasoning_settings
from libkt.llm.usage import configure_token_usage_logging, response_token_usage
from libkt.llm.vllm_client import VLLMClient
from libkt.llm.vllm_offline_client import VLLMOfflineClient
from libkt.utils import tools as server_tools


@pytest.mark.parametrize(
    ("model", "parser"),
    [
        ("google/gemma-4-31B-it", "gemma4"),
        ("google/gemma-4-E4B-it", "gemma4"),
        ("/models/gemma4-26B-A4B-it", "gemma4"),
        ("Qwen/Qwen3-8B", "qwen3"),
        ("Qwen/Qwen3.5-9B", "qwen3"),
        ("Qwen/Qwen3.8-27B", "qwen3"),
        ("Qwen/Qwen3-4B-Thinking-2507", "qwen3"),
        ("Qwen/Qwen3-Coder-Next", None),
        ("Qwen/Qwen3-235B-A22B-Instruct-2507", None),
        ("Qwen/Qwen3-8B-Base", None),
        ("meta-llama/Llama-3.1-8B-Instruct", None),
    ],
)
def test_auto_settings_select_supported_reasoning_families(model, parser):
    actual, kwargs = vllm_reasoning_settings(LLMConfig(model_name=model))
    assert actual == parser
    assert kwargs == ({"enable_thinking": True} if parser else {})


def test_explicit_settings_and_json_roundtrip_override_defaults():
    config = LLMConfig.from_dict(
        {
            "model_name": "google/gemma-4-31B-it",
            "enable_thinking": False,
            "chat_template_kwargs": {"custom": "value"},
        }
    )
    assert vllm_reasoning_settings(config) == (
        "gemma4",
        {"enable_thinking": False, "custom": "value"},
    )
    experiment = ExperimentConfig.from_dict(
        {
            "generation_llm": {
                "model_name": "Qwen/Qwen3-8B",
                "reasoning_parser": "qwen3",
                "enable_thinking": True,
            }
        }
    )
    restored = ExperimentConfig.from_dict(experiment.to_dict())
    assert vllm_reasoning_settings(restored.generation_llm) == (
        "qwen3",
        {"enable_thinking": True},
    )
    assert vllm_reasoning_settings(
        LLMConfig(model_name="Qwen/Qwen3-8B", reasoning_parser="none")
    ) == (None, {})
    assert vllm_reasoning_settings(
        LLMConfig(model_name="google/gemma-4-31B-it", backend="openai")
    ) == (None, {})


@pytest.mark.parametrize(
    "settings",
    [
        {"enable_thinking": "false"},
        {"chat_template_kwargs": {"enable_thinking": 0}},
        {"chat_template_kwargs": []},
        {"reasoning_parser": True},
    ],
)
def test_invalid_settings_fail_before_model_startup(settings):
    with pytest.raises(TypeError):
        LLMConfig(**settings)


@pytest.fixture
def native_protocol(monkeypatch):
    observed = {
        "instances": [],
        "parses": [],
        "counts": [],
        "content": " final answer ",
        "reasoning_tokens": 3,
    }

    class NativeParser:
        def __init__(self, tokenizer, **kwargs):
            observed["instances"].append((tokenizer, kwargs))

        def parse_delta(self, text, token_ids, request, **kwargs):
            observed["parses"].append((text, token_ids, request, kwargs))
            return SimpleNamespace(content=observed["content"])

        def count_reasoning_tokens(self, token_ids):
            observed["counts"].append(token_ids)
            return observed["reasoning_tokens"]

    class Manager:
        @staticmethod
        def get_parser(**kwargs):
            observed["parser_name"] = kwargs["reasoning_parser_name"]
            return NativeParser

    monkeypatch.setattr(
        reasoning,
        "_load_native_reasoning",
        lambda: (Manager, lambda **kwargs: SimpleNamespace(**kwargs)),
    )
    return observed


def _output():
    return SimpleNamespace(
        prompt_token_ids=[1, 2, 3],
        outputs=[
            SimpleNamespace(
                text="raw thinking and final answer", token_ids=[10, 11, 12, 13, 14, 15]
            )
        ],
    )


@pytest.mark.parametrize("model", ["google/gemma-4-31B-it", "Qwen/Qwen3.5-9B"])
def test_native_parser_gets_original_prompt_and_output_ids(native_protocol, model):
    output = _output()
    text, count = parse_vllm_reasoning(
        LLMConfig(model_name=model),
        object(),
        output,
        messages=[{"role": "user", "content": "question"}],
    )
    assert text == "final answer"
    assert count == 3
    assert native_protocol["counts"] == [[10, 11, 12, 13, 14, 15]]
    parsed = native_protocol["parses"][0]
    assert parsed[3] == {"prompt_token_ids": [1, 2, 3], "finished": True}
    assert parsed[2].chat_template_kwargs == {"enable_thinking": True}
    assert output.outputs[0].token_ids == [10, 11, 12, 13, 14, 15]


def test_truncated_prefilled_reasoning_keeps_count_and_has_no_final_answer(
    native_protocol,
):
    native_protocol["content"] = None
    native_protocol["reasoning_tokens"] = 6
    output = _output()
    output.outputs[0].text = "unfinished reasoning without a closing delimiter"
    text, count = parse_vllm_reasoning(
        LLMConfig(model_name="google/gemma-4-31B-it"), object(), output
    )
    assert (text, count) == ("", 6)
    assert (
        native_protocol["parses"][0][3]["prompt_token_ids"] == output.prompt_token_ids
    )


def test_explicitly_disabled_thinking_preserves_native_zero(native_protocol):
    native_protocol["reasoning_tokens"] = 0
    _, count = parse_vllm_reasoning(
        LLMConfig(model_name="Qwen/Qwen3-8B", enable_thinking=False),
        object(),
        _output(),
    )
    assert count == 0
    assert native_protocol["instances"][0][1]["chat_template_kwargs"] == {
        "enable_thinking": False
    }


@pytest.mark.parametrize(
    "model, parser", [("google/gemma-4-31B-it", "gemma4"), ("Qwen/Qwen3-8B", "qwen3")]
)
def test_local_engine_enables_thinking_and_saves_native_counts(
    monkeypatch, tmp_path, native_protocol, model, parser
):
    captured = {}

    class Engine:
        def __init__(self, *args, **kwargs):
            captured["engine"] = kwargs

        def get_tokenizer(self):
            return object()

        def chat(self, messages, params, **kwargs):
            captured["chat"], captured["sampling"] = kwargs, params
            return [_output() for _ in messages]

    monkeypatch.setattr(
        vllm_offline_client,
        "_load_vllm_classes",
        lambda: (Engine, lambda **kwargs: kwargs),
    )
    client = VLLMOfflineClient(LLMConfig(model_name=model))
    client.prepare_runner()
    configure_token_usage_logging(client, tmp_path, phase="generation")
    responses = call_llm(client, ["a", "b"], max_tokens=100, temperature=0)
    assert responses == ["final answer", "final answer"]
    assert captured["engine"]["reasoning_parser"] == parser
    assert captured["chat"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert captured["sampling"]["skip_special_tokens"] is False
    assert len(native_protocol["instances"]) == 2
    assert response_token_usage(responses[0]) == {
        "input_tokens": 3,
        "output_tokens": 6,
        "reasoning_tokens": 3,
        "total_tokens": 9,
    }
    saved = json.loads((tmp_path / "llm_token_usage.json").read_text())["total"]
    assert saved["output_tokens"] == 12
    assert saved["reasoning_tokens"] == 6
    client.llm = None


@pytest.mark.parametrize(
    "model, parser", [("google/gemma-4-31B-it", "gemma4"), ("Qwen/Qwen3.5-9B", "qwen3")]
)
def test_managed_server_deploys_matching_parser_and_thinking(
    monkeypatch, model, parser
):
    captured = []
    states = iter([False, True])
    monkeypatch.setattr(server_tools, "_is_vllm_alive", lambda *a, **k: next(states))
    process = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(
        server_tools,
        "run_server",
        lambda command: captured.append(shlex.split(command)) or process,
    )
    config = LLMConfig(model_name=model, llm_base_url="http://localhost:8000")
    assert server_tools.ensure_vllm_server(config) is process
    args = captured[0]
    assert args[args.index("--reasoning-parser") + 1] == parser
    assert json.loads(args[args.index("--default-chat-template-kwargs") + 1]) == {
        "enable_thinking": True
    }


@pytest.mark.parametrize("model", ["google/gemma-4-31B-it", "Qwen/Qwen3-8B"])
@pytest.mark.parametrize("reasoning_count", [0, 3, None])
def test_http_requires_reasoning_usage_and_preserves_reported_counts(
    model, reasoning_count
):
    client = VLLMClient.__new__(VLLMClient)
    client.config = LLMConfig(model_name=model)
    client.model, client.base_url = model, "http://test"
    captured = []
    usage = {"prompt_tokens": 10, "completion_tokens": 100}
    if reasoning_count is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_count}

    def post(url, **kwargs):
        captured.append(kwargs["json"])
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "usage": usage,
                "choices": [
                    {"message": {"content": "answer", "reasoning": "thinking"}}
                ],
            },
        )

    client.session = SimpleNamespace(post=post)
    client.close = lambda: None
    if reasoning_count is None:
        with pytest.raises(RuntimeError, match="--reasoning-parser"):
            client.chat_template(["prompt"])
    else:
        result = client.chat_template(["prompt"])[0]
        assert result == "answer"
        assert response_token_usage(result)["reasoning_tokens"] == reasoning_count
        assert response_token_usage(result)["output_tokens"] == 100
    assert captured[0]["chat_template_kwargs"] == {"enable_thinking": True}


def test_llmkt_cache_key_changes_when_thinking_settings_change(tmp_path):
    config = ExperimentConfig(exp_name="reasoning-cache")
    config.generation_llm.model_name = "google/gemma-4-31B-it"
    evaluator = LLMKTEvaluator(config, output_dir=str(tmp_path))
    task = {
        "uid": "s1",
        "time_step": 1,
        "question": SimpleNamespace(id="q1"),
        "prompt": "question",
    }
    enabled = evaluator._response_cache_key(task, max_tokens=100, temperature=0)
    config.generation_llm.enable_thinking = False
    disabled = evaluator._response_cache_key(task, max_tokens=100, temperature=0)
    assert enabled != disabled
