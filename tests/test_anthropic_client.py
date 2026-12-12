"""Claude backend contract and LLMKT response-cache integration tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from libkt.config import ExperimentConfig, LLMConfig
from libkt.evaluation.llm_evaluator import LLMKTEvaluator
from libkt.llm.anthropic_client import AnthropicMessagesClient
from libkt.llm.grading import build_llm_client, call_llm, close_llm_client


@pytest.fixture
def sdk(monkeypatch):
    client = Mock()
    client.messages.create.side_effect = lambda **request: SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="private analysis"),
            SimpleNamespace(type="text", text=' {"answer": '),
            SimpleNamespace(
                type="text", text=json.dumps(request["messages"][0]["content"])
            ),
            SimpleNamespace(type="text", text="} "),
        ]
    )
    constructor = Mock(return_value=client)
    monkeypatch.setitem(
        sys.modules, "anthropic", SimpleNamespace(Anthropic=constructor)
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    return SimpleNamespace(constructor=constructor, client=client)


def _config(**kwargs):
    return LLMConfig(
        **{"backend": "anthropic", "model_name": "claude-sonnet-5-5", **kwargs}
    )


def test_claude_factory_uses_messages_api_and_preserves_batch_order(sdk):
    config = _config(max_tokens=4096, batch_size=2)
    client = build_llm_client(config, purpose="LLMKT evaluation")
    try:
        outputs = call_llm(
            client, ["first prompt", "second prompt"], max_tokens=256, temperature=None
        )
    finally:
        close_llm_client(client)

    assert outputs == ['{"answer": "first prompt"}', '{"answer": "second prompt"}']
    sdk.constructor.assert_called_once_with(
        api_key="test-key", timeout=120.0, max_retries=3
    )
    requests = [call.kwargs for call in sdk.client.messages.create.call_args_list]
    assert sorted(requests, key=lambda request: request["messages"][0]["content"]) == [
        {
            "model": "claude-sonnet-5-5",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256,
        }
        for prompt in ["first prompt", "second prompt"]
    ]
    sdk.client.close.assert_called_once_with()


def test_claude_client_honors_credentials_endpoint_and_sampling_overrides(
    sdk, monkeypatch
):
    monkeypatch.setenv("CUSTOM_CLAUDE_KEY", "custom-key")
    config = _config(
        model_name="claude-sonnet-4-5-20250929",
        anthropic_api_key_env="CUSTOM_CLAUDE_KEY",
        llm_base_url="https://claude.example",
        anthropic_timeout=30,
        anthropic_max_retries=2,
        max_tokens=1024,
        temperature=0.2,
    )
    client = AnthropicMessagesClient(config)
    assert client.chat_template("default settings") == '{"answer": "default settings"}'
    assert sdk.client.messages.create.call_args.kwargs["max_tokens"] == 1024
    assert sdk.client.messages.create.call_args.kwargs["temperature"] == 0.2
    assert client.generate(["override"], max_tokens=100, temperature=0.0) == [
        '{"answer": "override"}'
    ]
    assert sdk.client.messages.create.call_args.kwargs["max_tokens"] == 100
    assert sdk.client.messages.create.call_args.kwargs["temperature"] == 0.0
    sdk.constructor.assert_called_once_with(
        api_key="custom-key",
        base_url="https://claude.example",
        timeout=30.0,
        max_retries=2,
    )


def test_claude_client_handles_empty_batches_and_generation_only(sdk):
    client = AnthropicMessagesClient(_config())
    client.prepare_runner(mode="generate")
    assert client.generate([]) == []
    assert client.chat_template([]) == []
    sdk.client.messages.create.assert_not_called()
    with pytest.raises(RuntimeError, match="embedding extraction"):
        client.prepare_runner(mode="pooling")


@pytest.mark.parametrize("max_tokens", [0, -1])
def test_claude_client_rejects_invalid_token_limits(sdk, max_tokens):
    client = AnthropicMessagesClient(_config())
    with pytest.raises(ValueError, match="max_tokens"):
        client.generate(["prompt"], max_tokens=max_tokens)
    sdk.client.messages.create.assert_not_called()


def test_claude_client_propagates_api_errors(sdk):
    sdk.client.messages.create.side_effect = RuntimeError("API unavailable")
    with pytest.raises(RuntimeError, match="API unavailable"):
        AnthropicMessagesClient(_config()).generate(["prompt"])


def test_claude_client_requires_configured_api_key(sdk, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(OSError, match="ANTHROPIC_API_KEY"):
        AnthropicMessagesClient(_config())
    with pytest.raises(OSError, match="MISSING_CLAUDE_KEY"):
        AnthropicMessagesClient(_config(anthropic_api_key_env="MISSING_CLAUDE_KEY"))
    sdk.constructor.assert_not_called()


def test_claude_client_reports_missing_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.raises(ModuleNotFoundError, match="pip install anthropic"):
        AnthropicMessagesClient(_config())


def test_llmkt_uses_claude_and_resumes_from_cache(sdk, tmp_path, monkeypatch):
    config = ExperimentConfig.from_dict(
        {"generation_llm": {"backend": "anthropic", "model_name": "claude-sonnet-5-5"}}
    )
    evaluator = LLMKTEvaluator(config, output_dir=str(tmp_path))
    evaluator.setup()
    tasks = [
        {
            "uid": "student-1",
            "time_step": 1,
            "question": SimpleNamespace(id="q1"),
            "prompt": "predict next response",
        }
    ]
    responses, client = evaluator._responses_for_tasks(tasks, {}, None)
    close_llm_client(client)
    assert responses == ['{"answer": "predict next response"}']
    sdk.client.close.assert_called_once_with()

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    resumed = LLMKTEvaluator(config, output_dir=str(tmp_path))
    assert resumed._responses_for_tasks(
        tasks, resumed._load_response_cache(), None
    ) == (responses, None)
    sdk.constructor.assert_called_once()


def test_claude_adapter_with_real_sdk_and_mock_http(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    from anthropic import _base_client

    if hasattr(_base_client, "httpx2"):
        httpx = _base_client.httpx2
    else:
        import httpx

    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": '{"answer": "print(1)"}'}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 8},
            },
        )

    real_constructor = anthropic.Anthropic
    monkeypatch.setattr(
        anthropic,
        "Anthropic",
        lambda **kwargs: real_constructor(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond))
        ),
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = build_llm_client(_config())
    try:
        assert client.chat_template("predict") == '{"answer": "print(1)"}'
    finally:
        close_llm_client(client)
    assert requests[0].url.path == "/v1/messages"
    assert requests[0].headers["x-api-key"] == "test-key"
    assert json.loads(requests[0].content) == {
        "model": "claude-sonnet-5-5",
        "messages": [{"role": "user", "content": "predict"}],
        "max_tokens": 512,
    }


@pytest.mark.parametrize("dataset", ["codeworkouts19", "falconcode62"])
@pytest.mark.parametrize("method", ["llmkt", "llmkt_norubrics"])
def test_claude_example_configs(dataset, method):
    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / dataset
        / method
        / "static/claude-sonnet5.5.json"
    )
    config = ExperimentConfig.from_json(config_path)
    assert config.training.method == "LLMKT"
    assert config.training.include_rubrics is (method == "llmkt")
    assert config.generation_llm.backend == "anthropic"
    assert config.generation_llm.model_name == "claude-sonnet-5-5"
    assert config.generation_llm.temperature is None
