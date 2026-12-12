from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from libkt.config import ExperimentConfig
from libkt.evaluation.llm_evaluator import (
    LLMKTEvaluator,
    LLM_RESPONSE_CACHE_FILENAME,
)
from libkt.llm.usage import LLMResponse, response_token_usage


class _InterruptingClient:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.closed = False

    def generate(self, prompts: list[str], **kwargs) -> list[str]:
        self.calls.append(prompts)
        if len(self.calls) == 2:
            raise KeyboardInterrupt
        return [
            LLMResponse(
                f"response:{prompt}",
                {"input_tokens": 10, "output_tokens": 100, "reasoning_tokens": 90},
            )
            for prompt in prompts
        ]

    def close(self) -> None:
        self.closed = True


class _RecordingClient:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def generate(self, prompts: list[str], **kwargs) -> list[str]:
        self.calls.append(prompts)
        return [
            LLMResponse(
                f"response:{prompt}",
                {"input_tokens": 10, "output_tokens": 100, "reasoning_tokens": 90},
            )
            for prompt in prompts
        ]


def _config() -> ExperimentConfig:
    config = ExperimentConfig(exp_name="cache-test")
    config.generation_llm.model_name = "test/model"
    config.generation_llm.batch_size = 2
    return config


def _tasks() -> list[dict]:
    return [
        {
            "uid": "student-1",
            "time_step": index + 1,
            "question": SimpleNamespace(id=f"q{index + 1}"),
            "prompt": f"prompt-{index + 1}",
        }
        for index in range(3)
    ]


def test_llmkt_response_cache_checkpoints_and_resumes_after_interruption(
    tmp_path,
) -> None:
    interrupted_client = _InterruptingClient()
    evaluator = LLMKTEvaluator(
        _config(),
        output_dir=str(tmp_path),
        llm_client_factory=lambda *args, **kwargs: interrupted_client,
    )
    cache: dict[str, dict] = {}

    with pytest.raises(KeyboardInterrupt):
        evaluator._responses_for_tasks(_tasks(), cache, None)

    cache_path = tmp_path / LLM_RESPONSE_CACHE_FILENAME
    saved = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(saved["responses"]) == 2
    assert all(
        entry["token_usage"]["output_tokens"] == 100
        for entry in saved["responses"].values()
    )
    assert interrupted_client.calls == [["prompt-1", "prompt-2"], ["prompt-3"]]
    assert interrupted_client.closed

    resumed_evaluator = LLMKTEvaluator(_config(), output_dir=str(tmp_path))
    resumed_cache = resumed_evaluator._load_response_cache()
    resumed_client = _RecordingClient()
    responses, returned_client = resumed_evaluator._responses_for_tasks(
        _tasks(),
        resumed_cache,
        resumed_client,
    )

    assert returned_client is resumed_client
    assert resumed_client.calls == [["prompt-3"]]
    assert responses == [
        "response:prompt-1",
        "response:prompt-2",
        "response:prompt-3",
    ]
    saved = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(saved["responses"]) == 3
    assert all(
        response_token_usage(response)["output_tokens"] == 100 for response in responses
    )


def test_llmkt_response_cache_avoids_constructing_client_when_complete(
    tmp_path,
) -> None:
    evaluator = LLMKTEvaluator(_config(), output_dir=str(tmp_path))
    responses, _ = evaluator._responses_for_tasks(
        _tasks(),
        {},
        _RecordingClient(),
    )
    assert len(responses) == 3

    def fail_factory(*args, **kwargs):
        raise AssertionError("a complete cache must not construct an LLM client")

    resumed_evaluator = LLMKTEvaluator(
        _config(),
        output_dir=str(tmp_path),
        llm_client_factory=fail_factory,
    )
    cached_responses, client = resumed_evaluator._responses_for_tasks(
        _tasks(),
        resumed_evaluator._load_response_cache(),
        None,
    )

    assert client is None
    assert cached_responses == responses
    assert all(
        response_token_usage(response)["reasoning_tokens"] == 90
        for response in cached_responses
    )


def test_legacy_cache_reuses_responses_with_unknown_usage(tmp_path):
    evaluator = LLMKTEvaluator(_config(), output_dir=str(tmp_path))
    evaluator._responses_for_tasks(_tasks(), {}, _RecordingClient())
    path = tmp_path / LLM_RESPONSE_CACHE_FILENAME
    payload = json.loads(path.read_text())
    for entry in payload["responses"].values():
        entry.pop("token_usage")
    path.write_text(json.dumps(payload))
    responses, client = evaluator._responses_for_tasks(
        _tasks(), evaluator._load_response_cache(), None
    )
    assert client is None
    assert all(
        response_token_usage(response)["output_tokens"] is None
        for response in responses
    )
