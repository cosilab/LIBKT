from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from libkt.config import LLMConfig
from libkt.evaluation.em_evaluator_code import _request_grades_resiliently
from libkt.llm.anthropic_client import AnthropicMessagesClient
from libkt.llm.grading import OpenAIResponsesClient, call_llm
from libkt.llm.usage import (
    LLMResponse,
    TokenUsageRecorder,
    api_token_usage,
    configure_token_usage_logging,
    offline_token_usage,
    response_token_usage,
    submission_token_usage,
    summarize_token_usage,
)
from libkt.llm.vllm_client import VLLMClient
from libkt.llm.vllm_offline_client import VLLMOfflineClient


@pytest.mark.parametrize("as_object", [False, True])
def test_api_output_total_already_includes_reasoning(as_object):
    usage = {
        "input_tokens": 75,
        "output_tokens": 1186,
        "output_tokens_details": {"reasoning_tokens": 1024},
        "total_tokens": 1261,
    }
    if as_object:
        usage["output_tokens_details"] = SimpleNamespace(reasoning_tokens=1024)
        usage = SimpleNamespace(**usage)
    assert api_token_usage(SimpleNamespace(usage=usage)) == {
        "input_tokens": 75,
        "output_tokens": 1186,
        "reasoning_tokens": 1024,
        "total_tokens": 1261,
    }


@pytest.mark.parametrize("api", ["responses", "chat_completions"])
@pytest.mark.parametrize("as_object", [False, True])
@pytest.mark.parametrize("reported_reasoning", [0, 90, None])
def test_api_formatting_gap_does_not_determine_reasoning(
    api, as_object, reported_reasoning
):
    if api == "responses":
        input_key, output_key, details_key = (
            "input_tokens",
            "output_tokens",
            "output_tokens_details",
        )
    else:
        input_key, output_key, details_key = (
            "prompt_tokens",
            "completion_tokens",
            "completion_tokens_details",
        )
    usage = {input_key: 10, output_key: 100, "total_tokens": 110}
    if reported_reasoning is not None:
        details = {"reasoning_tokens": reported_reasoning}
        usage[details_key] = SimpleNamespace(**details) if as_object else details
    if as_object:
        usage = SimpleNamespace(**usage)
    # One visible/logprobs token leaves a gap even when reasoning is zero or
    # unreported. That gap may contain unitemized formatting tokens.
    response = {
        "usage": usage,
        "output_text": "answer",
        "output": [
            {"content": [{"text": "answer", "logprobs": [{"token": "answer"}]}]}
        ],
        "choices": [
            {
                "message": {"content": "answer"},
                "logprobs": {"content": [{"token": "answer"}]},
            }
        ],
    }
    if as_object:
        response = SimpleNamespace(**response)
    assert api_token_usage(response) == {
        "input_tokens": 10,
        "output_tokens": 100,
        "reasoning_tokens": reported_reasoning,
        "total_tokens": 110,
    }


def test_anthropic_includes_cached_input_and_thinking():
    usage = api_token_usage(
        {
            "usage": {
                "input_tokens": 20,
                "cache_creation_input_tokens": 30,
                "cache_read_input_tokens": 50,
                "output_tokens": 80,
                "output_tokens_details": {"thinking_tokens": 70},
            }
        },
        anthropic=True,
    )
    assert usage == {
        "input_tokens": 100,
        "output_tokens": 80,
        "reasoning_tokens": 70,
        "total_tokens": 180,
    }


def test_missing_usage_stays_unknown_but_known_subtotals_survive():
    summary = summarize_token_usage(
        [
            {"input_tokens": 10, "output_tokens": 15},
            None,
            {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0},
        ]
    )
    assert summary["input_tokens"] is None
    assert summary["output_tokens"] is None
    assert summary["known_input_tokens"] == 10
    assert summary["known_output_tokens"] == 15
    assert summary["requests_with_missing_usage"] == 1
    assert "total_tokens" not in summary
    assert summarize_token_usage([])["output_tokens"] == 0
    assert "total_tokens" not in summarize_token_usage([])


def _offline_output():
    # Visible text is shorter than the actual output, which includes thinking.
    return SimpleNamespace(
        prompt_token_ids=[1] * 11,
        outputs=[SimpleNamespace(text=" answer ", token_ids=[2] * 37)],
    )


@pytest.mark.parametrize("mode", ["generate", "chat", "prompt_logprobs"])
def test_offline_vllm_counts_token_ids_and_logs_calls(tmp_path, monkeypatch, mode):
    from libkt.llm import vllm_offline_client

    monkeypatch.setattr(
        vllm_offline_client,
        "_load_vllm_classes",
        lambda: (None, lambda **kwargs: kwargs),
    )
    output = _offline_output()
    client = VLLMOfflineClient(LLMConfig())
    client.llm = SimpleNamespace(
        generate=lambda *a, **k: [output], chat=lambda *a, **k: [output]
    )
    configure_token_usage_logging(client, tmp_path, phase="generation")
    if mode == "chat":
        response = client.chat([[{"role": "user", "content": "prompt"}]])[0]
    elif mode == "prompt_logprobs":
        assert client.generate(["prompt"], prompt_logprobs=1) == [output]
        response = None
    else:
        response = client.generate(["prompt"])[0]
    expected = {
        "input_tokens": 11,
        "output_tokens": 37,
        "reasoning_tokens": None,
        "total_tokens": 48,
    }
    assert offline_token_usage(output) == expected
    if response is not None:
        assert response == "answer"
        assert response_token_usage(response) == expected
    saved = json.loads((tmp_path / "llm_token_usage.json").read_text())
    assert saved["total"]["input_tokens"] == 11
    assert saved["total"]["output_tokens"] == 37
    client.llm = None


def _openai_client(create):
    client = OpenAIResponsesClient.__new__(OpenAIResponsesClient)
    client.client = SimpleNamespace(responses=SimpleNamespace(create=create))
    client.config = SimpleNamespace()
    client.model = "test/model"
    return client


@pytest.mark.parametrize("reported_reasoning", [0, None])
def test_openai_saves_reasoning_independently_from_full_output(
    tmp_path, reported_reasoning
):
    usage = {"input_tokens": 10, "output_tokens": 100, "total_tokens": 110}
    if reported_reasoning is not None:
        usage["output_tokens_details"] = SimpleNamespace(
            reasoning_tokens=reported_reasoning
        )
    client = _openai_client(
        lambda **kwargs: SimpleNamespace(
            output_text="answer", usage=SimpleNamespace(**usage)
        )
    )
    configure_token_usage_logging(client, tmp_path, phase="generation")
    response = call_llm(client, ["prompt"], max_tokens=150, temperature=None)[0]
    assert response_token_usage(response)["output_tokens"] == 100
    assert response_token_usage(response)["reasoning_tokens"] == reported_reasoning
    call = json.loads((tmp_path / "llm_calls.jsonl").read_text())
    summary = json.loads((tmp_path / "llm_token_usage.json").read_text())
    for saved in (call, summary["generation"], summary["total"]):
        assert saved["output_tokens"] == 100
        assert saved["reasoning_tokens"] == reported_reasoning
        assert saved["total_tokens"] == 110


def test_openai_shared_batch_keeps_per_prompt_usage_and_order(tmp_path):
    def create(**request):
        count = int(request["input"][0]["content"][0]["text"])
        return SimpleNamespace(
            output_text=f"answer-{count}",
            usage=SimpleNamespace(
                input_tokens=count,
                output_tokens=count * 10,
                output_tokens_details=SimpleNamespace(reasoning_tokens=count * 8),
            ),
        )

    client = _openai_client(create)
    configure_token_usage_logging(client, tmp_path, phase="generation")
    responses = call_llm(client, ["3", "1", "2"], max_tokens=100, temperature=None)
    assert responses == ["answer-3", "answer-1", "answer-2"]
    assert [response_token_usage(r)["output_tokens"] for r in responses] == [30, 10, 20]
    assert [response_token_usage(r)["reasoning_tokens"] for r in responses] == [
        24,
        8,
        16,
    ]
    totals = json.loads((tmp_path / "llm_token_usage.json").read_text())["total"]
    assert totals["input_tokens"] == 6
    assert totals["output_tokens"] == 60


def test_anthropic_client_preserves_usage_when_thinking_text_is_removed():
    client = AnthropicMessagesClient.__new__(AnthropicMessagesClient)
    client.model = "test/claude"
    client.config = SimpleNamespace(batch_size=1)
    client.client = SimpleNamespace(
        messages=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                content=[
                    SimpleNamespace(type="thinking", thinking="hidden"),
                    SimpleNamespace(type="text", text="answer"),
                ],
                usage=SimpleNamespace(input_tokens=10, output_tokens=100),
            )
        )
    )
    response = client.generate(["prompt"], max_tokens=150)[0]
    assert response == "answer"
    assert response_token_usage(response)["output_tokens"] == 100


@pytest.mark.parametrize("reported_reasoning", [90, 0, None])
def test_http_vllm_reads_usage_instead_of_visible_content(tmp_path, reported_reasoning):
    client = VLLMClient.__new__(VLLMClient)
    client.config = LLMConfig()
    client.base_url = "http://test"
    client.model = "test/model"
    payload = {
        "choices": [{"message": {"content": "answer", "reasoning_content": "hidden"}}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 100,
            "completion_tokens_details": {"reasoning_tokens": reported_reasoning},
        },
    }
    client.session = SimpleNamespace(
        post=lambda *a, **k: SimpleNamespace(
            json=lambda: payload,
            raise_for_status=lambda: None,
        )
    )
    configure_token_usage_logging(client, tmp_path, phase="grading")
    response = call_llm(client, ["prompt"], max_tokens=150, temperature=0)[0]
    assert response == "answer"
    assert response_token_usage(response) == {
        "input_tokens": 10,
        "output_tokens": 100,
        "reasoning_tokens": reported_reasoning,
        "total_tokens": 110,
    }
    # Avoid the external-server cleanup in the destructor of this test double.
    client.close = lambda: None


def test_call_log_retains_successes_from_a_failed_batch_and_resume(tmp_path):
    def create(**request):
        prompt = request["input"][0]["content"][0]["text"]
        if prompt == "fail":
            raise ConnectionError("unavailable")
        return SimpleNamespace(
            output_text="grade",
            usage=SimpleNamespace(input_tokens=10, output_tokens=100),
        )

    client = _openai_client(create)
    configure_token_usage_logging(client, tmp_path, phase="grading")
    results = _request_grades_resiliently(
        client, ["ok", "fail"], batch_size=2, max_tokens=150, temperature=None
    )
    assert results[0][0] == "grade"
    assert results[1][0] is None
    # The successful sibling from the original failed batch consumed tokens too.
    saved = json.loads((tmp_path / "llm_token_usage.json").read_text())
    assert saved["grading"]["known_output_tokens"] == 200
    assert saved["grading"]["output_tokens"] is None
    assert saved["grading"]["requests_with_missing_usage"] == 2
    resumed = _openai_client(create)
    configure_token_usage_logging(resumed, tmp_path, phase="generation")
    call_llm(resumed, ["ok"], max_tokens=150, temperature=None)
    saved = json.loads((tmp_path / "llm_token_usage.json").read_text())
    assert saved["total"]["known_output_tokens"] == 300
    assert saved["total"]["request_count"] == 5


def test_recorder_serializes_concurrent_usage_updates(tmp_path):
    recorders = [
        TokenUsageRecorder(tmp_path, phase="generation", model="test") for _ in range(8)
    ]
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(
            executor.map(
                lambda index: recorders[index % 8].record(
                    {"input_tokens": 2, "output_tokens": 3}
                ),
                range(25),
            )
        )
    saved = json.loads((tmp_path / "llm_token_usage.json").read_text())["total"]
    assert saved["request_count"] == 25
    assert saved["output_tokens"] == 75
    assert len((tmp_path / "llm_calls.jsonl").read_text().splitlines()) == 25


def test_saved_result_summary_counts_reused_outputs_and_unknown_legacy_grades():
    response = LLMResponse("code", {"input_tokens": 2, "output_tokens": 3})
    result = submission_token_usage(
        [
            {
                "llm_raw_generation": str(response),
                "llm_generation_token_usage": response_token_usage(response),
                "llm_raw_grading": "legacy grade",
            }
        ]
    )
    assert result["generation"]["output_tokens"] == 3
    assert result["grading"]["output_tokens"] is None
    assert result["total"]["known_output_tokens"] == 3
    legacy = submission_token_usage(
        [{"generated_code": "old code", "llm_grading": {"solution": 1}}]
    )
    assert legacy["generation"]["output_tokens"] is None
    assert legacy["grading"]["output_tokens"] is None


@pytest.mark.parametrize("semantic", [True, False])
def test_llmkt_saves_prediction_usage_and_reuses_it_without_new_calls(
    tmp_path, semantic
):
    from torch.utils.data import DataLoader

    from libkt.config import ExperimentConfig
    from libkt.data.dataset import LIBKTDataset, libkt_collate
    from libkt.data.schema import Dataset
    from libkt.evaluation.llm_evaluator import LLMKTEvaluator

    schema = Dataset.from_dict(
        "toy",
        {
            "skills": [{"id": 0, "name": "skill"}],
            "questions": [
                {
                    "id": "q1",
                    "content": "question",
                    "skill_ids": [0],
                    "rubrics": [
                        {
                            "id": "r1",
                            "description": "rubric",
                            "skill_ids": [0],
                            "solution_index": 1 if semantic else None,
                        }
                    ],
                }
            ],
            "students": [
                {
                    "student_id": "s1",
                    "time_steps": [
                        {
                            "t": t,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "answer",
                                    "rubric_scores": [1],
                                    "solution_index": 1 if semantic else None,
                                }
                            ],
                        }
                        for t in range(2)
                    ],
                }
            ],
        },
    )
    loader = DataLoader(LIBKTDataset(schema), batch_size=1, collate_fn=libkt_collate)
    config = ExperimentConfig(exp_name="toy")
    config.generation_llm.model_name = "test/model"
    config.training.device = "cpu"
    text = json.dumps(
        {
            "skills": {"0": 1},
            "rubric_scores": {"r1": 1},
            "solution_index": 1,
            "student_response": "code",
        }
    )
    client = _openai_client(
        lambda **kwargs: SimpleNamespace(
            output_text=text, usage=SimpleNamespace(input_tokens=10, output_tokens=100)
        )
    )

    evaluator = LLMKTEvaluator(
        config, output_dir=str(tmp_path), llm_client_factory=lambda *a, **k: client
    )
    evaluator.evaluate(loader)
    assert evaluator.metrics["solution_balanced_accuracy"] == (1.0 if semantic else 0.0)
    evaluator.save_predictions()
    evaluator.save_metrics()
    metric_usage = json.loads((tmp_path / "metrics.json").read_text())[
        "llm_token_usage"
    ]
    assert metric_usage["generation"]["input_tokens"] == 10
    assert metric_usage["generation"]["output_tokens"] == 100
    assert metric_usage["grading"]["input_tokens"] == 0
    assert metric_usage["grading"]["output_tokens"] == 0
    assert metric_usage["total"]["input_tokens"] == 10
    assert metric_usage["total"]["output_tokens"] == 100
    for phase in ("generation", "grading", "total"):
        assert "reasoning_tokens" in metric_usage[phase]
        assert "total_tokens" not in metric_usage[phase]
    predictions = json.loads((tmp_path / "predictions.json").read_text())["predictions"]
    assert predictions[0]["llm_generation_token_usage"]["output_tokens"] == 100
    students = json.loads((tmp_path / "student_predictions.json").read_text())[
        "students"
    ]
    assert (
        students[0]["time_steps"][0]["llmkt_predictions"][0][
            "llm_generation_token_usage"
        ]["input_tokens"]
        == 10
    )
    # Generic datasets still count calls even when they produce no code records.
    assert evaluator.metrics["llm_token_usage"]["generation"]["output_tokens"] == 100
    if semantic:
        generated = json.loads((tmp_path / "generated_codes.json").read_text())
        assert (
            generated["submissions"][0]["llm_generation_token_usage"]["output_tokens"]
            == 100
        )

    def fail_factory(*args, **kwargs):
        pytest.fail("cached evaluation must not construct a client")

    resumed = LLMKTEvaluator(
        config, output_dir=str(tmp_path), llm_client_factory=fail_factory
    )
    resumed.evaluate(loader)
    assert resumed.metrics["solution_balanced_accuracy"] == (1.0 if semantic else 0.0)
    assert resumed.metrics["llm_token_usage"]["generation"]["output_tokens"] == 100
    calls = json.loads((tmp_path / "llm_token_usage.json").read_text())
    assert calls["total"]["request_count"] == 1
