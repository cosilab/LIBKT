import json
from dataclasses import replace

import pytest

import libkt.main_eval as standalone_module
import libkt.evaluation.em_evaluator_code as code_evaluator
import libkt.evaluation.generation_cache as cache_module
import libkt.main as main_module
from libkt.config import ExperimentConfig, LLMConfig
from libkt.llm.usage import recorded_response


class _GenerationClient:
    def __init__(self, *, prefix="generated", interrupt_on=None):
        self.prefix = prefix
        self.interrupt_on = interrupt_on
        self.calls = []
        self.closed = False

    def generate(self, prompts, **kwargs):
        self.calls.append(list(prompts))
        if len(self.calls) == self.interrupt_on:
            raise KeyboardInterrupt
        return [
            recorded_response(
                self,
                f"```\n{self.prefix}:{len(self.calls)}:{index}\n```",
                {"input_tokens": 10, "output_tokens": 100, "reasoning_tokens": 80},
            )
            for index in range(len(prompts))
        ]

    def close(self):
        self.closed = True


def _records():
    return [
        {
            "uid": f"student-{index}",
            "time_step": 1,
            "source_question_id": "q1",
            "question": "Write a method.",
        }
        for index in range(3)
    ]


def _fail_factory(*args, **kwargs):
    pytest.fail("A complete response cache must not load or call a generation LLM.")


@pytest.mark.parametrize(
    "entry_point,language,use_gt",
    [
        ("main", "java", False),
        ("standalone", "python", False),
        ("standalone", "python", True),
    ],
)
def test_generation_command_resumes_completed_batches_and_preserves_usage(
    tmp_path,
    monkeypatch,
    entry_point,
    language,
    use_gt,
):
    output_dir = tmp_path / "results"
    records = _records()
    if use_gt:
        for record in records:
            record.update(true_solution_index=1, ground_truth_rubric_scores=[])
    code_evaluator.save_evaluation_inputs(records, output_dir)
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text('{"accuracy": 0.75}\n', encoding="utf-8")
    dataset_dir = tmp_path / (
        "FalconCode" if language == "python" else "CodeWorkoutS19"
    )
    answer_dir = dataset_dir / "answer_template"
    answer_dir.mkdir(parents=True)
    (answer_dir / f"q1.{'py' if language == 'python' else 'java'}").write_text(
        "student starter code", encoding="utf-8"
    )
    config = ExperimentConfig(exp_name=dataset_dir.name)
    config.data.data_path = str(dataset_dir / "dataset.json")
    config.training.device = "cpu"
    config.generation_llm = LLMConfig(
        model_name="test/generator",
        batch_size=2,
        max_tokens=256,
    )
    for module in (main_module, standalone_module):
        monkeypatch.setattr(module, "setup_output_dir", lambda *a, **k: [output_dir])

    def run():
        if entry_point == "main":
            main_module.run_code_generation_evaluation(config, generate_only=True)
        else:
            standalone_module.run_code_generation_evaluation(
                config,
                generate_only=True,
                use_gt_condition=use_gt,
            )

    generation_dir = code_evaluator.code_generation_output_dir(
        output_dir,
        config.generation_llm,
        suffix="_gt-scores" if use_gt else "",
    )
    interrupted_client = _GenerationClient(prefix="original", interrupt_on=2)
    monkeypatch.setattr(
        code_evaluator, "_build_llm_client", lambda *a, **k: interrupted_client
    )
    with pytest.raises(KeyboardInterrupt):
        run()

    cache_path = generation_dir / cache_module.GENERATION_RESPONSE_CACHE_FILENAME
    saved = json.loads(cache_path.read_text())
    assert len(saved["responses"]) == 2
    assert interrupted_client.closed
    assert not (generation_dir / "generated_codes.json").exists()
    assert metrics_path.read_text() == '{"accuracy": 0.75}\n'

    resumed_client = _GenerationClient(prefix="resumed")
    monkeypatch.setattr(
        code_evaluator, "_build_llm_client", lambda *a, **k: resumed_client
    )
    config.generation_llm.batch_size = 1  # Batch size can change on a resumed job.
    run()

    assert len(resumed_client.calls) == 1
    assert len(resumed_client.calls[0]) == 1
    assert resumed_client.closed
    assert len(json.loads(cache_path.read_text())["responses"]) == 3
    generated_path = generation_dir / "generated_codes.json"
    payload = json.loads(generated_path.read_text())
    assert payload["status"] == "generated"
    assert [record["generated_code"] for record in payload["submissions"]] == [
        "original:1:0",
        "original:1:1",
        "resumed:1:0",
    ]
    usage = payload["llm_token_usage"]["generation"]
    assert usage["input_tokens"] == 30
    assert usage["output_tokens"] == 300
    assert usage["reasoning_tokens"] == 240
    actual_calls = (generation_dir / "llm_calls.jsonl").read_text()
    assert len(actual_calls.splitlines()) == 3

    # Reconstruct a missing final artifact entirely from cache, without loading
    # a model. Reordered inputs retain their own saved responses.
    generated_path.unlink()
    code_evaluator.save_evaluation_inputs(list(reversed(records)), output_dir)
    monkeypatch.setattr(code_evaluator, "_build_llm_client", _fail_factory)
    run()
    rebuilt = json.loads(generated_path.read_text())
    assert rebuilt["submissions"] == list(reversed(payload["submissions"]))
    assert rebuilt["llm_token_usage"] == payload["llm_token_usage"]
    assert (generation_dir / "llm_calls.jsonl").read_text() == actual_calls
    assert metrics_path.read_text() == '{"accuracy": 0.75}\n'


def _generate(tmp_path, config, client, *, records=None, prompts=None):
    return cache_module.generate_with_cache(
        records if records is not None else _records()[:1],
        prompts if prompts is not None else ["prompt"],
        llm_config=config,
        output_dir=tmp_path,
        client_factory=lambda *a, **k: client,
    )


def test_evaluation_restart_reuses_generation_after_grading_failure(
    tmp_path, monkeypatch
):
    answer_dir = tmp_path / "answer_template"
    answer_dir.mkdir()
    (answer_dir / "q1.java").write_text("int answer() {}", encoding="utf-8")
    client = _GenerationClient()
    config = LLMConfig(model_name="test/model", batch_size=2)
    captured = []

    def grade(submissions, **kwargs):
        captured.append(submissions)
        if len(captured) == 1:
            raise RuntimeError("grading interrupted")
        return {"test_metric": 1.0}

    monkeypatch.setattr(code_evaluator, "_grade_and_score_generated_code", grade)
    kwargs = {
        "generation_llm_config": config,
        "test_grading_llm_config": LLMConfig(model_name="test/grader"),
        "output_dir": tmp_path / "result",
        "template_dir": tmp_path / "question_template",
        "answer_template_dir": answer_dir,
    }
    with pytest.raises(RuntimeError, match="grading interrupted"):
        code_evaluator.evaluate(
            _records(),
            llm_client_factory=lambda *a, **k: client,
            **kwargs,
        )
    assert client.closed
    assert not (kwargs["output_dir"] / "generated_codes.json").exists()

    metrics = code_evaluator.evaluate(
        _records(),
        llm_client_factory=_fail_factory,
        **kwargs,
    )
    assert metrics == {"test_metric": 1.0}
    assert captured[1] == captured[0]


@pytest.mark.parametrize(
    "changes",
    [
        {"model_name": "test/other-model"},
        {"max_tokens": 257},
        {"temperature": 0.5},
        {"backend": "anthropic"},
        {"llm_base_url": "http://other-server:8000"},
        {"enable_thinking": False},
        {"reasoning_parser": "none"},
        {"chat_template_kwargs": {"test_option": True}},
        {"active_lora_adapter_path": "other-adapter"},
    ],
)
def test_cache_does_not_reuse_responses_for_changed_generation_settings(
    tmp_path, changes
):
    config = LLMConfig(model_name="google/gemma-4-31B-it", max_tokens=256)
    original = _generate(tmp_path, config, _GenerationClient(prefix="original"))
    client = _GenerationClient(prefix="changed")
    changed = _generate(tmp_path, replace(config, **changes), client)
    assert len(client.calls) == 1
    assert changed != original

    # Old configurations remain reusable after another configuration adds entries.
    assert (
        cache_module.generate_with_cache(
            _records()[:1],
            ["prompt"],
            llm_config=config,
            output_dir=tmp_path,
            client_factory=_fail_factory,
        )
        == original
    )


@pytest.mark.parametrize(
    "setting",
    ["openai_reasoning_effort", "openai_reasoning_mode", "openai_text_verbosity"],
)
def test_cache_includes_openai_generation_settings(tmp_path, setting):
    config = LLMConfig(model_name="test/model", backend="openai")
    _generate(tmp_path, config, _GenerationClient(prefix="original"))
    client = _GenerationClient(prefix="changed")
    _generate(tmp_path, replace(config, **{setting: "changed"}), client)
    assert len(client.calls) == 1


def test_changed_prompt_and_submission_identity_require_new_responses(tmp_path):
    config = LLMConfig(model_name="test/model", batch_size=3)
    records = _records()
    _generate(
        tmp_path, config, _GenerationClient(), records=records, prompts=["same"] * 3
    )
    records[2]["uid"] = "different-student"
    client = _GenerationClient()
    _generate(
        tmp_path, config, client, records=records, prompts=["changed", "same", "same"]
    )
    assert client.calls == [["changed", "same"]]


def test_duplicate_records_preserve_independent_samples(tmp_path):
    config = LLMConfig(model_name="test/model", batch_size=1)
    records = [_records()[0]] * 2
    client = _GenerationClient()
    responses = _generate(
        tmp_path, config, client, records=records, prompts=["same"] * 2
    )
    assert len(client.calls) == 2
    assert responses[0] != responses[1]
    assert (
        cache_module.generate_with_cache(
            records,
            ["same"] * 2,
            llm_config=config,
            output_dir=tmp_path,
            client_factory=_fail_factory,
        )
        == responses
    )


@pytest.mark.parametrize(
    "contents", ['{"version":', '{"version": 999, "responses": {}}']
)
def test_invalid_cache_fails_without_overwriting_or_loading_llm(tmp_path, contents):
    path = tmp_path / cache_module.GENERATION_RESPONSE_CACHE_FILENAME
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="cache"):
        cache_module.generate_with_cache(
            _records()[:1],
            ["prompt"],
            llm_config=LLMConfig(model_name="test/model"),
            output_dir=tmp_path,
            client_factory=_fail_factory,
        )
    assert path.read_text() == contents


def test_interrupted_checkpoint_preserves_previous_cache(tmp_path, monkeypatch):
    config = LLMConfig(model_name="test/model", batch_size=1)
    original_replace = cache_module.os.replace

    def interrupt_cache_update(source, destination):
        if str(destination).endswith(cache_module.GENERATION_RESPONSE_CACHE_FILENAME):
            if destination.exists():
                raise KeyboardInterrupt
        return original_replace(source, destination)

    monkeypatch.setattr(cache_module.os, "replace", interrupt_cache_update)
    client = _GenerationClient()
    with pytest.raises(KeyboardInterrupt):
        _generate(
            tmp_path, config, client, records=_records()[:2], prompts=["one", "two"]
        )
    assert client.closed
    path = tmp_path / cache_module.GENERATION_RESPONSE_CACHE_FILENAME
    assert len(json.loads(path.read_text())["responses"]) == 1
    assert not list(tmp_path.glob(f".{path.name}.*.tmp"))

    monkeypatch.setattr(cache_module.os, "replace", original_replace)
    resumed = _GenerationClient()
    _generate(tmp_path, config, resumed, records=_records()[:2], prompts=["one", "two"])
    assert resumed.calls == [["two"]]
