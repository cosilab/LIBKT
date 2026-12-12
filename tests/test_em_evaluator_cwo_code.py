import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import libkt.evaluation.em_evaluator_code as code_evaluator
from libkt.llm.usage import LLMResponse


class _FakeLLMClient:
    def __init__(self, name, responses, events) -> None:
        self.name = name
        self.responses = responses
        self.events = events
        self.calls = []

    def chat_template(self, prompts, **kwargs):
        self.events.append(f"call:{self.name}")
        self.calls.append((list(prompts), kwargs))
        return self.responses

    def close(self):
        self.events.append(f"close:{self.name}")


def _record(
    *,
    uid,
    true_solution,
    predicted_solution,
    true_scores,
    code,
    testcase_scores=None,
):
    semantic_rubrics = []
    ground_truth_rubrics = []
    predicted_rubrics = []
    for solution_index in (1, 2):
        for criterion_index in (1, 2):
            rubric = {
                "criterion": f"Criterion {criterion_index}",
                "description": f"Solution {solution_index} criterion {criterion_index}",
                "solution_index": solution_index,
                "max_score": 1.0,
            }
            semantic_rubrics.append(rubric)
            if solution_index == true_solution:
                ground_truth_rubrics.append(
                    {**rubric, "score": true_scores[criterion_index - 1]}
                )
            if solution_index == predicted_solution:
                predicted_rubrics.append(
                    {
                        **rubric,
                        "predicted_probability": 0.8,
                        "predicted_score": 1,
                    }
                )
    return {
        "uid": uid,
        "student_index": 0,
        "time_step": 1,
        "source_question_id": "q1",
        "question": "Write a Java method.",
        "student_skill_state": [
            {
                "skill_id": 0,
                "name": "conditionals",
                "description": "Uses branches",
                "mastery_probability": 0.75,
            }
        ],
        "true_solution_index": true_solution,
        "predicted_solution_index": predicted_solution,
        "predicted_solution_probability": 0.7,
        "predicted_rubric_scores": predicted_rubrics,
        "semantic_rubrics": semantic_rubrics,
        "ground_truth_rubric_scores": ground_truth_rubrics,
        "ground_truth_testcase_scores": testcase_scores,
        "ground_truth_testcase_score": (
            sum(testcase_scores) / len(testcase_scores) if testcase_scores else None
        ),
        "ground_truth_code": code,
    }


def test_evaluate_generates_grades_and_scores_all_code(tmp_path, monkeypatch):
    records = [
        _record(
            uid="correct-solution",
            true_solution=1,
            predicted_solution=1,
            true_scores=[1, 0],
            code="public int truth() { return 1; }",
            testcase_scores=[1, 1, 0, 0],
        ),
        _record(
            uid="wrong-solution",
            true_solution=1,
            predicted_solution=2,
            true_scores=[1, 1],
            code="public int truth() { return 0; }",
            testcase_scores=[0, 0, 0, 0],
        ),
    ]
    captured_codebleu = {}

    def fake_codebleu(references, predictions):
        captured_codebleu["references"] = references
        captured_codebleu["predictions"] = predictions
        return 0.42

    monkeypatch.setattr(code_evaluator, "_compute_codebleu", fake_codebleu)
    captured_jplag = {}

    def fake_jplag(references, predictions, **kwargs):
        captured_jplag.update(
            references=references,
            predictions=predictions,
            kwargs=kwargs,
        )
        return 0.55, [0.6, 0.5]

    captured_codebert = {}

    def fake_codebert(references, predictions, **kwargs):
        captured_codebert.update(
            references=references,
            predictions=predictions,
            kwargs=kwargs,
        )
        return 0.65, [
            {"precision": 0.6, "recall": 0.7, "f1": 0.65, "f3": 0.68},
            {"precision": 0.7, "recall": 0.6, "f1": 0.65, "f3": 0.61},
        ]

    monkeypatch.setattr(code_evaluator, "_compute_jplag_similarity", fake_jplag)
    monkeypatch.setattr(code_evaluator, "_compute_codebert_score", fake_codebert)
    template_dir = tmp_path / "question_template"
    template_dir.mkdir()
    (template_dir / "q1.java").write_text("template", encoding="utf-8")
    testcases = [{"input": f"({index})", "expected": str(index)} for index in range(4)]
    testcase_dir = tmp_path / "testcases"
    testcase_dir.mkdir()
    (testcase_dir / "q1.json").write_text(
        json.dumps(testcases),
        encoding="utf-8",
    )
    answer_template_dir = tmp_path / "answer_template"
    answer_template_dir.mkdir()
    answer_template = "public int answer() {\n    // Student's code goes here\n}\n"
    (answer_template_dir / "q1.java").write_text(
        answer_template,
        encoding="utf-8",
    )
    compiled_codes = []
    events = []

    class FakeJavaGradingEngine:
        def __init__(self, template, testcases, question_id):
            assert template == "template"
            assert testcases == [
                {"input": f"({index})", "expected": str(index)} for index in range(4)
            ]
            assert question_id == "q1"

        def evaluate(self, generated_code):
            events.append("compile")
            compiled_codes.append(generated_code)
            testcase_scores = (
                [1, 1, 1, 0] if "return 1" in generated_code else [1, 0, 0, 0]
            )
            return {
                "score": sum(testcase_scores) / len(testcase_scores),
                "testcases": testcase_scores,
                "stdout": "",
                "stderr": "",
                "returncode": 1,
                "compile_returncode": 1,
                "compile_stdout": "javac output",
                "compile_stderr": "real compiler error",
                "timed_out": False,
            }

    monkeypatch.setattr(
        code_evaluator,
        "JavaGradingEngine",
        FakeJavaGradingEngine,
    )
    generation_client = _FakeLLMClient(
        "generation",
        [
            "```java\npublic int answer() { return 1; }\n```",
            "public int answer() { return 2; }",
        ],
        events,
    )
    grading_client = _FakeLLMClient(
        "grading",
        [
            '{"solution": 1, "scores": {"Criterion 1": 1, "Criterion 2": 1}}',
            '{"solution": 2, "scores": {"Criterion 1": 1, "Criterion 2": 1}}',
        ],
        events,
    )
    generation_client.responses = [
        LLMResponse(
            text, {"input_tokens": 10, "output_tokens": 100, "reasoning_tokens": 80}
        )
        for text in generation_client.responses
    ]
    grading_client.responses = [
        LLMResponse(
            text, {"input_tokens": 20, "output_tokens": 50, "reasoning_tokens": 40}
        )
        for text in grading_client.responses
    ]
    generation_config = SimpleNamespace(
        model_name="org/generator",
        batch_size=2,
        max_tokens=256,
        temperature=0.3,
    )
    grading_config = SimpleNamespace(
        model_name="org/grader",
        batch_size=2,
        max_tokens=128,
        temperature=0.0,
    )

    def client_factory(config, *, purpose):
        events.append(f"load:{purpose}")
        if config is generation_config:
            return generation_client
        assert config is grading_config
        return grading_client

    metrics = code_evaluator.evaluate(
        records,
        generation_llm_config=generation_config,
        test_grading_llm_config=grading_config,
        output_dir=tmp_path,
        template_dir=template_dir,
        answer_template_dir=answer_template_dir,
        llm_client_factory=client_factory,
    )

    assert metrics["codebleu"] == pytest.approx(0.42)
    assert metrics["jplag_similarity"] == pytest.approx(0.55)
    assert metrics["codebert_score"] == pytest.approx(0.65)
    assert metrics["generated_code_rubric_accuracy"] == pytest.approx(0.25)
    assert metrics["generated_code_rubric_balanced_accuracy"] == pytest.approx(1 / 6)
    assert metrics["generated_code_rubric_f1"] == pytest.approx(0.4)
    assert metrics["generated_code_rubric_mae"] == pytest.approx(0.75)
    assert metrics["generated_code_testcase_accuracy"] == pytest.approx(0.75)
    assert metrics["generated_code_testcase_auc"] == pytest.approx(5 / 6)
    assert metrics["generated_code_testcase_precision"] == pytest.approx(0.5)
    assert metrics["generated_code_testcase_recall"] == pytest.approx(1.0)
    assert metrics["generated_code_testcase_f1"] == pytest.approx(2 / 3)
    assert metrics["generated_code_testcase_count"] == 8
    assert metrics["generated_code_count"] == 2
    assert captured_codebleu == {
        "references": [record["ground_truth_code"] for record in records],
        "predictions": [
            "public int answer() { return 1; }",
            "public int answer() { return 2; }",
        ],
    }
    assert captured_jplag["references"] == captured_codebleu["references"]
    assert captured_jplag["predictions"] == captured_codebleu["predictions"]
    generation_output_dir = tmp_path
    assert captured_jplag["kwargs"] == {
        "output_dir": generation_output_dir,
        "jplag_jar": None,
    }
    assert captured_codebert == {
        "references": captured_codebleu["references"],
        "predictions": captured_codebleu["predictions"],
        "kwargs": {"sources": ["Write a Java method.", "Write a Java method."]},
    }

    payload = json.loads((generation_output_dir / "generated_codes.json").read_text())
    assert payload["status"] == "complete"
    assert payload["llm_token_usage"]["generation"]["output_tokens"] == 200
    assert payload["llm_token_usage"]["grading"]["output_tokens"] == 100
    assert payload["llm_token_usage"]["total"]["input_tokens"] == 60
    assert payload["llm_token_usage"]["total"]["reasoning_tokens"] == 240
    metric_usage = json.loads((generation_output_dir / "metrics.json").read_text())[
        "llm_token_usage"
    ]
    for phase, expected in {
        "generation": (20, 200, 160),
        "grading": (40, 100, 80),
        "total": (60, 300, 240),
    }.items():
        summary = metric_usage[phase]
        assert (
            tuple(
                summary[key]
                for key in ("input_tokens", "output_tokens", "reasoning_tokens")
            )
            == expected
        )
        assert "total_tokens" not in summary
    assert (
        payload["submissions"][0]["llm_generation_token_usage"]["output_tokens"] == 100
    )
    assert payload["submissions"][0]["llm_grading_token_usage"]["output_tokens"] == 50
    assert payload["submissions"][0]["evaluated_semantic_scores"] == {
        "Criterion 1": 1,
        "Criterion 2": 1,
    }
    assert payload["submissions"][1]["evaluated_semantic_scores"] == {
        "Criterion 1": 0,
        "Criterion 2": 0,
    }
    assert payload["submissions"][0]["generated_testcase_score"] == 0.75
    assert payload["submissions"][0]["generated_testcase_scores"] == [1, 1, 1, 0]
    assert payload["submissions"][1]["generated_testcase_score"] == 0.25
    assert len(generation_client.calls) == 1
    assert len(grading_client.calls) == 1
    assert "mastery probability 0.750000" in generation_client.calls[0][0][0]
    assert "Predicted solution index:" not in generation_client.calls[0][0][0]
    assert "Predicted solution probability:" not in generation_client.calls[0][0][0]
    assert "Answer template:" in generation_client.calls[0][0][0]
    assert answer_template in generation_client.calls[0][0][0]
    assert "template" not in grading_client.calls[0][0][0]
    assert "real compiler error" in grading_client.calls[0][0][0]
    assert compiled_codes == captured_codebleu["predictions"]
    assert events == [
        "load:code-generation",
        "call:generation",
        "close:generation",
        "compile",
        "compile",
        "load:grading",
        "call:grading",
        "close:grading",
    ]
    assert payload["generation_llm_model"] == "org/generator"
    assert payload["test_grading_llm_model"] == "org/grader"
    assert payload["grading_llm_model"] == "org/grader"
    assert payload["submissions"][0]["answer_template"] == answer_template
    assert payload["submissions"][0]["jplag_similarity"] == pytest.approx(0.6)
    assert payload["submissions"][0]["codebert_score"] == {
        "precision": 0.6,
        "recall": 0.7,
        "f1": 0.65,
        "f3": 0.68,
    }
    assert json.loads((generation_output_dir / "metrics.json").read_text()) == metrics
    assert (tmp_path / "generated_codes.json").exists()


def test_evaluate_empty_records_does_not_load_either_llm(tmp_path):
    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("No LLM should be loaded for an empty evaluation.")

    metrics = code_evaluator.evaluate(
        [],
        generation_llm_config=SimpleNamespace(model_name="org/generator"),
        grading_llm_config=SimpleNamespace(model_name="org/grader"),
        output_dir=tmp_path,
        template_dir=tmp_path,
        llm_client_factory=fail_if_loaded,
    )

    assert metrics["generated_code_requested_count"] == 0
    assert metrics["generated_code_count"] == 0
    assert metrics["jplag_similarity"] == 0.0
    assert metrics["codebert_score"] == 0.0
    assert metrics["generated_code_rubric_balanced_accuracy"] == 0.0
    assert metrics["generated_code_rubric_f1"] == 0.0
    assert metrics["generated_code_testcase_accuracy"] == 0.0
    assert metrics["generated_code_testcase_f1"] == 0.0
    assert metrics["generated_code_testcase_count"] == 0
    generation_output_dir = tmp_path
    payload = json.loads((generation_output_dir / "generated_codes.json").read_text())
    assert payload["status"] == "complete"
    assert payload["submissions"] == []
    assert json.loads((generation_output_dir / "metrics.json").read_text()) == metrics


def test_generate_only_empty_records_saves_unevaluated_artifact(tmp_path):
    def fail_if_loaded(*args, **kwargs):
        pytest.fail("No LLM should be loaded for empty generation inputs.")

    metrics = code_evaluator.evaluate(
        [],
        generation_llm_config=SimpleNamespace(model_name="org/generator"),
        output_dir=tmp_path,
        template_dir=tmp_path / "missing-templates",
        generate_only=True,
        llm_client_factory=fail_if_loaded,
    )

    payload = json.loads((tmp_path / "generated_codes.json").read_text())
    assert metrics == payload["metrics"] == {}
    assert payload["status"] == "generated"
    assert payload["submissions"] == []
    assert payload["test_grading_llm_model"] is None
    assert not (tmp_path / "metrics.json").exists()


def test_test_grading_request_failure_is_recorded_and_excluded(
    tmp_path,
    monkeypatch,
):
    records = [
        {
            **_record(
                uid="graded",
                true_solution=1,
                predicted_solution=1,
                true_scores=[1, 0],
                code="public int truth() { return 1; }",
            ),
            "generated_code": "public int answer() { return 1; }",
        },
        {
            **_record(
                uid="request-failed",
                true_solution=1,
                predicted_solution=1,
                true_scores=[0, 1],
                code="public int truth() { return 0; }",
            ),
            "generated_code": "public int answer() { return 0; }",
        },
    ]

    monkeypatch.setattr(
        code_evaluator,
        "_compile_submission",
        lambda *args, **kwargs: {
            "score": 0.0,
            "testcases": [],
            "compile_returncode": 0,
        },
    )
    monkeypatch.setattr(code_evaluator, "_compute_codebleu", lambda *args: 0.0)
    monkeypatch.setattr(
        code_evaluator,
        "_compute_jplag_similarity",
        lambda references, predictions, **kwargs: (0.0, [0.0, 0.0]),
    )
    monkeypatch.setattr(
        code_evaluator,
        "_compute_codebert_score",
        lambda references, predictions, **kwargs: (
            0.0,
            [
                {"precision": 0.0, "recall": 0.0, "f1": 0.0, "f3": 0.0},
                {"precision": 0.0, "recall": 0.0, "f1": 0.0, "f3": 0.0},
            ],
        ),
    )

    class PartiallyFailingGrader:
        def __init__(self):
            self.batch_sizes = []
            self.closed = False

        def chat_template(self, prompts, **kwargs):
            self.batch_sizes.append(len(prompts))
            if len(prompts) > 1:
                raise RuntimeError("batch request failed")
            if "return 0" in prompts[0]:
                raise ConnectionError("individual request failed")
            return [
                '{"solution": 1, "scores": ' '{"Criterion 1": 1, "Criterion 2": 0}}'
            ]

        def close(self):
            self.closed = True

    grading_client = PartiallyFailingGrader()
    metrics = code_evaluator.evaluate_generated_code(
        records,
        test_grading_llm_config=SimpleNamespace(
            model_name="org/grader",
            batch_size=2,
        ),
        output_dir=tmp_path,
        template_dir=tmp_path,
        llm_client_factory=lambda *args, **kwargs: grading_client,
    )

    assert grading_client.batch_sizes == [2, 1, 1]
    assert grading_client.closed is True
    assert metrics["generated_code_graded_count"] == 1
    assert metrics["generated_code_rubric_count"] == 2
    assert metrics["generated_code_failed_rubric_count"] == 2
    assert metrics["generated_code_rubric_accuracy"] == pytest.approx(1.0)
    assert metrics["generated_code_rubric_mae"] == pytest.approx(0.0)

    payload = json.loads((tmp_path / "generated_codes.json").read_text())
    assert payload["status"] == "complete"
    assert payload["submissions"][0]["evaluated_semantic_scores"] == {
        "Criterion 1": 1,
        "Criterion 2": 0,
    }
    failed_submission = payload["submissions"][1]
    assert failed_submission["llm_raw_grading"] is None
    assert failed_submission["llm_grading"] is None
    assert "ConnectionError" in failed_submission["llm_grading_error"]
    assert failed_submission["evaluated_semantic_scores"] == {
        "Criterion 1": -1,
        "Criterion 2": -1,
    }


def test_evaluate_requires_student_visible_answer_template_before_loading_llm(
    tmp_path,
):
    record = _record(
        uid="student",
        true_solution=1,
        predicted_solution=1,
        true_scores=[1, 0],
        code="public int truth() { return 1; }",
    )

    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("The LLM must not load before templates are validated.")

    with pytest.raises(FileNotFoundError, match="answer template"):
        code_evaluator.evaluate(
            [record],
            generation_llm_config=SimpleNamespace(
                model_name="org/generator",
                batch_size=1,
            ),
            grading_llm_config=SimpleNamespace(
                model_name="org/grader",
                batch_size=1,
            ),
            output_dir=tmp_path,
            template_dir=tmp_path / "question_template",
            answer_template_dir=tmp_path / "answer_template",
            llm_client_factory=fail_if_loaded,
        )


def test_build_llm_client_supports_api_and_local_models(monkeypatch):
    import libkt.llm as llm_module

    clients = []

    class FakeClient:
        def __init__(self, config):
            self.config = config
            self.prepared = []
            clients.append(self)

        def prepare_runner(self, mode):
            self.prepared.append(mode)

    monkeypatch.setattr(llm_module, "VLLMClient", FakeClient)
    monkeypatch.setattr(llm_module, "VLLMOfflineClient", FakeClient)
    api_config = SimpleNamespace(
        model_name="org/api-grader",
        llm_base_url="https://grader.example/v1",
        cache_only=False,
    )
    local_config = SimpleNamespace(
        model_name="org/local-grader",
        llm_base_url="",
        cache_only=False,
    )

    assert code_evaluator._build_llm_client(api_config, purpose="grading") is clients[0]
    assert (
        code_evaluator._build_llm_client(local_config, purpose="grading") is clients[1]
    )
    assert [client.prepared for client in clients] == [["generate"], ["generate"]]


def test_build_llm_client_supports_openai_generation_backends(monkeypatch):
    config = SimpleNamespace(
        backend="openai",
        model_name="gpt-grader",
        cache_only=False,
    )
    client = object()
    monkeypatch.setattr(
        code_evaluator,
        "_OpenAIResponsesClient",
        lambda received_config: client if received_config is config else None,
    )

    assert code_evaluator._build_llm_client(config, purpose="grading") is client
    assert code_evaluator._build_llm_client(config, purpose="code-generation") is client
    assert code_evaluator._build_llm_client(config, purpose="construction") is client


def test_openai_client_uses_responses_api_and_construction_interface(monkeypatch):
    import openai

    captured = {"requests": []}

    class FakeResponses:
        def create(self, **kwargs):
            captured["request"] = kwargs
            captured["requests"].append(kwargs)
            return SimpleNamespace(output_text='{"solution": 1, "scores": {}}')

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured["client"] = kwargs
            self.responses = FakeResponses()
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setenv("GRADER_KEY", "secret")
    config = SimpleNamespace(
        model_name="gpt-grader",
        llm_base_url="https://api.example/v1",
        openai_api_key_env="GRADER_KEY",
        openai_timeout=30,
        openai_max_retries=2,
        openai_text_verbosity="low",
        openai_reasoning_effort="high",
        openai_reasoning_mode="pro",
        openai_reasoning_summary="auto",
        openai_store=False,
        openai_include=["reasoning.encrypted_content"],
    )

    client = code_evaluator._OpenAIResponsesClient(config)
    client.prepare_runner(mode="generate")
    response = client.generate(["grade this"], max_tokens=200)
    construction_response = client.chat_template(
        ["construct this"],
        max_tokens=100,
    )
    client.close()

    assert response == ['{"solution": 1, "scores": {}}']
    assert construction_response == ['{"solution": 1, "scores": {}}']
    assert captured["client"] == {
        "api_key": "secret",
        "base_url": "https://api.example/v1",
        "timeout": 30.0,
        "max_retries": 2,
    }
    assert captured["requests"][0]["model"] == "gpt-grader"
    assert captured["requests"][0]["max_output_tokens"] == 200
    assert captured["requests"][0]["input"][0]["content"][0]["text"] == "grade this"
    assert captured["requests"][1]["max_output_tokens"] == 100
    assert captured["requests"][1]["input"][0]["content"][0]["text"] == "construct this"

    with pytest.raises(RuntimeError, match="embedding extraction"):
        client.prepare_runner(mode="pooling")


def test_parse_grading_json_accepts_markdown_fence():
    parsed = code_evaluator.parse_grading_json(
        'result:\n```json\n{"solution": 2, "scores": {"Criterion 1": 1}}\n```'
    )

    assert parsed == {"solution": 2, "scores": {"Criterion 1": 1}}


def test_parse_grading_json_normalizes_rubric_aware_score_key_variants():
    rubrics = [
        {
            "solution_index": 1,
            "criterion": "Criterion 1",
            "description": "Use the correct branch. Handle the fallback case.",
        },
        {
            "solution_index": 1,
            "criterion": "Criterion 2",
            "description": "Print the result exactly once.",
        },
    ]

    parsed = code_evaluator.parse_grading_json(
        json.dumps(
            {
                "solution": 1,
                "scores": {
                    "Use the correct branch.": 1,
                    "  PRINT the result exactly once  ": 0,
                },
            }
        ),
        rubrics,
    )

    assert parsed == {
        "solution": 1,
        "scores": {"Criterion 1": 1, "Criterion 2": 0},
    }


@pytest.mark.parametrize(
    "criterion_key",
    [
        "Criterion 1: Use the correct branch.",
        "criterion 1. Use the correct branch.",
        "CRITERION 1 — Use the correct branch.",
    ],
)
def test_parse_grading_json_normalizes_verbose_criterion_labels(criterion_key):
    parsed = code_evaluator.parse_grading_json(
        json.dumps({"solution": 1, "scores": {criterion_key: 1}})
    )

    assert parsed == {"solution": 1, "scores": {"Criterion 1": 1}}


def test_criterion_score_accepts_key_with_description():
    assert (
        code_evaluator._criterion_score(
            {"Criterion 1: Uses the correct branch.": 1},
            "Criterion 1",
        )
        == 1
    )


def test_compute_jplag_similarity_runs_cli_and_selects_matching_pairs(
    tmp_path,
    monkeypatch,
):
    jplag_jar = tmp_path / "jplag.jar"
    jplag_jar.write_bytes(b"fake jar")
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        generated_root = Path(command[command.index("--new") + 1])
        reference_root = Path(command[command.index("--old") + 1])
        assert (
            "public class Submission"
            in (
                generated_root / "pair_00000000_generated" / "Submission.java"
            ).read_text()
        )
        assert (
            "return 2"
            in (
                reference_root / "pair_00000001_reference" / "Submission.java"
            ).read_text()
        )

        result_path = Path(command[command.index("--result-file") + 1])
        csv_directory = result_path.with_suffix("")
        csv_directory.mkdir()
        (csv_directory / "results.csv").write_text(
            "submissionName1,submissionName2,averageSimilarity,maxSimilarity\n"
            "generated/pair_00000000_generated,"
            "reference/pair_00000000_reference,0.8,0.9\n"
            "generated/pair_00000000_generated,"
            "generated/pair_00000001_generated,0.99,1.0\n"
            "reference/pair_00000001_reference,"
            "generated/pair_00000001_generated,0.4,0.5\n",
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(code_evaluator.subprocess, "run", fake_run)

    aggregate, per_submission = code_evaluator._compute_jplag_similarity(
        ["public int answer() { return 1; }", "public int answer() { return 2; }"],
        ["public int answer() { return 1; }", "public int answer() { return 0; }"],
        output_dir=tmp_path / "output",
        jplag_jar=jplag_jar,
    )

    assert aggregate == pytest.approx(0.6)
    assert per_submission == pytest.approx([0.8, 0.4])
    assert captured["command"][:3] == ["java", "-jar", str(jplag_jar.resolve())]
    assert "--csv-export" in captured["command"]
    assert captured["kwargs"] == {
        "check": False,
        "capture_output": True,
        "text": True,
    }


def test_compute_codebert_score_uses_java_f1_and_question_sources(monkeypatch):
    import code_bert_score

    captured = {}

    def fake_score(**kwargs):
        captured.update(kwargs)
        return ([0.8, 0.6], [0.7, 0.5], [0.75, 0.55], [0.71, 0.51])

    monkeypatch.setattr(code_bert_score, "score", fake_score)
    aggregate, per_submission = code_evaluator._compute_codebert_score(
        ["reference one", "reference two"],
        ["prediction one", "prediction two"],
        sources=["question one", "question two"],
    )

    assert aggregate == pytest.approx(0.65)
    assert per_submission == [
        {"precision": 0.8, "recall": 0.7, "f1": 0.75, "f3": 0.71},
        {"precision": 0.6, "recall": 0.5, "f1": 0.55, "f3": 0.51},
    ]
    assert captured == {
        "cands": ["prediction one", "prediction two"],
        "refs": ["reference one", "reference two"],
        "sources": ["question one", "question two"],
        "lang": "java",
        "batch_size": 16,
    }


def test_save_and_load_evaluation_inputs(tmp_path):
    records = [
        _record(
            uid="student",
            true_solution=1,
            predicted_solution=2,
            true_scores=[1, 0],
            code="public int truth() { return 1; }",
        )
    ]

    path = code_evaluator.save_evaluation_inputs(records, tmp_path)

    assert path == tmp_path / "code_generation_inputs.json"
    assert code_evaluator.load_evaluation_inputs(tmp_path) == records


def test_recompute_testcase_metrics_preserves_other_results(tmp_path, monkeypatch):
    generated_path = tmp_path / "generated_codes.json"
    generated_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "generation_llm_model": "org/generator",
                "custom_metadata": "keep-me",
                "metrics": {
                    "codebleu": 0.42,
                    "generated_code_rubric_accuracy": 0.75,
                    "generated_code_testcase_accuracy": 0.0,
                },
                "submissions": [
                    {
                        "uid": "student",
                        "source_question_id": "q1",
                        "generated_code": "public int answer() { return 1; }",
                        "ground_truth_testcase_scores": [1, 0],
                        "llm_raw_grading": "keep this grade",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "metrics.json").write_text(
        json.dumps(
            {
                "accuracy": 0.9,
                "codebleu": 0.42,
                "generated_code_testcase_accuracy": 0.0,
            }
        ),
        encoding="utf-8",
    )

    calls = []

    def fake_compile(record, generated_code, template_dir, testcase_dir=None):
        calls.append((record, generated_code, template_dir, testcase_dir))
        return {
            "score": 0.5,
            "testcases": [1, 1],
            "compile_returncode": 0,
        }

    monkeypatch.setattr(code_evaluator, "_compile_submission", fake_compile)

    testcase_metrics = code_evaluator.recompute_testcase_metrics(
        output_dir=tmp_path,
        template_dir=tmp_path / "question_template",
    )

    assert testcase_metrics["generated_code_testcase_accuracy"] == 0.5
    assert testcase_metrics["generated_code_testcase_count"] == 2
    assert len(calls) == 1
    saved_payload = json.loads(generated_path.read_text(encoding="utf-8"))
    assert saved_payload["custom_metadata"] == "keep-me"
    assert saved_payload["metrics"]["codebleu"] == 0.42
    assert saved_payload["metrics"]["generated_code_rubric_accuracy"] == 0.75
    assert saved_payload["metrics"]["generated_code_testcase_accuracy"] == 0.5
    assert saved_payload["submissions"][0]["llm_raw_grading"] == "keep this grade"
    assert saved_payload["submissions"][0]["generated_testcase_scores"] == [1, 1]
    saved_metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert saved_metrics["accuracy"] == 0.9
    assert saved_metrics["codebleu"] == 0.42
    assert saved_metrics["generated_code_testcase_accuracy"] == 0.5


def test_recompute_code_similarity_metrics_preserves_other_results(
    tmp_path,
    monkeypatch,
):
    generated_path = tmp_path / "generated_codes.json"
    generated_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "custom_metadata": "keep-me",
                "test_grading_llm_model": "org/old-grader",
                "metrics": {
                    "codebleu": 0.1,
                    "jplag_similarity": 0.2,
                    "codebert_score": 0.3,
                    "generated_code_rubric_accuracy": 0.75,
                    "generated_code_testcase_accuracy": 0.5,
                },
                "submissions": [
                    {
                        "uid": "student",
                        "question": "Write a Java method.",
                        "ground_truth_code": "reference",
                        "generated_code": "prediction",
                        "jplag_similarity": 0.2,
                        "codebert_score": {"f1": 0.3},
                        "evaluated_semantic_scores": {"Criterion 1": 1},
                        "compiler_result": {"testcases": [1, 0]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "metrics.json").write_text(
        json.dumps(
            {
                "accuracy": 0.9,
                "codebleu": 0.1,
                "generated_code_rubric_accuracy": 0.75,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(code_evaluator, "_compute_codebleu", lambda *_args: 0.4)
    monkeypatch.setattr(
        code_evaluator,
        "_compute_jplag_similarity",
        lambda *_args, **_kwargs: (0.5, [0.55]),
    )
    monkeypatch.setattr(
        code_evaluator,
        "_compute_codebert_score",
        lambda *_args, **_kwargs: (
            0.6,
            [{"precision": 0.5, "recall": 0.7, "f1": 0.6, "f3": 0.65}],
        ),
    )

    code_metrics = code_evaluator.recompute_code_similarity_metrics(
        output_dir=tmp_path,
    )

    assert code_metrics == {
        "codebleu": 0.4,
        "jplag_similarity": 0.5,
        "codebert_score": 0.6,
    }
    saved_payload = json.loads(generated_path.read_text(encoding="utf-8"))
    assert saved_payload["custom_metadata"] == "keep-me"
    assert saved_payload["test_grading_llm_model"] == "org/old-grader"
    assert saved_payload["metrics"]["generated_code_rubric_accuracy"] == 0.75
    assert saved_payload["metrics"]["generated_code_testcase_accuracy"] == 0.5
    assert saved_payload["submissions"][0]["jplag_similarity"] == 0.55
    assert saved_payload["submissions"][0]["codebert_score"]["f1"] == 0.6
    assert saved_payload["submissions"][0]["evaluated_semantic_scores"] == {
        "Criterion 1": 1
    }
    assert saved_payload["submissions"][0]["compiler_result"] == {"testcases": [1, 0]}
    saved_metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert saved_metrics["accuracy"] == 0.9
    assert saved_metrics["codebleu"] == 0.4
    assert saved_metrics["generated_code_rubric_accuracy"] == 0.75


def test_recompute_semantic_metrics_preserves_other_results(tmp_path):
    generated_path = tmp_path / "generated_codes.json"
    rubric = {
        "criterion": "Criterion 1",
        "description": "Returns one.",
        "solution_index": 1,
        "max_score": 1,
    }
    generated_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "custom_metadata": "keep-me",
                "test_grading_llm_model": "org/old-grader",
                "metrics": {
                    "codebleu": 0.4,
                    "generated_code_rubric_accuracy": 0.0,
                    "generated_code_testcase_accuracy": 0.5,
                },
                "submissions": [
                    {
                        "uid": "student",
                        "question": "Return one.",
                        "generated_code": "public int answer() { return 1; }",
                        "compiler_response": "Compilation succeeded.",
                        "semantic_rubrics": [rubric],
                        "ground_truth_rubric_scores": [{**rubric, "score": 1}],
                        "true_solution_index": 1,
                        "llm_raw_grading": "old grade",
                        "evaluated_semantic_scores": {"Criterion 1": 0},
                        "jplag_similarity": 0.45,
                        "compiler_result": {"testcases": [1, 0]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "metrics.json").write_text(
        json.dumps(
            {
                "accuracy": 0.9,
                "codebleu": 0.4,
                "generated_code_rubric_accuracy": 0.0,
            }
        ),
        encoding="utf-8",
    )

    client = _FakeLLMClient(
        "grading",
        ['{"solution": 1, "scores": {"Criterion 1": 1}}'],
        [],
    )
    semantic_metrics = code_evaluator.recompute_semantic_metrics(
        output_dir=tmp_path,
        test_grading_llm_config=SimpleNamespace(
            model_name="org/grader",
            batch_size=1,
            max_tokens=128,
            temperature=0.0,
        ),
        llm_client_factory=lambda _config, *, purpose: client,
    )

    assert semantic_metrics["generated_code_rubric_accuracy"] == 1.0
    assert semantic_metrics["generated_code_graded_count"] == 1
    assert semantic_metrics["generated_code_rubric_count"] == 1
    saved_payload = json.loads(generated_path.read_text(encoding="utf-8"))
    assert saved_payload["custom_metadata"] == "keep-me"
    assert saved_payload["test_grading_llm_model"] == "org/grader"
    assert saved_payload["grading_llm_model"] == "org/grader"
    assert saved_payload["metrics"]["codebleu"] == 0.4
    assert saved_payload["metrics"]["generated_code_testcase_accuracy"] == 0.5
    assert saved_payload["submissions"][0]["llm_raw_grading"] != "old grade"
    assert saved_payload["submissions"][0]["evaluated_semantic_scores"] == {
        "Criterion 1": 1
    }
    assert saved_payload["submissions"][0]["jplag_similarity"] == 0.45
    assert saved_payload["submissions"][0]["compiler_result"] == {"testcases": [1, 0]}
    saved_metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert saved_metrics["accuracy"] == 0.9
    assert saved_metrics["codebleu"] == 0.4
    assert saved_metrics["generated_code_rubric_accuracy"] == 1.0


def test_recompute_semantic_metrics_retries_only_saved_quota_failures(tmp_path):
    generated_path = tmp_path / "generated_codes.json"
    rubric = {
        "criterion": "Criterion 1",
        "description": "Returns one.",
        "solution_index": 1,
        "max_score": 1,
    }
    quota_error = (
        "RateLimitError: Error code: 429 - {'error': {'message': "
        "'You have no credits remaining. Add credits to continue using the API "
        "at https://platform.openai.com/settings/organization/billing/', "
        "'type': 'insufficient_quota', 'param': None, "
        "'code': 'credit_balance_exhausted'}}"
    )

    def submission(uid, generated_code):
        return {
            "uid": uid,
            "question": "Return one.",
            "generated_code": generated_code,
            "compiler_response": "Compilation succeeded.",
            "semantic_rubrics": [rubric],
            "ground_truth_rubric_scores": [{**rubric, "score": 1}],
            "true_solution_index": 1,
        }

    already_graded = submission(
        "already-graded",
        "public int answer() { return 11; }",
    )
    already_graded.update(
        {
            "llm_raw_grading": "saved successful grade",
            "llm_grading": {
                "solution": 1,
                "scores": {"Criterion 1": 1},
            },
            "llm_grading_error": None,
            "evaluated_semantic_scores": {"Criterion 1": 0},
        }
    )
    retryable = submission(
        "retry-quota",
        "public int answer() { return 22; }",
    )
    retryable.update(
        {
            "llm_raw_grading": None,
            "llm_grading": None,
            "llm_grading_error": quota_error,
            "evaluated_semantic_scores": {"Criterion 1": -1},
        }
    )
    retained_failure = submission(
        "retain-other-error",
        "public int answer() { return 33; }",
    )
    retained_failure.update(
        {
            "llm_raw_grading": None,
            "llm_grading": None,
            "llm_grading_error": "ConnectionError: grading service unavailable",
            "evaluated_semantic_scores": {"Criterion 1": -1},
        }
    )
    generated_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "submissions": [already_graded, retryable, retained_failure],
            }
        ),
        encoding="utf-8",
    )

    events = []
    client = _FakeLLMClient(
        "grading",
        ['{"solution": 1, "scores": {"Criterion 1": 1}}'],
        events,
    )
    metrics = code_evaluator.recompute_semantic_metrics(
        output_dir=tmp_path,
        test_grading_llm_config=SimpleNamespace(
            model_name="org/grader",
            batch_size=8,
            max_tokens=128,
            temperature=0.0,
        ),
        llm_client_factory=lambda _config, *, purpose: client,
    )

    assert metrics["generated_code_graded_count"] == 2
    assert len(client.calls) == 1
    grading_prompts, _kwargs = client.calls[0]
    assert len(grading_prompts) == 1
    assert "return 22" in grading_prompts[0]
    assert "return 11" not in grading_prompts[0]
    assert "return 33" not in grading_prompts[0]
    assert events == ["call:grading", "close:grading"]

    saved_submissions = {
        item["uid"]: item
        for item in json.loads(generated_path.read_text(encoding="utf-8"))[
            "submissions"
        ]
    }
    saved_success = saved_submissions["already-graded"]
    assert saved_success["llm_raw_grading"] == "saved successful grade"
    assert saved_success["llm_grading"] == {
        "solution": 1,
        "scores": {"Criterion 1": 1},
    }
    assert saved_success["evaluated_semantic_scores"] == {"Criterion 1": 1}

    saved_retry = saved_submissions["retry-quota"]
    assert saved_retry["llm_grading_error"] is None
    assert saved_retry["llm_grading"] == {
        "solution": 1,
        "scores": {"Criterion 1": 1},
    }
    assert saved_retry["evaluated_semantic_scores"] == {"Criterion 1": 1}

    saved_failure = saved_submissions["retain-other-error"]
    assert saved_failure["llm_grading"] is None
    assert saved_failure["llm_grading_error"] == (
        "ConnectionError: grading service unavailable"
    )
    assert saved_failure["evaluated_semantic_scores"] == {"Criterion 1": -1}
