import json
from pathlib import Path
from types import SimpleNamespace

from libkt.config import ExperimentConfig
from libkt.evaluation import em_evaluator_code as code_evaluator
from libkt.llm.grading import build_grading_prompt
from libkt.main import (
    _code_language,
    _is_falconcode62,
    _resolve_code_dataset_dir,
    _resolve_config_data_path,
)


def test_falcon_configs_resolve_converted_data_and_python_assets(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    config_root = project_root / "configs"
    config_paths = sorted((config_root / "falconcode62").rglob("*.json"))
    assert config_paths

    dataset_dir = tmp_path / "data" / "FalconCode"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "dataset.json").write_text("{}", encoding="utf-8")
    for name in ("question_template", "answer_template", "testcases"):
        (dataset_dir / name).mkdir()

    for config_path in config_paths:
        config = ExperimentConfig.from_json(config_path)
        local_config_path = tmp_path / "configs" / config_path.relative_to(config_root)
        local_config_path.parent.mkdir(parents=True, exist_ok=True)
        local_config_path.write_text(config_path.read_text(), encoding="utf-8")
        dataset_path = _resolve_config_data_path(config, local_config_path)
        assets_dir = _resolve_code_dataset_dir(config)

        assert dataset_path == dataset_dir / "dataset.json"
        assert dataset_path.is_file()
        assert (assets_dir / "question_template").is_dir()
        assert (assets_dir / "answer_template").is_dir()
        assert (assets_dir / "testcases").is_dir()
        assert _is_falconcode62(config)
        assert _code_language(config) == "python"


def test_python_semantic_grading_prompt_matches_falconcode_contract():
    prompt = build_grading_prompt(
        question="Read two integers and print their sum.",
        semantic_rubrics=[
            {
                "solution": 1,
                "criterion": "Criterion 1",
                "description": "Adds the two values.",
                "max_score": 2,
            }
        ],
        code_submission="print(int(input()) + int(input()))",
        compiler_response="Python grader exit code: 0",
        language="python",
    )

    assert "Python programming question" in prompt
    assert "Python interpreter" in prompt
    assert "Interpreter Response:" in prompt
    assert "Java compiler" not in prompt
    assert "Adds the two values. [2 marks]" in prompt
    assert '"solution": <solution_index>' in prompt


def test_python_testcase_grading_runs_generated_submission(tmp_path):
    question_id = "q_4_lsn1_helloworld"
    template_dir = tmp_path / "question_template"
    testcase_dir = tmp_path / "testcases"
    template_dir.mkdir()
    testcase_dir.mkdir()
    template = """from cs110 import autograder
import json

results = []
{% for TEST in TESTCASES %}
output, error = autograder.run_script("lsn1_helloworld.py", [])
expected = json.loads({{ TEST.expected | tojson | tojson }})
results.append(int(not error and output.strip() == expected))
{% endfor %}
for result in results:
    print("Unit Test Returned:", result)
"""
    (template_dir / f"{question_id}.py").write_text(template, encoding="utf-8")
    (testcase_dir / f"{question_id}.json").write_text(
        json.dumps([{"input": [], "expected": "Hello World"}]),
        encoding="utf-8",
    )

    passed = code_evaluator._compile_submission(
        {"source_question_id": question_id},
        "print('Hello World')\n",
        template_dir,
        testcase_dir,
        language="python",
    )
    failed = code_evaluator._compile_submission(
        {"source_question_id": question_id},
        "print('Goodbye')\n",
        template_dir,
        testcase_dir,
        language="python",
    )

    assert passed["returncode"] == 0
    assert passed["testcases"] == [1]
    assert passed["score"] == 1.0
    assert failed["testcases"] == [0]
    assert failed["score"] == 0.0


def test_python_fences_and_template_extension_are_supported(tmp_path):
    answer_dir = tmp_path / "answer_template"
    answer_dir.mkdir()
    (answer_dir / "q_demo.py").write_text("# starter\n", encoding="utf-8")
    record = {"source_question_id": "q_demo", "code_language": "python"}

    assert (
        code_evaluator._load_answer_template(
            record,
            answer_dir,
            language="python",
        )
        == "# starter\n"
    )
    assert (
        code_evaluator._strip_code_fence("```python\nprint('ok')\n```") == "print('ok')"
    )
    assert (
        "Return only the Python submission"
        in code_evaluator.build_generation_prompt(
            record,
            "# starter",
        )
    )


def test_python_jplag_uses_python3_and_py_sources(tmp_path, monkeypatch):
    jar_path = tmp_path / "jplag.jar"
    jar_path.write_bytes(b"placeholder")
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        generated_root = Path(command[command.index("--new") + 1])
        source_path = generated_root / "pair_00000000_generated" / "submission.py"
        assert source_path.read_text(encoding="utf-8") == "print('generated')\n"
        result_path = Path(command[command.index("--result-file") + 1])
        csv_dir = result_path.with_suffix("")
        csv_dir.mkdir()
        (csv_dir / "results.csv").write_text(
            "submissionName1,submissionName2,averageSimilarity,maxSimilarity\n"
            "generated/pair_00000000_generated,"
            "reference/pair_00000000_reference,0.75,0.8\n",
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(code_evaluator.subprocess, "run", fake_run)
    aggregate, pair_scores = code_evaluator._compute_jplag_similarity(
        ["print('reference')\n"],
        ["print('generated')\n"],
        output_dir=tmp_path / "output",
        jplag_jar=jar_path,
        language="python",
    )

    assert captured["command"][captured["command"].index("--language") + 1] == "python3"
    assert aggregate == 0.75
    assert pair_scores == [0.75]


def test_python_generated_code_evaluation_is_language_aware(tmp_path, monkeypatch):
    question_id = "q_4_lsn1_helloworld"
    template_dir = tmp_path / "question_template"
    answer_dir = tmp_path / "answer_template"
    testcase_dir = tmp_path / "testcases"
    template_dir.mkdir()
    answer_dir.mkdir()
    testcase_dir.mkdir()
    (template_dir / f"{question_id}.py").write_text(
        """from cs110 import autograder
import json

results = []
{% for TEST in TESTCASES %}
output, error = autograder.run_script("lsn1_helloworld.py", [])
expected = json.loads({{ TEST.expected | tojson | tojson }})
results.append(int(not error and output.strip() == expected))
{% endfor %}
for result in results:
    print("Unit Test Returned:", result)
""",
        encoding="utf-8",
    )
    (answer_dir / f"{question_id}.py").write_text("# starter\n", encoding="utf-8")
    (testcase_dir / f"{question_id}.json").write_text(
        json.dumps([{"input": [], "expected": "Hello World"}]),
        encoding="utf-8",
    )
    rubric = {
        "criterion": "Criterion 1",
        "description": "Prints Hello World.",
        "solution_index": 1,
        "max_score": 1,
    }
    records = [
        {
            "uid": "student",
            "source_question_id": question_id,
            "question": "Print Hello World.",
            "student_skill_state": [],
            "true_solution_index": 1,
            "predicted_solution_index": 1,
            "predicted_rubric_scores": [{**rubric, "predicted_score": 1}],
            "semantic_rubrics": [rubric],
            "ground_truth_rubric_scores": [{**rubric, "score": 1}],
            "ground_truth_testcase_scores": [1],
            "ground_truth_code": "print('Hello World')\n",
        }
    ]
    prompts = {}

    class FakeClient:
        def __init__(self, purpose):
            self.purpose = purpose

        def chat_template(self, batch, **_kwargs):
            prompts[self.purpose] = list(batch)
            if self.purpose == "code-generation":
                return ["```python\nprint('Hello World')\n```"]
            return ['{"solution": 1, "scores": {"Criterion 1": 1}}']

        def close(self):
            return None

    def assert_python_codebleu(references, predictions, *, language):
        assert language == "python"
        assert references == ["print('Hello World')\n"]
        assert predictions == ["print('Hello World')\n"]
        return 1.0

    def assert_python_jplag(references, predictions, *, language, **_kwargs):
        assert language == "python"
        assert references == ["print('Hello World')\n"]
        assert predictions == ["print('Hello World')\n"]
        return 1.0, [1.0]

    def assert_python_codebert(references, predictions, *, language, **_kwargs):
        assert language == "python"
        assert references == ["print('Hello World')\n"]
        assert predictions == ["print('Hello World')\n"]
        return 1.0, [{"precision": 1.0, "recall": 1.0, "f1": 1.0, "f3": 1.0}]

    monkeypatch.setattr(code_evaluator, "_compute_codebleu", assert_python_codebleu)
    monkeypatch.setattr(
        code_evaluator, "_compute_jplag_similarity", assert_python_jplag
    )
    monkeypatch.setattr(
        code_evaluator, "_compute_codebert_score", assert_python_codebert
    )

    metrics = code_evaluator.evaluate(
        records,
        generation_llm_config=SimpleNamespace(
            model_name="generator", batch_size=1, max_tokens=64, temperature=0.0
        ),
        test_grading_llm_config=SimpleNamespace(
            model_name="grader", batch_size=1, max_tokens=64, temperature=0.0
        ),
        output_dir=tmp_path / "results",
        template_dir=template_dir,
        answer_template_dir=answer_dir,
        testcase_dir=testcase_dir,
        llm_client_factory=lambda _config, *, purpose: FakeClient(purpose),
    )

    assert "Python code submission" in prompts["code-generation"][0]
    assert "Python interpreter" in prompts["grading"][0]
    assert metrics["generated_code_testcase_accuracy"] == 1.0
    payload = json.loads(
        (tmp_path / "results/generated_codes.json").read_text(encoding="utf-8")
    )
    assert payload["submissions"][0]["code_language"] == "python"
    assert payload["submissions"][0]["compiler_result"]["testcases"] == [1]
