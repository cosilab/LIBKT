import json

import pytest
from torch.utils.data import DataLoader

from libkt.config import ExperimentConfig
from libkt.data.dataset import LIBKTDataset, libkt_collate
from libkt.data.schema import Dataset
from libkt.evaluation import llm_evaluator
from libkt.evaluation.llm_evaluator import LLMKTEvaluator
from libkt.llm.usage import LLMResponse


class _QuestionWithoutRubricAccess:
    id = "q1"
    content = "Write a function that returns its input."

    @property
    def rubrics(self):
        raise AssertionError("norubric generation must not inspect rubrics")

    @property
    def skill_ids(self):
        raise AssertionError("norubric generation must not inspect target skills")


def test_norubric_prompt_uses_only_question_code_and_overall_history():
    question = _QuestionWithoutRubricAccess()
    schema = type("Schema", (), {"questions": [question]})()
    prompt = LLMKTEvaluator.build_prompt(
        schema,
        question,
        [
            [
                {
                    "question_id": "q1",
                    "answer_text": "previous code",
                    "rubric_scores": ["hidden rubric score"],
                    "solution_index": 999,
                    "score": 0.0,
                }
            ]
        ],
        answer_template="def answer(value):",
        first_history_time_step=3,
        include_rubrics=False,
    )

    assert question.content in prompt
    assert "def answer(value):" in prompt
    assert "previous code" in prompt
    assert "Time step 3" in prompt
    assert "Observed overall correctness (score): 0.0" in prompt
    assert '"student_response"' in prompt
    for hidden in ("rubric", "solution_index", "999", "skill", "mastery"):
        assert hidden not in prompt


@pytest.mark.parametrize(
    "response, error",
    [
        ({"student_response": "return value"}, None),
        ({"student_response": ""}, "student_response is missing or empty."),
    ],
)
def test_norubric_parser_requires_only_code(response, error):
    parsed = LLMKTEvaluator.parse_prediction(
        json.dumps(response), _QuestionWithoutRubricAccess(), include_rubrics=False
    )

    assert parsed["parse_error"] == error
    assert parsed["student_response"] == response["student_response"]
    assert set(parsed) == {
        "student_response",
        "raw_response",
        "token_usage",
        "parse_error",
    }


@pytest.mark.parametrize("rubric_kind", ["semantic", "generic", "none"])
def test_norubric_evaluation_saves_code_without_direct_predictions(
    tmp_path, monkeypatch, rubric_kind
):
    semantic = rubric_kind == "semantic"
    rubrics = (
        []
        if rubric_kind == "none"
        else [
            {
                "id": "hidden-rubric",
                "description": "hidden rubric description",
                "skill_ids": [0],
                "solution_index": 1 if semantic else None,
            }
        ]
    )
    schema = Dataset.from_dict(
        "toy",
        {
            "skills": [{"id": 0, "name": "hidden skill"}],
            "questions": [
                {
                    "id": "q1",
                    "content": "Return the input.",
                    "skill_ids": [0],
                    "rubrics": rubrics,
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
                                    "answer_text": "return value",
                                    "rubric_scores": [1] if rubrics else [],
                                    "score": 1.0,
                                    "solution_index": 1 if semantic else None,
                                }
                            ],
                        }
                        for t in range(3)
                    ],
                }
            ],
        },
    )
    loader = DataLoader(LIBKTDataset(schema), batch_size=1, collate_fn=libkt_collate)
    config = ExperimentConfig(exp_name="toy_norubric")
    config.training.include_rubrics = False
    config.training.include_testcase_scores = True
    config.generation_llm.model_name = "test/model"

    class Client:
        prompts = []
        closed = False

        def generate(self, prompts, **kwargs):
            self.prompts.extend(prompts)
            return [
                LLMResponse(
                    json.dumps({"student_response": "```python\nreturn value\n```"}),
                    {"input_tokens": 10, "output_tokens": 20, "reasoning_tokens": 5},
                )
                for _ in prompts
            ]

        def close(self):
            self.closed = True

    def forbidden(*args, **kwargs):
        pytest.fail("norubric must not produce direct predictions or metrics")

    for name in (
        "compute_metrics",
        "compute_solution_balanced_accuracy",
        "compute_testcase_metrics",
    ):
        monkeypatch.setattr(llm_evaluator, name, forbidden)
    for name in (
        "_question_skill_ids",
        "_question_rubric_indices",
        "append_prediction_rows",
    ):
        monkeypatch.setattr(LLMKTEvaluator, name, forbidden)

    client = Client()
    evaluator = LLMKTEvaluator(
        config, output_dir=tmp_path, llm_client_factory=lambda *a, **k: client
    )
    evaluator.evaluate(loader)
    evaluator.save_metrics()
    evaluator.save_predictions()

    assert client.closed
    assert len(client.prompts) == 2
    assert all("hidden" not in prompt for prompt in client.prompts)
    assert set(evaluator.metrics) == {
        "llmkt_prediction_count",
        "llmkt_parse_failure_count",
        "evaluation_seconds",
        "llm_token_usage",
    }
    assert evaluator.metrics["llmkt_prediction_count"] == 2
    assert evaluator.metrics["llmkt_parse_failure_count"] == 0
    usage = evaluator.metrics["llm_token_usage"]["generation"]
    assert usage["input_tokens"] == 20
    assert usage["output_tokens"] == 40
    assert usage["reasoning_tokens"] == 10
    assert evaluator.predictions == []
    assert evaluator.student_predictions == {}

    generated = json.loads((tmp_path / "generated_codes.json").read_text())
    records = generated["submissions"]
    assert len(records) == 2
    assert generated["metrics"] == {}
    for record in records:
        assert record["generated_code"] == "return value"
        assert record["ground_truth_code"] == "return value"
        assert record["llm_parse_error"] is None
        for field in (
            "student_skill_state",
            "predicted_solution_index",
            "predicted_solution_probability",
            "predicted_rubric_scores",
        ):
            assert field not in record
        if semantic:
            # Reference rubrics remain available only to generated-code grading.
            assert (
                record["semantic_rubrics"][0]["description"]
                == "hidden rubric description"
            )
            assert record["ground_truth_rubric_scores"][0]["score"] == 1
    saved_inputs = json.loads((tmp_path / "code_generation_inputs.json").read_text())
    assert saved_inputs["submissions"] == records

    def fail_factory(*args, **kwargs):
        pytest.fail("completed code generations must be reusable from cache")

    resumed = LLMKTEvaluator(
        config, output_dir=tmp_path, llm_client_factory=fail_factory
    )
    resumed.evaluate(loader)
    assert resumed.metrics["llmkt_prediction_count"] == 2
    assert resumed.metrics["llm_token_usage"] == evaluator.metrics["llm_token_usage"]
