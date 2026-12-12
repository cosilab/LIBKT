import pytest

from libkt.data.schema import Dataset, Question, Rubric, Skill
from libkt.evaluation.llm_evaluator import LLMKTEvaluator


def test_llmkt_history_includes_rubrics_by_default() -> None:
    question = Question(
        id="q1",
        content="question",
        skill_ids=[0],
        rubrics=[Rubric(id="r1", description="criterion", skill_ids=[0])],
    )
    schema = Dataset(questions=[question], skills=[Skill(id=0, name="skill")])
    history = LLMKTEvaluator._format_history(
        schema,
        [[{"question_id": "q1", "rubric_scores": [1], "score": 0.0}]],
        first_time_step=3,
    )

    assert "Time step 3" in history
    assert "Observed rubric scores:" in history
    assert "rubric_id=r1; criterion=criterion; score=1; skills=[0:skill]" in history
    assert "Observed overall correctness" not in history


def test_llmkt_history_without_score_does_not_use_rubric_scores() -> None:
    schema = Dataset(questions=[Question(id="q1", content="question")])
    history = LLMKTEvaluator._format_history(
        schema,
        [[{"question_id": "q1", "rubric_scores": [1]}]],
        first_time_step=0,
        include_rubrics=False,
    )

    assert "Observed overall correctness (score): (unavailable)" in history
    assert "rubric" not in history


@pytest.mark.parametrize("include_rubrics", [False, True])
def test_llmkt_empty_history(include_rubrics) -> None:
    assert (
        LLMKTEvaluator._format_history(
            Dataset(), [], first_time_step=0, include_rubrics=include_rubrics
        )
        == "No previous interactions are included."
    )
