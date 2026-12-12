import math

from libkt.config import LLMConfig
from libkt.data.schema import Question, Rubric, Skill
from libkt.llm.likelihood import LLMLikelihood
from libkt.llm.likelihood_verbose import (
    VerboseAnswerLikelihoodScorer,
)


class FakeTokenizer:
    bos_token = "<s>"
    eos_token = "</s>"
    chat_template = "{{ messages[0]['content'] }}"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return self.bos_token + messages[0]["content"]

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": text.split()}


class FakeVerboseLikelihoodClient:
    def __init__(self):
        self.batch_calls = []
        self.tokenizer = FakeTokenizer()

    @staticmethod
    def _stats(log_likelihood):
        return {
            "log_likelihood": log_likelihood,
            "likelihood": math.exp(log_likelihood),
            "avg_log_likelihood": log_likelihood,
            "avg_likelihood": math.exp(log_likelihood),
            "num_tokens": 1,
            "token_logprobs": [log_likelihood],
        }

    @staticmethod
    def _score_from_continuation(continuation):
        prefix = '{"score": '
        suffix = "}"
        assert continuation.startswith(prefix)
        assert continuation.endswith(suffix)
        return int(continuation[len(prefix) : -len(suffix)])

    def score_continuations(self, prefixes, continuations):
        self.batch_calls.extend(
            [
                (prefix, continuation)
                for prefix, continuation in zip(prefixes, continuations)
            ]
        )
        stats = []
        for continuation in continuations:
            score = self._score_from_continuation(continuation)
            stats.append(self._stats(math.log(score + 1)))
        return stats


def _question() -> Question:
    return Question(
        id="q1",
        content="Write a recursive factorial function.",
        skill_ids=[0, 1],
        rubrics=[
            Rubric(id="r1", description="Has a base case", skill_ids=[0, 1]),
            Rubric(id="r2", description="Uses a recursive call", skill_ids=[0]),
        ],
    )


def _skills():
    return [
        Skill(id=0, name="function", description="Ability to write functions"),
        Skill(id=1, name="if_statement", description="Ability to write if statements"),
    ]


def test_verbose_likelihood_normalizes_score_distribution_before_expectation():
    fake_client = FakeVerboseLikelihoodClient()
    scorer = VerboseAnswerLikelihoodScorer(LLMConfig(), client=fake_client)

    result = scorer.likelihood(
        questions=[_question()],
        skills=_skills(),
        answer_texts=["def fact(n): return 1 if n == 0 else n * fact(n - 1)"],
        skill_states=[{0: True, 1: False}],
        observed_rubric_scores=[[1, 0]],
    )[0]

    assert isinstance(result, LLMLikelihood)
    assert len(fake_client.batch_calls) == 11
    assert {continuation for _, continuation in fake_client.batch_calls} == {
        f'{{"score": {score}}}' for score in range(11)
    }

    total_weight = sum(score + 1 for score in range(11))
    expected_score = sum(score * (score + 1) for score in range(11)) / total_weight

    assert result.num_tokens == 11
    assert math.isclose(result.likelihood, expected_score / 10)

    prefix = fake_client.batch_calls[0][0]
    assert "Write a recursive factorial function." in prefix
    assert "Student answer:" in prefix
    assert "Has a base case: PASSED" in prefix


def test_verbose_likelihood_cache_deduplicates_repeated_contexts():
    fake_client = FakeVerboseLikelihoodClient()
    scorer = VerboseAnswerLikelihoodScorer(LLMConfig(), client=fake_client)

    kwargs = {
        "questions": [_question(), _question()],
        "skills": _skills(),
        "answer_texts": ["Use a base case.", "Use a base case."],
        "skill_states": [{0: True, 1: False}, {0: True, 1: False}],
        "observed_rubric_scores": [[1, 0], [1, 0]],
        "batch_size": 2,
    }

    first = scorer.likelihood(**kwargs)
    second = scorer.likelihood(**kwargs)

    assert len(first) == 2
    assert len(second) == 2
    assert first[0].token_logprobs == first[1].token_logprobs
    assert second[0].token_logprobs == first[0].token_logprobs
    assert len(fake_client.batch_calls) == 11
