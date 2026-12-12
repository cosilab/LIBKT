import math

from libkt.config import LLMConfig
from libkt.data.schema import Question, Rubric, Skill
from libkt.llm.likelihood_byskillv2 import BySkillAnswerLikelihoodScorerV2


class FakeTokenizer:
    bos_token = "<s>"
    eos_token = "</s>"
    chat_template = "{{ messages[0]['content'] }}"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return self.bos_token + messages[0]["content"]

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": text.split()}


class FakeBySkillV2LikelihoodClient:
    raw_probs = {
        "function": {
            "Yes": 0.6,
            "No": 0.2,
        },
        "if_statement": {
            "Yes": 0.1,
            "No": 0.4,
        },
    }

    def __init__(self):
        self.batch_calls = []
        self.tokenizer = FakeTokenizer()

    @staticmethod
    def _skill_label_from_prefix(prefix: str) -> str:
        marker = 'mastery of skill "'
        start = prefix.index(marker) + len(marker)
        end = prefix.index('"', start)
        return prefix[start:end]

    @staticmethod
    def _stats(probability: float, continuation: str):
        log_likelihood = math.log(probability)
        return {
            "log_likelihood": log_likelihood,
            "likelihood": probability,
            "avg_log_likelihood": log_likelihood,
            "avg_likelihood": probability,
            "num_tokens": 1,
            "token_logprobs": [log_likelihood],
            "tokens": [continuation],
        }

    def score_continuations(self, prefixes, continuations):
        self.batch_calls.extend(
            [
                (prefix, continuation)
                for prefix, continuation in zip(prefixes, continuations)
            ]
        )

        stats = []
        for prefix, continuation in zip(prefixes, continuations):
            skill_label = self._skill_label_from_prefix(prefix)
            stats.append(
                self._stats(
                    self.raw_probs[skill_label][continuation],
                    continuation,
                )
            )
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
        Skill(
            id=2,
            name="recursion",
            description="Ability to use recursive definitions",
            prerequisites=[0, 1],
        ),
    ]


def test_byskillv2_likelihood_multiplies_normalized_per_skill_probabilities():
    fake_client = FakeBySkillV2LikelihoodClient()
    scorer = BySkillAnswerLikelihoodScorerV2(LLMConfig(), client=fake_client)

    result = scorer.likelihood(
        questions=[_question()],
        skills=_skills(),
        answer_texts=["def fact(n): return 1 if n == 0 else n * fact(n - 1)"],
        skill_states=[{0: 1, 1: 0}],
        observed_rubric_scores=[[1, 0]],
    )[0]

    p_function_mastered = 0.6 / (0.6 + 0.2)
    p_if_not_mastered = 0.4 / (0.1 + 0.4)
    expected = p_function_mastered * p_if_not_mastered

    assert math.isclose(result.likelihood, expected)
    assert result.num_tokens == 2
    assert len(result.token_logprobs) == 2
    assert math.isclose(result.token_logprobs[0], math.log(p_function_mastered))
    assert math.isclose(result.token_logprobs[1], math.log(p_if_not_mastered))

    assert len(fake_client.batch_calls) == 4
    assert {continuation for _, continuation in fake_client.batch_calls} == {
        "Yes",
        "No",
    }

    function_prefix = next(
        prefix
        for prefix, continuation in fake_client.batch_calls
        if continuation == "Yes" and 'mastery of skill "function"' in prefix
    )
    assert "Write a recursive factorial function." in function_prefix
    assert 'Skill "function"' in function_prefix
    assert function_prefix.endswith(
        'Does the answer demonstrate mastery of skill "function"?\n'
    )


def test_byskillv2_likelihood_cache_deduplicates_repeated_contexts():
    fake_client = FakeBySkillV2LikelihoodClient()
    scorer = BySkillAnswerLikelihoodScorerV2(LLMConfig(), client=fake_client)

    kwargs = {
        "questions": [_question(), _question()],
        "skills": _skills(),
        "answer_texts": ["Use a base case.", "Use a base case."],
        "skill_states": [{0: 1, 1: 0}, {0: 1, 1: 0}],
        "observed_rubric_scores": [[1, 0], [1, 0]],
        "batch_size": 2,
    }

    first = scorer.likelihood(**kwargs)
    second = scorer.likelihood(**kwargs)

    assert len(first) == 2
    assert len(second) == 2
    assert len(fake_client.batch_calls) == 4
