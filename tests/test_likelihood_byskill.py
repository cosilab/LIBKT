import math

from libkt.config import LLMConfig
from libkt.data.schema import Question, Rubric, Skill
from libkt.llm.likelihood_byskill import (
    BySkillAnswerLikelihoodScorer,
)


class FakeTokenizer:
    bos_token = "<s>"
    eos_token = "</s>"
    chat_template = "{{ messages[0]['content'] }}"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return self.bos_token + messages[0]["content"]

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": text.split()}


class FakeBySkillLikelihoodClient:
    def __init__(self):
        self.batch_calls = []
        self.tokenizer = FakeTokenizer()

    @classmethod
    def _stats(cls, continuation):
        token_probs = []
        selected_tokens = []
        selected_logprobs = []
        for token in cls._tokens_from_continuation(continuation):
            selected_tokens.append(token)
            bit = BySkillAnswerLikelihoodScorer._single_bit_carried_by_token(token)
            if bit is None:
                token_probs.append({token: 1.0})
                selected_logprobs.append(0.0)
                continue
            probs = {"0": 0.4, "1": 0.6}
            token_probs.append(probs)
            selected_logprobs.append(math.log(probs[bit]))

        log_likelihood = sum(selected_logprobs)
        return {
            "log_likelihood": log_likelihood,
            "likelihood": math.exp(log_likelihood),
            "avg_log_likelihood": log_likelihood / len(token_probs),
            "avg_likelihood": math.exp(log_likelihood / len(token_probs)),
            "num_tokens": len(token_probs),
            "token_logprobs": token_probs,
            "tokens": selected_tokens,
            "selected_token_logprobs": selected_logprobs,
            "selected_tokens": selected_tokens,
        }

    @staticmethod
    def _tokens_from_continuation(continuation):
        tokens = []
        idx = 0
        while idx < len(continuation):
            char = continuation[idx]
            if char in "01":
                prefix = " " if idx > 0 and continuation[idx - 1] == " " else ""
                tokens.append(prefix + char)
            elif char != " ":
                tokens.append(char)
            idx += 1
        return tokens

    def score_continuations(self, prefixes, continuations):
        self.batch_calls.extend(
            [
                (prefix, continuation)
                for prefix, continuation in zip(prefixes, continuations)
            ]
        )
        for continuation in continuations:
            assert "[" not in continuation
            assert not continuation.endswith(self.tokenizer.eos_token)
        return [self._stats(continuation) for continuation in continuations]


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


def test_byskill_likelihood_normalizes_all_skill_state_combinations():
    fake_client = FakeBySkillLikelihoodClient()
    scorer = BySkillAnswerLikelihoodScorer(LLMConfig(), client=fake_client)

    result = scorer.likelihood(
        questions=[_question()],
        skills=_skills(),
        answer_texts=["def fact(n): return 1 if n == 0 else n * fact(n - 1)"],
        skill_states=[{0: 0, 1: 1}],
        observed_rubric_scores=[[1, 0]],
    )[0]

    assert math.isclose(result.likelihood, 0.4 * 0.6)
    assert result.token_logprobs == [math.log(0.4), math.log(0.6)]

    assert len(fake_client.batch_calls) == 4
    assert {continuation for _, continuation in fake_client.batch_calls} == {
        "function: 0\nif_statement: 0",
        "function: 0\nif_statement: 1",
        "function: 1\nif_statement: 0",
        "function: 1\nif_statement: 1",
    }
    first_prefix = next(
        prefix
        for prefix, continuation in fake_client.batch_calls
        if continuation == "function: 0\nif_statement: 1"
    )
    assert "Write a recursive factorial function." in first_prefix
    assert 'Skill "function"' in first_prefix
    assert "Python list" not in first_prefix
    assert first_prefix.endswith("Student mastery states:\n")


def test_state_bit_logprobs_reads_numeric_logprobs_from_split_bit_tokens():
    stats = {
        "token_logprobs": [
            -5.453655242919922,
            -0.08854489028453827,
            -0.006764607038348913,
            -0.031598180532455444,
            -0.5786113739013672,
            -0.00046230596490204334,
            -0.003408457851037383,
            -1.2244884967803955,
            -0.0005849081207998097,
            -0.002662092447280884,
            -0.695702850818634,
            -0.0005696581210941076,
            -0.0009096298599615693,
            -0.4301750957965851,
            -0.0006333967321552336,
            -0.0009197533945553005,
            -0.281973659992218,
            -5.2659125328063965,
            -0.0042399754747748375,
        ],
        "tokens": [
            "[",
            "0",
            ",",
            "Ġ",
            "0",
            ",",
            "Ġ",
            "0",
            ",",
            "Ġ",
            "0",
            ",",
            "Ġ",
            "0",
            ",",
            "Ġ",
            "0",
            "]",
            "<|eot_id|>",
        ],
    }

    assert BySkillAnswerLikelihoodScorer._state_bit_logprobs_from_stats(
        stats,
        (0, 0, 0, 0, 0, 0),
    ) == [
        -0.08854489028453827,
        -0.5786113739013672,
        -1.2244884967803955,
        -0.695702850818634,
        -0.4301750957965851,
        -0.281973659992218,
    ]


def test_state_bit_logprobs_ignores_digits_in_skill_labels():
    stats = {
        "token_logprobs": [
            0.0,
            0.0,
            -0.7,
            0.0,
            0.0,
            -0.2,
            0.0,
        ],
        "tokens": [
            "Skill",
            " 1:",
            " 0",
            "\n",
            "Skill 2:",
            " 1",
            "</s>",
        ],
    }

    assert BySkillAnswerLikelihoodScorer._state_bit_logprobs_from_stats(
        stats,
        (0, 1),
    ) == [-0.7, -0.2]


def test_byskill_likelihood_cache_deduplicates_repeated_contexts():
    fake_client = FakeBySkillLikelihoodClient()
    scorer = BySkillAnswerLikelihoodScorer(LLMConfig(), client=fake_client)

    kwargs = {
        "questions": [_question(), _question()],
        "skills": _skills(),
        "answer_texts": ["Use a base case.", "Use a base case."],
        "skill_states": [{0: 0, 1: 1}, {0: 0, 1: 1}],
        "observed_rubric_scores": [[1, 0], [1, 0]],
        "batch_size": 2,
    }

    first = scorer.likelihood(**kwargs)
    second = scorer.likelihood(**kwargs)

    assert len(first) == 2
    assert len(second) == 2
    assert len(fake_client.batch_calls) == 4
