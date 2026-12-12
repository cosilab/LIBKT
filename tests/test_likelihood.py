import math

import pytest

from libkt.config import LLMConfig
from libkt.data.schema import Question, Rubric, Skill
from libkt.llm.likelihood import AnswerLikelihoodScorer, LLMLikelihood
from libkt.llm.vllm_client import VLLMClient
from libkt.utils.tools import _vllm_serve_command


class FakeTokenizer:
    bos_token = "<s>"
    eos_token = "</s>"
    chat_template = "{{ messages[0]['content'] }}"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return self.bos_token + messages[0]["content"]

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": text.split()}


class FakeLikelihoodClient:
    def __init__(self):
        self.batch_calls = []
        self.tokenizer = FakeTokenizer()
        self.close_calls = 0

    @staticmethod
    def _stats(token_logprobs=None):
        if token_logprobs is None:
            token_logprobs = [-0.2, -0.3]
        log_likelihood = sum(token_logprobs)
        avg_log_likelihood = log_likelihood / len(token_logprobs)
        return {
            "log_likelihood": log_likelihood,
            "likelihood": math.exp(log_likelihood),
            "avg_log_likelihood": avg_log_likelihood,
            "avg_likelihood": math.exp(avg_log_likelihood),
            "num_tokens": len(token_logprobs),
            "token_logprobs": token_logprobs,
            "tokens": [f"token_{i}" for i in range(len(token_logprobs))],
        }

    def score_continuations(self, prefixes, continuations):
        self.batch_calls.extend(
            [
                (prefix, continuation)
                for prefix, continuation in zip(prefixes, continuations)
            ]
        )
        return [self._stats([-0.1 * (i + 1)]) for i in range(len(prefixes))]

    def close(self):
        self.close_calls += 1


class FakeTokenizerWithoutChatTemplate(FakeTokenizer):
    chat_template = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        raise ValueError(
            "Cannot use chat template functions because tokenizer.chat_template is not set"
        )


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
        Skill(id=2, name="loop", description="Ability to write loops"),
    ]


def test_answer_likelihood_builds_conditioning_prompt_and_returns_stats():
    fake_client = FakeLikelihoodClient()
    scorer = AnswerLikelihoodScorer(LLMConfig(mode="genprob"), client=fake_client)

    result = scorer.likelihood(
        questions=[_question()],
        skills=_skills(),
        answer_texts=["def fact(n): return 1 if n == 0 else n * fact(n - 1)"],
        skill_states=[{0: True, 1: False}],
        observed_rubric_scores=[[1, 0]],
    )[0]

    assert isinstance(result, LLMLikelihood)
    assert result.num_tokens == 1
    assert result.token_logprobs == [-0.1]
    assert math.isclose(result.log_likelihood, -0.1)

    prefix, continuation = fake_client.batch_calls[0]
    assert "Write a recursive factorial function." in prefix
    assert 'Skill "if_statement": NOT MASTERED' in prefix
    assert 'Skill "function": MASTERED' in prefix
    assert prefix.endswith("Student answer:\n")
    assert continuation.startswith("def fact")
    assert continuation.endswith("</s>")


def test_answer_likelihood_uses_plain_prompt_when_tokenizer_has_no_chat_template():
    fake_client = FakeLikelihoodClient()
    fake_client.tokenizer = FakeTokenizerWithoutChatTemplate()
    scorer = AnswerLikelihoodScorer(LLMConfig(mode="genprob"), client=fake_client)

    result = scorer.likelihood(
        questions=[_question()],
        answer_texts=["Use a base case and recurse."],
        skills=_skills(),
        skill_states=[{0: True, 1: False}],
        observed_rubric_scores=[[1, 1]],
    )[0]

    assert isinstance(result, LLMLikelihood)
    prefix, continuation = fake_client.batch_calls[0]
    assert prefix.startswith("Write the exact answer a student would provide")
    assert not prefix.startswith("<s>")
    assert "Student answer:\n" in prefix
    assert continuation == "Use a base case and recurse.</s>"


def test_user_prompt_content_matches_prefix_before_chat_template():
    fake_client = FakeLikelihoodClient()
    scorer = AnswerLikelihoodScorer(LLMConfig(mode="genprob"), client=fake_client)

    user_content = scorer.build_user_prompt_content(
        question=_question(),
        skills_by_id={skill.id: skill for skill in _skills()},
        skill_states={0: True, 1: False},
        observed_rubric_scores=[1, 0],
    )
    prefix = scorer.build_prompt_prefix(
        question=_question(),
        skills_by_id={skill.id: skill for skill in _skills()},
        skill_states={0: True, 1: False},
        observed_rubric_scores=[1, 0],
    )

    assert prefix == user_content
    assert prefix.endswith("Student answer:\n")


def test_vllm_serve_command_includes_lora_flags():
    command = _vllm_serve_command(
        "org/base-model",
        "http://localhost:8000",
        "generate",
        max_model_len=65536,
        gpu_ids=[1, 2],
        lora_adapter_path="/tmp/adapter",
        lora_model_name="libkt_lora_epoch_0001",
        lora_max_rank=32,
    )

    assert "--enable-lora" in command
    assert "--lora-modules libkt_lora_epoch_0001=/tmp/adapter" in command
    assert "--max-lora-rank 32" in command
    assert "--max-model-len 65536" in command
    assert "CUDA_VISIBLE_DEVICES=1,2" in command


def test_answer_likelihood_batch_handles_ragged_skills_and_rubrics():
    fake_client = FakeLikelihoodClient()
    scorer = AnswerLikelihoodScorer(LLMConfig(mode="genprob"), client=fake_client)

    second_question = Question(
        id="q2",
        content="Explain what a loop invariant is.",
        skill_ids=[2],
        rubrics=[Rubric(id="r3", description="Mentions preservation", skill_ids=[2])],
    )

    results = scorer.likelihood(
        questions=[_question(), second_question],
        skills=_skills(),
        answer_texts=["Use a base case and recurse.", "It stays true each iteration."],
        skill_states=[
            {0: True, 1: False},
            {0: True, 1: False, 2: 0.75},
        ],
        observed_rubric_scores=[
            [1, None],
            [0.5],
        ],
        batch_size=2,
    )

    assert len(results) == 2
    assert all(isinstance(result, LLMLikelihood) for result in results)
    assert sorted(result.token_logprobs for result in results) == [[-0.2], [-0.1]]

    output_data = fake_client.batch_calls
    assert len(output_data) == 2
    prompts_by_continuation = {
        continuation: prefix for prefix, continuation in output_data
    }
    assert set(prompts_by_continuation) == {
        "Use a base case and recurse.</s>",
        "It stays true each iteration.</s>",
    }

    first_prefix = prompts_by_continuation["Use a base case and recurse.</s>"]
    assert 'Skill "function": MASTERED' in first_prefix
    assert 'Skill "if_statement": NOT MASTERED' in first_prefix

    second_prefix = prompts_by_continuation["It stays true each iteration.</s>"]
    assert r'Skill "loop": 75% chance of mastery' in second_prefix


def test_answer_likelihood_cache_deduplicates_repeated_contexts():
    fake_client = FakeLikelihoodClient()
    scorer = AnswerLikelihoodScorer(LLMConfig(mode="genprob"), client=fake_client)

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

    assert [result.log_likelihood for result in first] == [-0.1, -0.1]
    assert [result.log_likelihood for result in second] == [-0.1, -0.1]
    assert len(fake_client.batch_calls) == 1


def test_answer_likelihood_sqlite_cache_persists_between_scorers(tmp_path):
    try:
        import sqlite3  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"sqlite3 unavailable: {exc}")

    config = LLMConfig(mode="genprob", model_name="org/model")
    kwargs = {
        "questions": [_question()],
        "skills": _skills(),
        "answer_texts": ["Use a base case."],
        "skill_states": [{0: True, 1: False}],
        "observed_rubric_scores": [[1, 0]],
    }

    fake_client = FakeLikelihoodClient()
    scorer = AnswerLikelihoodScorer(
        config,
        client=fake_client,
        dataset_name="Dataset One",
        cache_dir=tmp_path,
    )

    first = scorer.likelihood(**kwargs)[0]

    assert len(fake_client.batch_calls) == 1
    assert scorer.continuation_cache_path == (
        tmp_path
        / "Dataset_One"
        / "org_model"
        / "genprob"
        / "score_continuations.sqlite"
    )
    assert scorer.continuation_cache_path.exists()

    scorer.close_cache()
    second_client = FakeLikelihoodClient()
    second_scorer = AnswerLikelihoodScorer(
        config,
        client=second_client,
        dataset_name="Dataset One",
        cache_dir=tmp_path,
    )

    second = second_scorer.likelihood(**kwargs)[0]

    assert len(second_client.batch_calls) == 0
    assert second.log_likelihood == first.log_likelihood
    assert second.token_logprobs == first.token_logprobs

    second_scorer.clear_cache()
    second_scorer.close_cache()
    third_client = FakeLikelihoodClient()
    third_scorer = AnswerLikelihoodScorer(
        config,
        client=third_client,
        dataset_name="Dataset One",
        cache_dir=tmp_path,
    )

    third = third_scorer.likelihood(**kwargs)[0]

    assert len(third_client.batch_calls) == 1
    assert third.log_likelihood == first.log_likelihood
    third_scorer.close_cache()


def test_answer_likelihood_cache_only_reuses_cache_and_rejects_misses(tmp_path):
    try:
        import sqlite3  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"sqlite3 unavailable: {exc}")

    config = LLMConfig(mode="genprob", model_name="org/model")
    kwargs = {
        "questions": [_question()],
        "skills": _skills(),
        "answer_texts": ["Use a base case."],
        "skill_states": [{0: True, 1: False}],
        "observed_rubric_scores": [[1, 0]],
    }

    warm_client = FakeLikelihoodClient()
    warm_scorer = AnswerLikelihoodScorer(
        config,
        client=warm_client,
        dataset_name="Dataset One",
        cache_dir=tmp_path,
    )
    expected = warm_scorer.likelihood(**kwargs)[0]
    warm_scorer.close_cache()

    cache_only_config = LLMConfig(
        mode="genprob",
        model_name="org/model",
        cache_only=True,
    )
    cache_only_client = FakeLikelihoodClient()
    cache_only_scorer = AnswerLikelihoodScorer(
        cache_only_config,
        client=cache_only_client,
        dataset_name="Dataset One",
        cache_dir=tmp_path,
    )

    cached = cache_only_scorer.likelihood(**kwargs)[0]

    assert len(cache_only_client.batch_calls) == 0
    assert cached.log_likelihood == expected.log_likelihood

    with pytest.raises(RuntimeError, match="Cache-only answer likelihood mode"):
        cache_only_scorer.likelihood(
            **{
                **kwargs,
                "answer_texts": ["A different uncached answer."],
            }
        )
    assert len(cache_only_client.batch_calls) == 0
    cache_only_scorer.close_cache()


def test_answer_likelihood_derives_dataset_cache_name_from_path():
    assert (
        AnswerLikelihoodScorer.dataset_name_from_path("data/CSEDM/dataset.json")
        == "CSEDM"
    )
    assert AnswerLikelihoodScorer.dataset_name_from_path("data/custom.json") == "custom"


def test_answer_likelihood_close_respects_client_ownership():
    fake_client = FakeLikelihoodClient()
    scorer = AnswerLikelihoodScorer(LLMConfig(mode="genprob"), client=fake_client)

    scorer.close()

    assert fake_client.close_calls == 0
    assert scorer.client is fake_client

    scorer.close(close_client=True)

    assert fake_client.close_calls == 1
    assert scorer.client is None


def test_answer_likelihood_batch_validates_batch_lengths():
    fake_client = FakeLikelihoodClient()
    scorer = AnswerLikelihoodScorer(LLMConfig(mode="genprob"), client=fake_client)

    with pytest.raises(ValueError, match="answer_texts"):
        scorer.likelihood(
            questions=[_question()],
            skills=_skills(),
            answer_texts=[],
            skill_states=[{"recursion": 1}],
            observed_rubric_scores=[[1, 0]],
        )


def test_vllm_prompt_logprob_parser_accepts_prompt_logprobs_zero_shape():
    response = {
        "choices": [
            {
                "prompt_logprobs": [
                    None,
                    {"123": {"logprob": -1.25, "rank": 4, "decoded_token": "Hi"}},
                    {"logprob": -0.5},
                ]
            }
        ]
    }

    assert VLLMClient._extract_prompt_token_logprobs_from_choice(
        response["choices"][0]
    ) == [
        -1.25,
        -0.5,
    ]


def test_llm_likelihood_preserves_legacy_single_value_constructor():
    result = LLMLikelihood(0.5)

    assert result.likelihood == 0.5
    assert math.isclose(result.log_likelihood, math.log(0.5))
    assert result.num_tokens == 0
    assert result.token_logprobs == []
