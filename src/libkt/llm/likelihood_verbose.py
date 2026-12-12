"""Verbose LLM answer likelihood utilities.

This module estimates

    p(answer | question, current skill states, observed rubric scores)

by asking the LLM to judge how likely the answer is on an integer scale from
0 to 10.  Instead of trusting only the generated integer, it scores every
possible score response, normalizes the probabilities over ``0..10``, and
uses the expected score divided by 10 as the final likelihood probability.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, List, Tuple

from ..data.schema import Question, Skill
from .likelihood import (
    AnswerLikelihoodScorer,
    BatchedRubricScores,
    BatchedSkillStates,
    LLMLikelihood,
    RubricScores,
    SkillStates,
)

SCORE_VALUES = tuple(range(11))
MAX_SCORE = 10


class VerboseAnswerLikelihoodScorer(AnswerLikelihoodScorer):
    """Score answer likelihood from a normalized 0..10 LLM score distribution."""

    score_values: tuple[int, ...] = SCORE_VALUES

    def likelihood(
        self,
        questions: Sequence[Question],
        answer_texts: Sequence[str],
        skills: Sequence[Skill],
        skill_states: BatchedSkillStates,
        observed_rubric_scores: BatchedRubricScores,
        *,
        batch_size: int | None = None,
        desc: str | None = None,
    ) -> list[LLMLikelihood]:
        """Return answer likelihoods using expected LLM scores.

        For each example, the scorer builds a prompt asking the LLM to return
        one integer likelihood score from 0 to 10.  It then computes the
        likelihood of each possible score output, normalizes those eleven
        probabilities, and returns ``sum(p_score * score) / 10``.
        """
        questions_list = list(questions)
        answer_texts_list = list(answer_texts)
        batch_len = len(questions_list)

        self._validate_batch_length("answer_texts", answer_texts_list, batch_len)
        if batch_len == 0:
            return []

        skill_states_list = self._normalize_skill_states_for_batch(
            "skill_states",
            skill_states,
            batch_len,
        )
        rubric_scores_list = self._normalize_rubric_scores_for_batch(
            "observed_rubric_scores",
            observed_rubric_scores,
            questions_list,
            batch_len,
        )
        skills_by_id = self._skills_by_id(skills)
        prefixes = [
            self.build_prompt_prefix(
                question=question,
                answer_text=answer_text,
                skills_by_id=skills_by_id,
                skill_states=per_question_skill_states,
                observed_rubric_scores=per_question_rubric_scores,
            )
            for (
                question,
                answer_text,
                per_question_skill_states,
                per_question_rubric_scores,
            ) in zip(
                questions_list,
                answer_texts_list,
                skill_states_list,
                rubric_scores_list,
            )
        ]

        if batch_size is None:
            batch_size = batch_len
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive; got {batch_size}.")

        likelihoods: list[LLMLikelihood] = []
        for idx in range(0, batch_len, batch_size):
            batch_prefixes = prefixes[idx : idx + batch_size]
            score_prefixes = [
                prefix for prefix in batch_prefixes for _ in self.score_values
            ]
            score_continuations = [
                self._score_continuation(score)
                for _ in batch_prefixes
                for score in self.score_values
            ]
            score_stats = self._score_continuations_cached(
                score_prefixes,
                score_continuations,
                batch_size=batch_size * len(self.score_values),
            )
            expected_stats_len = len(batch_prefixes) * len(self.score_values)
            self._validate_batch_length(
                "score likelihood stats",
                score_stats,
                expected_stats_len,
            )

            for batch_idx in range(len(batch_prefixes)):
                start = batch_idx * len(self.score_values)
                end = start + len(self.score_values)
                likelihoods.append(
                    self._likelihood_from_score_stats(score_stats[start:end])
                )

        self._validate_batch_length("verbose likelihoods", likelihoods, batch_len)
        return likelihoods

    def build_user_prompt_content(
        self,
        question: Question,
        skills_by_id: Mapping[Any, Skill],
        skill_states: SkillStates,
        observed_rubric_scores: RubricScores,
        **kwargs: Any,
    ) -> str:
        answer_text = kwargs.get("answer_text")
        if answer_text is None:
            raise ValueError("Missing required argument: answer_text")
        skill_block = self._format_skill_states(
            skill_states,
            question=question,
            skills_by_id=skills_by_id,
        )
        rubric_block = self._format_rubric_scores(
            question,
            observed_rubric_scores,
            skills_by_id=skills_by_id,
            skill_states=skill_states,
        )
        return (
            "Estimate how likely the given student answer is for the following "
            "question and skill levels. "
            "Use the student's skill levels as evidence about "
            "what answer the student would plausibly write.\n\n"
            "Score the likelihood as an integer from 0 to 10:\n"
            "  0 = the answer is extremely unlikely for this student/context\n"
            "  10 = the answer is extremely likely for this student/context\n\n"
            "Respond with exactly one JSON object in this format and nothing else:\n"
            '{"score": <integer from 0 to 10>}\n\n'
            f"Question:\n{question.content}\n\n"
            f"Student's skill levels:\n{skill_block}\n\n"
            f"Student's rubric scores:\n{rubric_block}\n\n"
            f"Student answer:\n{answer_text}\n"
        )

    def build_finetuning_pairs(
        self,
        question: Question,
        answer_text: str,
        skills_by_id: Mapping[Any, Skill],
        skill_states: SkillStates,
        observed_rubric_scores: RubricScores,
        **kwargs: Any,
    ) -> List[Tuple[str, str]]:
        raise NotImplementedError(
            "VerboseAnswerLikelihoodScorer does not support finetuning pairs."
        )

    @staticmethod
    def _score_continuation(score: int) -> str:
        return f'{{"score": {score}}}'

    def _likelihood_from_score_stats(
        self,
        score_stats: Sequence[Mapping[str, Any]],
    ) -> LLMLikelihood:
        self._validate_batch_length(
            "per-example score likelihood stats",
            score_stats,
            len(self.score_values),
        )

        score_log_likelihoods = {
            score: float(stats["log_likelihood"])
            for score, stats in zip(self.score_values, score_stats)
        }
        score_probabilities = self._normalize_score_probabilities(score_log_likelihoods)
        expected_score = sum(
            score_probabilities[score] * score for score in self.score_values
        )
        likelihood = expected_score / MAX_SCORE

        return LLMLikelihood(
            likelihood=likelihood,
            num_tokens=len(self.score_values),
            token_logprobs=[
                score_log_likelihoods[score] for score in self.score_values
            ],
        )

    @staticmethod
    def _normalize_score_probabilities(
        score_log_likelihoods: Mapping[int, float],
    ) -> dict[int, float]:
        """Normalize score likelihoods with a stable softmax."""
        if not score_log_likelihoods:
            raise ValueError("score_log_likelihoods must not be empty.")

        max_log_likelihood = max(score_log_likelihoods.values())
        weights = {
            score: math.exp(log_likelihood - max_log_likelihood)
            for score, log_likelihood in score_log_likelihoods.items()
        }
        total = sum(weights.values())
        if total <= 0.0 or not math.isfinite(total):
            raise ValueError("Could not normalize score probabilities.")

        return {score: weight / total for score, weight in weights.items()}


__all__ = ["VerboseAnswerLikelihoodScorer"]
