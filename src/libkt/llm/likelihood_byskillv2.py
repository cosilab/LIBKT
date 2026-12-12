"""Independent per-skill yes/no likelihood utilities.

This scorer estimates the likelihood of a requested binary skill-state
combination by asking the LLM about each relevant skill separately.  For each
skill it scores the continuations ``Yes`` and ``No``, normalizes those two
generation probabilities, and then multiplies the requested per-skill
probabilities.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, List, Tuple

from ..data.schema import Question, Skill
from .likelihood import (
    EPS,
    BatchedRubricScores,
    BatchedSkillStates,
    LLMLikelihood,
    RubricScores,
    SkillStates,
)
from .likelihood_byskill import BySkillAnswerLikelihoodScorer


@dataclass(frozen=True)
class _SkillDecisionSpec:
    prompt_prefix: str
    skill_label: str
    requested_state: int


@dataclass(frozen=True)
class _ExampleSpec:
    skill_decisions: tuple[_SkillDecisionSpec, ...]


class BySkillAnswerLikelihoodScorerV2(BySkillAnswerLikelihoodScorer):
    """Score answer likelihood from independent per-skill yes/no decisions."""

    _YES_STATE = 1
    _NO_STATE = 0
    _CONTINUATIONS_BY_STATE = {
        _YES_STATE: "Yes",
        _NO_STATE: "No",
    }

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
        """Return products of normalized per-skill target probabilities."""
        questions_list = list(questions)
        answer_texts_list = list(answer_texts)
        batch_len = len(questions_list)

        self._validate_batch_length("answer_texts", answer_texts_list, batch_len)
        if batch_len == 0:
            return []
        if batch_size is not None and batch_size <= 0:
            raise ValueError(f"batch_size must be positive; got {batch_size}.")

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
        specs = [
            self._build_example_spec(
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

        prefixes: list[str] = []
        continuations: list[str] = []
        destinations: list[tuple[int, int, int]] = []
        for example_idx, spec in enumerate(specs):
            for skill_idx, skill_spec in enumerate(spec.skill_decisions):
                for state, continuation in self._CONTINUATIONS_BY_STATE.items():
                    prefixes.append(skill_spec.prompt_prefix)
                    continuations.append(continuation)
                    destinations.append((example_idx, skill_idx, state))

        skill_logprobs: list[list[dict[int, float]]] = [
            [{} for _skill_spec in spec.skill_decisions] for spec in specs
        ]

        if prefixes:
            stats_batch = self._score_continuations_cached(
                prefixes,
                continuations,
                batch_size=batch_size,
            )
            self._validate_batch_length(
                "skill yes/no likelihood stats",
                stats_batch,
                len(prefixes),
            )
            for (example_idx, skill_idx, state), stats in zip(
                destinations,
                stats_batch,
            ):
                skill_logprobs[example_idx][skill_idx][state] = (
                    self._continuation_logprob(stats)
                )

        return [
            self._likelihood_from_skill_scores(
                spec=spec,
                per_skill_logprobs=skill_logprobs[idx],
            )
            for idx, spec in enumerate(specs)
        ]

    def _build_example_spec(
        self,
        *,
        question: Question,
        answer_text: str,
        skills_by_id: Mapping[Any, Skill],
        skill_states: SkillStates,
        observed_rubric_scores: RubricScores,
    ) -> _ExampleSpec:
        skill_ids = tuple(self._question_skill_ids(question))
        requested_state = self._requested_state_pattern(
            skill_states,
            skill_ids=skill_ids,
            skills_by_id=skills_by_id,
        )
        skill_decisions = tuple(
            _SkillDecisionSpec(
                prompt_prefix=self.build_prompt_prefix(
                    question=question,
                    answer_text=answer_text,
                    target_skill_id=skill_id,
                    skills_by_id=skills_by_id,
                    skill_states=skill_states,
                    observed_rubric_scores=observed_rubric_scores,
                ),
                skill_label=self._skill_label(skill_id, skills_by_id.get(skill_id)),
                requested_state=state,
            )
            for skill_id, state in zip(skill_ids, requested_state, strict=True)
        )
        return _ExampleSpec(skill_decisions=skill_decisions)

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
        target_skill_id = kwargs.get("target_skill_id")
        if target_skill_id is None:
            raise ValueError("Missing required argument: target_skill_id")
        skill_block = self._format_output_skill_list(question, skills_by_id)
        # rubric_block = self._format_rubric_scores(
        #     question,
        #     observed_rubric_scores,
        #     skills_by_id=skills_by_id,
        #     skill_states=skill_states,
        # )
        target_skill = skills_by_id.get(target_skill_id)
        target_label = self._skill_label(target_skill_id, target_skill)

        return (
            "You are analyzing a student's answer for an assessment question.\n"
            "Analyze the question and the student's answer carefully, and decide "
            "whether the answer demonstrates mastery of the target skill.\n"
            "Respond with exactly Yes or No.\n\n"
            f"Question:\n{question.content}\n\n"
            f"Required skills for this question:\n{skill_block}\n\n"
            # f"Rubrics and observed scores:\n{rubric_block}\n\n"
            f"Student answer:\n{answer_text}\n\n"
            f'Does the answer demonstrate mastery of skill "{target_label}"?\n'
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
        pairs = []
        skill_ids = self._question_skill_ids(question)
        requested_states = self._requested_state_pattern(
            skill_states,
            skill_ids=skill_ids,
            skills_by_id=skills_by_id,
        )

        for skill_id, requested_state in zip(skill_ids, requested_states):
            prompt = self.build_user_prompt_content(
                question=question,
                answer_text=answer_text,
                target_skill_id=skill_id,
                skills_by_id=skills_by_id,
                skill_states=skill_states,
                observed_rubric_scores=observed_rubric_scores,
                **kwargs,
            )
            continuation = self._CONTINUATIONS_BY_STATE[requested_state]
            pairs.append((prompt, continuation))
        return pairs

    @classmethod
    def _likelihood_from_skill_scores(
        cls,
        *,
        spec: _ExampleSpec,
        per_skill_logprobs: Sequence[Mapping[int, float]],
    ) -> LLMLikelihood:
        cls._validate_batch_length(
            "per_skill_logprobs",
            per_skill_logprobs,
            len(spec.skill_decisions),
        )

        token_logprobs: list[float] = []
        likelihood = 1.0
        for skill_spec, skill_scores in zip(
            spec.skill_decisions,
            per_skill_logprobs,
            strict=True,
        ):
            state_probabilities = cls._normalize_binary_state_probabilities(
                skill_scores,
                skill_label=skill_spec.skill_label,
            )
            state_probability = state_probabilities[skill_spec.requested_state]
            likelihood *= state_probability
            token_logprobs.append(math.log(max(state_probability, EPS)))

        log_likelihood = sum(token_logprobs) if token_logprobs else 0.0
        return LLMLikelihood(
            likelihood=likelihood,
            log_likelihood=log_likelihood,
            num_tokens=len(token_logprobs),
            token_logprobs=token_logprobs,
        )

    @classmethod
    def _normalize_binary_state_probabilities(
        cls,
        state_logprobs: Mapping[int, float],
        *,
        skill_label: str,
    ) -> dict[int, float]:
        missing_states = {
            state
            for state in (cls._NO_STATE, cls._YES_STATE)
            if state not in state_logprobs
        }
        if missing_states:
            raise ValueError(
                "Missing Yes/No continuation log-probabilities for "
                f"skill {skill_label!r}: {sorted(missing_states)}."
            )

        yes_logprob = state_logprobs[cls._YES_STATE]
        no_logprob = state_logprobs[cls._NO_STATE]
        max_logprob = max(yes_logprob, no_logprob)
        if not math.isfinite(max_logprob):
            raise ValueError(
                "Could not normalize Yes/No probabilities for "
                f"skill {skill_label!r}."
            )

        yes_weight = math.exp(yes_logprob - max_logprob)
        no_weight = math.exp(no_logprob - max_logprob)
        total = yes_weight + no_weight
        if total <= 0.0 or not math.isfinite(total):
            raise ValueError(
                "Could not normalize Yes/No probabilities for "
                f"skill {skill_label!r}."
            )

        return {
            cls._NO_STATE: no_weight / total,
            cls._YES_STATE: yes_weight / total,
        }

    @staticmethod
    def _continuation_logprob(stats: Mapping[str, Any]) -> float:
        log_likelihood = stats.get("log_likelihood")
        if isinstance(log_likelihood, (int, float)):
            return float(log_likelihood)

        token_logprobs = stats.get("token_logprobs")
        if not isinstance(token_logprobs, Sequence):
            raise ValueError("Continuation stats did not include log-probabilities.")

        numeric_logprobs: list[float] = []
        for value in token_logprobs:
            if isinstance(value, Mapping):
                raise ValueError(
                    "Continuation stats must include selected numeric "
                    "log-probabilities for Yes/No scoring."
                )
            numeric_logprobs.append(float(value))
        return sum(numeric_logprobs)


__all__ = [
    "BySkillAnswerLikelihoodScorerV2",
]
