"""Skill-state likelihood utilities.

This module estimates a normalized probability for a requested skill-state
combination by asking the LLM to infer the student's mastery bits from a
question, answer, and observed rubric scores.

For each question/answer context, every binary state over the relevant skills
is scored by multiplying the conditional probabilities of the generated skill
state bit tokens.  The state scores are normalized over all combinations, and
the requested state's normalized probability is returned as the likelihood.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any, List, Tuple

from ..data.schema import Question, Skill
from .likelihood import (
    EPS,
    AnswerLikelihoodScorer,
    BatchedRubricScores,
    BatchedSkillStates,
    LLMLikelihood,
    RubricScores,
    SkillStates,
)

State = tuple[int, ...]


@dataclass(frozen=True)
class _ExampleSpec:
    prompt_prefix: str
    skill_ids: tuple[Any, ...]
    skill_labels: tuple[str, ...]
    requested_state: State
    all_states: tuple[State, ...]


class BySkillAnswerLikelihoodScorer(AnswerLikelihoodScorer):
    """Score answer likelihood from an inferred skill-state distribution."""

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
        """Return normalized probabilities for requested skill states.

        For every example, the scorer builds one prompt that asks the LLM to
        output each relevant skill and its inferred mastery bit on its own line.
        It then scores all possible line-formatted states and normalizes their
        joint bit-token probabilities.  Binary requested states return one
        normalized state probability.
        """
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
        destinations: list[tuple[int, State]] = []
        for example_idx, spec in enumerate(specs):
            for state in spec.all_states:
                prefixes.append(spec.prompt_prefix)
                continuations.append(
                    self._state_continuation(state, skill_labels=spec.skill_labels)
                )
                destinations.append((example_idx, state))

        state_log_likelihoods: list[dict[State, float]] = [
            {state: 0.0 for state in spec.all_states} for spec in specs
        ]
        state_bit_logprobs: list[dict[State, list[float]]] = [
            {state: [] for state in spec.all_states} for spec in specs
        ]

        if prefixes:
            stats_batch = self._score_continuations_cached(
                prefixes,
                continuations,
                batch_size=batch_size,
            )
            self._validate_batch_length(
                "skill-bit likelihood stats",
                stats_batch,
                len(prefixes),
            )
            for (example_idx, state), stats in zip(destinations, stats_batch):
                bit_logprobs = self._state_bit_logprobs_from_stats(
                    stats,
                    state,
                )
                state_bit_logprobs[example_idx][state].extend(bit_logprobs)
                state_log_likelihoods[example_idx][state] += sum(bit_logprobs)

        return [
            self._likelihood_from_state_scores(
                spec=spec,
                state_log_likelihoods=state_log_likelihoods[idx],
                state_bit_logprobs=state_bit_logprobs[idx],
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
        skill_labels = tuple(
            self._skill_label(skill_id, skills_by_id.get(skill_id))
            for skill_id in skill_ids
        )
        requested_state = self._requested_state_pattern(
            skill_states,
            skill_ids=skill_ids,
            skills_by_id=skills_by_id,
        )
        all_states = tuple(product((0, 1), repeat=len(skill_ids)))
        prompt_prefix = self.build_prompt_prefix(
            question=question,
            answer_text=answer_text,
            skills_by_id=skills_by_id,
            skill_states=skill_states,
            observed_rubric_scores=observed_rubric_scores,
        )
        return _ExampleSpec(
            prompt_prefix=prompt_prefix,
            skill_ids=skill_ids,
            skill_labels=skill_labels,
            requested_state=requested_state,
            all_states=all_states,
        )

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
        skill_block = self._format_output_skill_list(question, skills_by_id)
        # rubric_block = self._format_rubric_scores(
        #     question,
        #     observed_rubric_scores,
        #     skills_by_id=skills_by_id,
        #     skill_states=None,
        # )
        return (
            "You are analyzing a student's answer for an assessment question.\n"
            "Analyze the question and the student's answer carefully, and use "
            "the information to infer which skills the student has mastered.\n"
            "Respond with every required skill and its state, one skill per line, "
            "using the exact format SkillName: 0 or SkillName: 1. Use 1 when "
            "the student has mastered the skill and 0 when they have not. Use "
            "the skill names shown in quotes as SkillName.\n\n"
            f"Question:\n{question.content}\n\n"
            f"Required skills for this question:\n{skill_block}\n\n"
            # f"Rubrics and observed scores:\n{rubric_block}\n\n"
            f"Student answer:\n{answer_text}\n\n"
            "Student mastery states:\n"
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
        prompt = self.build_user_prompt_content(
            question=question,
            answer_text=answer_text,
            skills_by_id=skills_by_id,
            skill_states=skill_states,
            observed_rubric_scores=observed_rubric_scores,
            **kwargs,
        )
        skill_ids = tuple(self._question_skill_ids(question))
        skill_labels = tuple(
            self._skill_label(skill_id, skills_by_id.get(skill_id))
            for skill_id in skill_ids
        )
        continuation = self._state_continuation(
            self._requested_state_pattern(
                skill_states, skill_ids=skill_ids, skills_by_id=skills_by_id
            ),
            skill_labels=skill_labels,
        )
        return [(prompt, continuation)]

    @classmethod
    def _format_output_skill_list(
        cls,
        question: Question,
        skills_by_id: Mapping[Any, Skill],
    ) -> str:
        relevant_ids = cls._question_skill_ids(question)

        if not relevant_ids:
            return "- No explicit skills are listed. Return no skill-state lines."

        lines: list[str] = []
        for index, skill_id in enumerate(relevant_ids, start=1):
            skill = skills_by_id.get(skill_id)
            label = cls._skill_label(skill_id, skill)
            lines.append(f'{index}. Skill "{label}"')
            details = cls._skill_details(skill)
            if details:
                lines.append(f"   {details}")
        return "\n".join(lines)

    def _state_continuation(
        self,
        state: State,
        *,
        skill_labels: Sequence[str] | None = None,
    ) -> str:
        if skill_labels is None:
            skill_labels = tuple(f"Skill{index}" for index in range(1, len(state) + 1))
        self._validate_batch_length("skill_labels", skill_labels, len(state))
        if not state:
            return ""

        lines = [
            f"{label}: {bit}" for label, bit in zip(skill_labels, state, strict=True)
        ]
        return "\n".join(lines)

    @classmethod
    def _state_bit_logprobs_from_stats(
        cls,
        stats: Mapping[str, Any],
        state: State,
    ) -> list[float]:
        token_logprobs = list(stats.get("token_logprobs", []))
        tokens = list(stats.get("tokens", []))
        bit_logprobs: list[float] = []
        bit_idx = 0
        line_format = any(cls._token_text_contains_colon(token) for token in tokens)
        awaiting_line_value = False

        for token_idx, token_logprob in enumerate(token_logprobs):
            if bit_idx >= len(state):
                break

            token = tokens[token_idx] if token_idx < len(tokens) else None
            bit = str(state[bit_idx])
            selected_bit, awaiting_line_value = cls._selected_state_bit_from_token(
                token,
                line_format=line_format,
                awaiting_line_value=awaiting_line_value,
            )
            if selected_bit is not None:
                if selected_bit != bit:
                    raise ValueError(
                        "Continuation token alignment did not match requested state "
                        f"bit: token={token!r}, expected bit={bit!r}."
                    )

                numeric_logprob = cls._numeric_logprob(token_logprob)
                if numeric_logprob is not None:
                    bit_logprobs.append(numeric_logprob)
                    bit_idx += 1
                    if line_format:
                        awaiting_line_value = False
                    continue

            prob = cls._probability_for_bit_token(
                token_logprob,
                bit,
                selected_token=token,
                selected_bit=selected_bit,
            )
            if prob is None:
                continue
            bit_logprobs.append(math.log(max(prob, EPS)))
            bit_idx += 1
            if line_format:
                awaiting_line_value = False

        if bit_idx != len(state):
            raise ValueError(
                "Could not find token probabilities for every requested skill bit "
                f"in continuation stats for state {state!r}."
            )
        return bit_logprobs

    @staticmethod
    def _numeric_logprob(value: Any) -> float | None:
        if isinstance(value, Mapping) or value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _probability_for_bit_token(
        cls,
        token_probs: Any,
        bit: str,
        *,
        selected_token: Any,
        selected_bit: str | None = None,
    ) -> float | None:
        if not isinstance(token_probs, Mapping):
            return None

        normalized_probs = {
            str(token): float(prob) for token, prob in token_probs.items()
        }
        if selected_token is not None:
            if selected_bit is None:
                selected_bit = cls._single_bit_carried_by_token(selected_token)
            if selected_bit is None:
                return None
            if selected_bit != bit:
                raise ValueError(
                    "Continuation token alignment did not match requested state bit: "
                    f"token={selected_token!r}, expected bit={bit!r}."
                )

        exact_prob = cls._exact_bit_probability(normalized_probs, bit)
        if exact_prob is not None:
            return exact_prob

        if selected_token is not None and str(selected_token) in normalized_probs:
            return normalized_probs[str(selected_token)]

        matching_probs = [
            prob
            for token, prob in normalized_probs.items()
            if cls._single_bit_carried_by_token(token) == bit
        ]
        if len(matching_probs) == 1:
            return matching_probs[0]
        if len(matching_probs) > 1:
            return max(matching_probs)
        return None

    @staticmethod
    def _exact_bit_probability(
        token_probs: Mapping[str, float], bit: str
    ) -> float | None:
        for token, prob in token_probs.items():
            if token.strip() == bit:
                return float(prob)
        return None

    @classmethod
    def _selected_state_bit_from_token(
        cls,
        token: Any,
        *,
        line_format: bool,
        awaiting_line_value: bool,
    ) -> tuple[str | None, bool]:
        if token is None:
            return None, awaiting_line_value

        if not line_format:
            return cls._single_bit_carried_by_token(token), awaiting_line_value

        text = cls._normalized_token_text(token)
        if ":" in text:
            awaiting_line_value = True
            bit = cls._line_value_bit_carried_by_token(token)
            return bit, awaiting_line_value

        if awaiting_line_value:
            bit = cls._single_bit_carried_by_token(token)
            return bit, awaiting_line_value

        return None, awaiting_line_value

    @classmethod
    def _line_value_bit_carried_by_token(cls, token: Any) -> str | None:
        text = cls._normalized_token_text(token)
        if ":" not in text:
            return cls._single_bit_carried_by_token(token)

        value_text = text.rsplit(":", 1)[1]
        allowed = set("01 \t\n\r")
        if any(char not in allowed for char in value_text):
            return None

        bits = [char for char in value_text if char in {"0", "1"}]
        if len(bits) != 1:
            return None
        return bits[0]

    @classmethod
    def _token_text_contains_colon(cls, token: Any) -> bool:
        return ":" in cls._normalized_token_text(token)

    @staticmethod
    def _normalized_token_text(token: Any) -> str:
        return str(token).replace("▁", " ").replace("Ġ", " ")

    @staticmethod
    def _single_bit_carried_by_token(token: Any) -> str | None:
        text = BySkillAnswerLikelihoodScorer._normalized_token_text(token)
        allowed = set("01[](), \t\n\r")
        if any(char not in allowed for char in text):
            return None

        bits = [char for char in text if char in {"0", "1"}]
        if len(bits) != 1:
            return None
        return bits[0]

    @classmethod
    def _requested_state_pattern(
        cls,
        skill_states: SkillStates,
        *,
        skill_ids: Sequence[Any],
        skills_by_id: Mapping[Any, Skill],
    ) -> State:
        pattern: list[int] = []
        for skill_id in skill_ids:
            skill = skills_by_id.get(skill_id)
            raw_value = cls._skill_state_value(
                skill_states,
                skill_id,
                skill,
                skill_ids,
            )
            pattern.append(cls._coerce_state_pattern_value(raw_value, skill_id))
        return tuple(pattern)

    @staticmethod
    def _coerce_state_pattern_value(value: Any, skill_id: Any) -> int:
        if value is None:
            raise ValueError(f"Missing requested skill-state value for {skill_id!r}.")
        if hasattr(value, "detach"):
            value = value.detach().cpu().item()
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, (int, float)):
            value_f = float(value)
            if math.isclose(value_f, 0.0, abs_tol=1e-9):
                return 0
            if math.isclose(value_f, 1.0, abs_tol=1e-9):
                return 1
        raise ValueError(
            "By-skill likelihood expects requested skill states to be 0, 1; "
            f"got {value!r} for skill {skill_id!r}."
        )

    @classmethod
    def _likelihood_from_state_scores(
        cls,
        *,
        spec: _ExampleSpec,
        state_log_likelihoods: Mapping[State, float],
        state_bit_logprobs: Mapping[State, list[float]],
    ) -> LLMLikelihood:
        state_probabilities = cls._normalize_state_probabilities(state_log_likelihoods)
        likelihood = state_probabilities[spec.requested_state]
        token_logprobs = list(state_bit_logprobs[spec.requested_state])

        return LLMLikelihood(
            likelihood=likelihood,
            num_tokens=len(token_logprobs),
            token_logprobs=token_logprobs,
        )

    @staticmethod
    def _normalize_state_probabilities(
        state_log_likelihoods: Mapping[State, float],
    ) -> dict[State, float]:
        if not state_log_likelihoods:
            raise ValueError("state_log_likelihoods must not be empty.")

        max_log_likelihood = max(state_log_likelihoods.values())
        weights = {
            state: math.exp(float(log_likelihood) - max_log_likelihood)
            for state, log_likelihood in state_log_likelihoods.items()
        }
        total = sum(weights.values())
        if total <= 0.0 or not math.isfinite(total):
            raise ValueError("Could not normalize state probabilities.")

        return {state: weight / total for state, weight in weights.items()}


__all__ = ["BySkillAnswerLikelihoodScorer"]
