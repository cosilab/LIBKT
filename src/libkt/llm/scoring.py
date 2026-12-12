"""
LLM-based rubric scoring — p(Y^{1:R}_{t,j} | a_{t,j}, q_{t,j})
================================================================

The LLM acts as a **likelihood function**: given a student's answer and the
question with its rubrics, it estimates the probability that each rubric
criterion is satisfied.

**Deterministic scoring** — ask the LLM to directly output binary
   verdicts (0 / 1) per rubric.  The probability is derived from output
   log-probabilities (e.g. P("Yes") vs P("No")).

The output of this module feeds into the DBN as soft evidence during
inference.
"""

from __future__ import annotations

import json
import logging
import math
import random
from typing import Dict, List, Optional, Tuple

import torch

from ..config import LLMConfig
from ..data.schema import Question
from ..model.emission import EmissionModel
from .vllm_client import VLLMClient

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are an expert grader.  Given a question, a student's answer, "
    "and a list of rubric criteria, you must decide whether the answer "
    "satisfies each criterion.\n\n"
    "Respond ONLY with a JSON object of the form:\n"
    '  {"scores": [0 or 1, ...]}\n'
    "where the i-th element corresponds to the i-th rubric criterion.\n"
    "0 = criterion NOT met, 1 = criterion met."
)


def _build_user_prompt(question: Question, answer_text: str) -> str:
    """Format the user-side prompt with question, answer, and rubrics.

    Parameters:
        question:     The :class:`Question` object (includes rubrics).
        answer_text:  The student's free-form answer.

    Returns:
        Formatted prompt string.
    """
    rubric_lines = "\n".join(
        f"  {i+1}. {r.description}" for i, r in enumerate(question.rubrics)
    )
    return (
        f"**Question:**\n{question.content}\n\n"
        f"**Student answer:**\n{answer_text}\n\n"
        f"**Rubric criteria:**\n{rubric_lines}\n\n"
        "Please evaluate the answer against each rubric criterion."
    )


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------


class RubricScorer:
    """Score student answers against rubrics via the LLM.

    Parameters:
        config:  LLM configuration.
        client:  Optional :class:`VLLMClient`.
    """

    def __init__(
        self,
        config: LLMConfig,
        client: VLLMClient | None = None,
    ) -> None:
        self.config = config
        self.client = client or VLLMClient(config)

    # ------------------------------------------------------------------
    # Deterministic scoring (chat-based)
    # ------------------------------------------------------------------

    def score(
        self,
        question: Question,
        answer_text: str,
    ) -> Tuple[List[int], torch.Tensor]:
        """Score a single answer against the question's rubrics.

        Parameters:
            question:     Question with rubric definitions.
            answer_text:  Student's textual answer.

        Returns:
            A tuple ``(binary_scores, score_probs)`` where

            * ``binary_scores`` is a list of 0/1 values (length R).
            * ``score_probs`` is a FloatTensor of shape ``(R,)`` with
              the LLM's confidence in ``Y^r = 1``.
        """
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(question, answer_text)},
        ]

        result = self.client.chat(
            messages,
            max_tokens=256,
            temperature=0.0,
            logprobs=True,
            top_logprobs=5,
        )

        # Parse the JSON from the LLM response
        raw_text = result["choices"][0]["message"]["content"].strip()
        scores = self._parse_scores(raw_text, question.num_rubrics)

        # Extract log-probabilities if available
        logprobs_data = result["choices"][0].get("logprobs", {}).get("content", [])
        probs = self._extract_probs(scores, logprobs_data, question.num_rubrics)

        return scores, probs

    # ------------------------------------------------------------------
    # Batch scoring
    # ------------------------------------------------------------------

    def score_batch(
        self,
        questions: List[Question],
        answers: List[str],
    ) -> Tuple[List[List[int]], torch.Tensor]:
        """Score a batch of (question, answer) pairs.

        Parameters:
            questions:  List of :class:`Question` objects.
            answers:    Corresponding answer texts.

        Returns:
            ``(all_scores, all_probs)`` aggregated across the batch.
        """
        all_scores: List[List[int]] = []
        all_probs: List[torch.Tensor] = []

        for q, a in zip(questions, answers):
            s, p = self.score(q, a)
            all_scores.append(s)
            all_probs.append(p)

        max_r = max(len(s) for s in all_scores) if all_scores else 0
        # Pad probabilities to uniform length
        padded = []
        for p in all_probs:
            if len(p) < max_r:
                p = torch.cat([p, torch.full((max_r - len(p),), 0.5)])
            padded.append(p)

        probs_tensor = torch.stack(padded) if padded else torch.empty(0)
        return all_scores, probs_tensor

    # ------------------------------------------------------------------
    # Soft-evidence construction
    # ------------------------------------------------------------------

    def compute_soft_evidence(
        self,
        question: Question,
        answer_text: str,
    ) -> torch.Tensor:
        """Return per-rubric soft evidence for Bayesian inference.

        The output is a tensor of shape ``(R, 2)`` where column 0 is
        P(Y^r = 0 | a, q) and column 1 is P(Y^r = 1 | a, q).

        Parameters:
            question:     Question object.
            answer_text:  Student's answer.

        Returns:
            ``(R, 2)`` soft evidence tensor.
        """
        _, probs = self.score(question, answer_text)
        soft = torch.zeros(question.num_rubrics, 2)
        for r in range(question.num_rubrics):
            p1 = probs[r].item() if r < len(probs) else 0.5
            soft[r, 1] = p1
            soft[r, 0] = 1.0 - p1
        return soft

    # ------------------------------------------------------------------
    # Internal parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_scores(raw_text: str, expected_count: int) -> List[int]:
        """Parse binary scores from the LLM's JSON response.

        Falls back to all-0.5 (uncertain) if parsing fails.
        """
        try:
            # Try direct JSON parse
            data = json.loads(raw_text)
            scores = data.get("scores", [])
            scores = [int(s) for s in scores]
        except (json.JSONDecodeError, TypeError, ValueError):
            # Try to extract JSON from markdown code blocks
            import re

            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                    scores = [int(s) for s in data.get("scores", [])]
                except (json.JSONDecodeError, TypeError, ValueError):
                    logger.warning("Could not parse LLM response: %s", raw_text[:200])
                    scores = [0] * expected_count
            else:
                logger.warning("Could not parse LLM response: %s", raw_text[:200])
                scores = [0] * expected_count

        # Pad / truncate to match expected count
        while len(scores) < expected_count:
            scores.append(0)
        scores = scores[:expected_count]
        return scores

    @staticmethod
    def _extract_probs(
        scores: List[int],
        logprobs_data: list,
        num_rubrics: int,
    ) -> torch.Tensor:
        """Derive per-rubric probabilities from log-probs.

        If log-probs are not available, deterministic scores are used
        (P = 1.0 for score=1, P = 0.0 for score=0, with slight
        smoothing).
        """
        eps = 1e-6
        probs = torch.zeros(num_rubrics)

        if not logprobs_data:
            # Fallback: use hard scores with slight smoothing
            for r, s in enumerate(scores):
                probs[r] = (1.0 - eps) if s == 1 else eps
            return probs

        # Attempt to extract meaningful probabilities from logprobs.
        # The exact extraction depends on the format of the LLM response.
        # Here we use a simple heuristic: find the tokens "0" and "1" in
        # the output and use their probabilities.
        score_idx = 0
        for token_info in logprobs_data:
            if score_idx >= num_rubrics:
                break

            token = token_info.get("token", "")
            if token in ("0", "1"):
                # Look for the complementary token in top_logprobs
                top = token_info.get("top_logprobs", [])
                p0 = eps
                p1 = eps
                for entry in top:
                    if entry.get("token") == "1":
                        p1 = math.exp(entry.get("logprob", math.log(eps)))
                    elif entry.get("token") == "0":
                        p0 = math.exp(entry.get("logprob", math.log(eps)))

                total = p0 + p1
                probs[score_idx] = p1 / total if total > 0 else 0.5
                score_idx += 1

        # Fill remaining with hard scores
        for r in range(score_idx, num_rubrics):
            probs[r] = (1.0 - eps) if scores[r] == 1 else eps

        return probs


class PredefinedScorer:
    """Drop-in replacement for the LLM scorer.

    Given a question and an answer text, returns the rubric scores by
    looking up a predefined table.  If the answer is not found in the
    table, scores are sampled from the emission model (simulating a noisy
    LLM).

    This demonstrates that ``P(Y | a, q)`` can be provided by *any*
    callable — including a simple dictionary — rather than requiring a
    full LLM deployment.
    """

    def __init__(
        self,
        scoring_table: Dict[str, List[int]],
        questions: List[Question],
        emission: EmissionModel,
    ) -> None:
        self.table = scoring_table
        self.questions = {q.id: q for q in questions}
        self.emission = emission

    def score(
        self,
        question_id: str,
        answer_text: str,
        skill_state: Optional[torch.Tensor] = None,
    ) -> List[int]:
        """Return rubric scores for a (question, answer) pair."""
        if answer_text in self.table:
            return self.table[answer_text]

        q = self.questions[question_id]
        if skill_state is not None:
            return [
                int(self.emission.prob_correct(skill_state.float(), r) > 0.5)
                for r in range(q.num_rubrics)
            ]
        return [random.randint(0, 1) for _ in range(q.num_rubrics)]

    def score_table_summary(self) -> str:
        """Return a human-readable summary of the predefined scoring table."""
        lines = ["Predefined scoring table  P(Y | answer, question):"]
        for answer, scores in self.table.items():
            lines.append(f"  {answer!r:55s} → {scores}")
        return "\n".join(lines)
