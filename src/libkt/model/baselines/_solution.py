"""Student-specific solution rationality for the optional ``_tau`` baselines."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def softplus_inverse(value: torch.Tensor) -> torch.Tensor:
    """Invert softplus without overflowing for large positive values."""
    return value + torch.log(-torch.expm1(-value))


class StudentSolutionRationalityMixin:
    """Manage one positive rationality per student when explicitly enabled."""

    num_students: int
    solution_rationality: nn.Parameter

    def _initialize_solution_rationality(
        self,
        enabled: bool,
        initial_value: float,
    ) -> None:
        self.train_solution_rationality = bool(enabled)
        if not enabled:
            return
        initial_value = float(initial_value)
        if not math.isfinite(initial_value) or initial_value <= 0:
            raise ValueError("solution_rationality_init must be finite and > 0.")
        value = torch.tensor(initial_value).clamp_min(torch.finfo(torch.float32).tiny)
        raw = softplus_inverse(value)
        self.solution_rationality = nn.Parameter(raw.expand(self.num_students).clone())

    def get_solution_rationality(
        self,
        index: torch.Tensor | Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Return positive rationalities, indexed by global student ID."""
        raw = self.solution_rationality
        if index is not None:
            indices = torch.as_tensor(index, device=raw.device, dtype=torch.long)
            raw = raw.index_select(0, indices.flatten())
        return F.softplus(raw).clamp_min(torch.finfo(raw.dtype).tiny)

    def initialize_solution_rationality_from_mean(
        self,
        train_indices: Sequence[int],
        target_indices: Sequence[int],
    ) -> None:
        """Start held-out students at the trained students' mean rationality."""
        if (
            not self.train_solution_rationality
            or not train_indices
            or not target_indices
        ):
            return
        with torch.no_grad():
            mean = self.get_solution_rationality(train_indices).mean()
            raw_mean = softplus_inverse(mean)
            self.solution_rationality[list(target_indices)] = raw_mean

    def _solution_choice_log_likelihood(
        self,
        predicted_rubric_scores: torch.Tensor,
        observed: torch.Tensor,
        student_indices: torch.Tensor,
        solution_indices: torch.Tensor | None,
        question_indices: torch.Tensor | None,
        rubric_solution_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.train_solution_rationality or any(
            value is None
            for value in (solution_indices, question_indices, rubric_solution_indices)
        ):
            return predicted_rubric_scores.new_zeros(())
        return solution_choice_log_likelihood(
            predicted_rubric_scores,
            observed,
            solution_indices,
            question_indices,
            rubric_solution_indices,
            self.get_solution_rationality(student_indices),
        )


def solution_choice_log_likelihood(
    predicted_rubric_scores: torch.Tensor,
    observed: torch.Tensor,
    solution_indices: torch.Tensor,
    question_indices: torch.Tensor,
    rubric_solution_indices: torch.Tensor,
    rationality: torch.Tensor,
) -> torch.Tensor:
    """Sum log softmax(τ × mean rubric probability) for observed solutions.

    Each question contributes once, regardless of its rubric count. Utilities
    include every candidate's rubrics, even when only the chosen solution is
    scored. Nonpositive solution IDs and question IDs below zero are ignored.
    """
    if predicted_rubric_scores.ndim != 2:
        raise ValueError("predicted_rubric_scores must have shape (batch, rubrics).")
    if observed.shape != predicted_rubric_scores.shape or (
        solution_indices.shape != predicted_rubric_scores.shape
    ):
        raise ValueError("Observed scores and solution indices must match predictions.")

    device = predicted_rubric_scores.device
    observed = observed.to(device=device, dtype=torch.bool)
    solution_indices = solution_indices.to(device=device, dtype=torch.long)
    question_indices = question_indices.to(device=device, dtype=torch.long)
    rubric_solution_indices = rubric_solution_indices.to(
        device=device, dtype=torch.long
    )
    if question_indices.ndim == 1:
        question_indices = question_indices.unsqueeze(0)
    if rubric_solution_indices.ndim == 1:
        rubric_solution_indices = rubric_solution_indices.unsqueeze(0)
    batch_size, rubric_count = predicted_rubric_scores.shape
    for metadata in (question_indices, rubric_solution_indices):
        if (
            metadata.ndim != 2
            or metadata.shape[1] != rubric_count
            or (metadata.shape[0] not in {1, batch_size})
        ):
            raise ValueError(
                "Rubric metadata must have shape (rubrics,) or (batch, rubrics)."
            )
    rationality = rationality.to(predicted_rubric_scores).flatten()
    if rationality.numel() != batch_size:
        raise ValueError("rationality must contain one value per batch row.")

    total = predicted_rubric_scores.new_zeros(())
    for batch_index in range(batch_size):
        questions = question_indices[min(batch_index, question_indices.shape[0] - 1)]
        solutions = rubric_solution_indices[
            min(batch_index, rubric_solution_indices.shape[0] - 1)
        ]
        active = observed[batch_index] & solution_indices[batch_index].gt(0)
        for question_index in torch.unique(questions[active]).tolist():
            if int(question_index) < 0:
                continue
            question_rows = questions.eq(int(question_index))
            chosen = torch.unique(solution_indices[batch_index, question_rows & active])
            if chosen.numel() != 1:
                raise ValueError(
                    "A question/time step must have exactly one observed solution."
                )
            candidates = torch.unique(solutions[question_rows & solutions.gt(0)])
            if candidates.numel() == 0:
                continue
            target = torch.nonzero(
                candidates.eq(chosen.item()), as_tuple=False
            ).flatten()
            if target.numel() != 1:
                raise ValueError(
                    f"Observed solution {chosen.item()} is not defined for question "
                    f"index {question_index}."
                )
            utilities = torch.stack(
                [
                    predicted_rubric_scores[
                        batch_index, question_rows & solutions.eq(candidate)
                    ].mean()
                    for candidate in candidates
                ]
            )
            logits = rationality[batch_index] * utilities
            total = total + F.log_softmax(logits, dim=0)[target.item()]
    return total
