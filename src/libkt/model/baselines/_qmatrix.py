"""Shared Q-matrix input handling for local baseline models."""

from __future__ import annotations

import torch


def resolve_qmatrix(
    qmatrix: list[list[float]] | torch.Tensor | None,
    num_rubrics: int,
    num_skills: int,
) -> torch.Tensor:
    """Return a validated Q-matrix, using uniform rows when it is unknown."""
    if num_rubrics <= 0:
        raise ValueError("num_rubrics must be positive.")
    if num_skills <= 0:
        raise ValueError("num_skills must be positive.")

    if qmatrix is None:
        return torch.full(
            (num_rubrics, num_skills),
            1.0 / float(num_skills),
            dtype=torch.float32,
        )

    matrix = torch.as_tensor(qmatrix, dtype=torch.float32).detach().clone()
    if matrix.shape != (num_rubrics, num_skills):
        raise ValueError(
            "qmatrix must have shape "
            f"({num_rubrics}, {num_skills}), got {tuple(matrix.shape)}."
        )
    return matrix


__all__ = ["resolve_qmatrix"]
