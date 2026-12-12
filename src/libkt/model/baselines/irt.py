"""Online Item Response Theory baseline with the LIBKT DBN API."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...data.dataset import scored_rubric_mask
from ._qmatrix import resolve_qmatrix
from ._solution import StudentSolutionRationalityMixin

EPS = 1e-6


def _safe_prob(value: torch.Tensor) -> torch.Tensor:
    return value.clamp(EPS, 1.0 - EPS)


def _logit(probability: float) -> float:
    probability = min(max(float(probability), EPS), 1.0 - EPS)
    return math.log(probability / (1.0 - probability))


def _softplus_inverse(value: float | torch.Tensor) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32).clamp_min(EPS)
    return torch.log(torch.expm1(tensor))


def _as_qmatrix(
    qmatrix: list[list[float]] | torch.Tensor | None,
    num_rubrics: int,
    num_skills: int,
) -> torch.Tensor:
    return resolve_qmatrix(qmatrix, num_rubrics, num_skills)


class ItemResponseTheory(StudentSolutionRationalityMixin, nn.Module):
    """A 1PL-4PL IRT model with differentiable online ability updates."""

    def __init__(
        self,
        num_students: int,
        num_rubrics: int,
        num_skills: int | None = None,
        qmatrix: list[list[float]] | torch.Tensor | None = None,
        priors: dict[str, torch.Tensor] | None = None,
        update_qmatrix: bool = False,
        device: torch.device | str = torch.device("cpu"),
        PL: int = 4,
        init_difficulty: float = 0.0,
        init_discrimination: float = 1.0,
        init_guess: float = 0.05,
        init_slip: float = 0.05,
        D: int | None = None,
        train_solution_rationality: bool = False,
        solution_rationality_init: float = 1.0,
        **_,
    ) -> None:
        super().__init__()
        if num_rubrics <= 0:
            raise ValueError("num_rubrics must be positive.")
        if num_students <= 0:
            raise ValueError("num_students must be positive.")
        if PL not in {1, 2, 3, 4}:
            raise ValueError("PL must be one of {1, 2, 3, 4}.")

        requested_skills = num_skills if num_skills is not None else D
        if requested_skills is not None and requested_skills <= 0:
            raise ValueError("num_skills must be positive.")

        qmatrix_skill_count: int | None = None
        if qmatrix is not None:
            raw_qmatrix = torch.as_tensor(qmatrix)
            if raw_qmatrix.ndim != 2:
                raise ValueError(
                    f"qmatrix must be 2-dimensional, got {raw_qmatrix.ndim}."
                )
            qmatrix_skill_count = int(raw_qmatrix.shape[1])

        if qmatrix_skill_count is not None:
            if requested_skills is not None and requested_skills != qmatrix_skill_count:
                raise ValueError(
                    "num_skills must match qmatrix columns; "
                    f"got num_skills={requested_skills} and qmatrix has "
                    f"{qmatrix_skill_count} columns."
                )
            resolved_skills = qmatrix_skill_count
        else:
            resolved_skills = requested_skills or 1

        self.num_students = num_students
        self.num_skills = resolved_skills
        self.num_items = num_rubrics
        self.D = self.num_skills
        self.PL = PL
        self.update_qmatrix = update_qmatrix
        self.device = torch.device(device)

        self.student_ability = nn.Parameter(
            self._ability_init(priors, self.num_students, self.num_skills)
        )
        self.difficulty = nn.Parameter(
            self._item_init(priors, "difficulty", init_difficulty)
        )

        discrimination = self._positive_item_init(
            priors,
            "discrimination",
            init_discrimination,
        )
        if self.PL >= 2:
            self.discrimination_raw = nn.Parameter(_softplus_inverse(discrimination))
        else:
            self.register_buffer("fixed_discrimination", torch.ones(self.num_items))

        if self.PL >= 3:
            self.guess_logits = nn.Parameter(
                self._probability_logit_init(priors, "guessing", init_guess)
            )
        else:
            self.register_buffer("fixed_guess", torch.zeros(self.num_items))

        if self.PL >= 4:
            self.slip_logits = nn.Parameter(
                self._probability_logit_init(priors, "slipping", init_slip)
            )
        else:
            self.register_buffer("fixed_slip", torch.zeros(self.num_items))

        loading = _as_qmatrix(qmatrix, self.num_items, self.num_skills)
        if self.update_qmatrix:
            self.loading_logits = nn.Parameter(loading)
        else:
            self.register_buffer("loading_logits", loading)

        self._initialize_solution_rationality(
            train_solution_rationality, solution_rationality_init
        )
        self.to(self.device)

    @staticmethod
    def _ability_init(
        priors: dict[str, torch.Tensor] | None,
        num_students: int,
        dimension: int,
    ) -> torch.Tensor:
        if priors is None or "prior" not in priors:
            return torch.zeros(num_students, dimension)

        value = torch.as_tensor(priors["prior"], dtype=torch.float32).detach()
        if value.shape == (num_students, dimension):
            return value.clone()
        if value.ndim == 2 and value.shape[0] == num_students:
            collapsed = value.mean(dim=1, keepdim=True)
            return collapsed.expand(-1, dimension).clone()
        if value.ndim == 1 and value.numel() == dimension:
            return value.unsqueeze(0).expand(num_students, -1).clone()
        if value.ndim == 1 and value.numel() == num_students:
            return value.unsqueeze(1).expand(-1, dimension).clone()
        return torch.zeros(num_students, dimension)

    def _item_init(
        self,
        priors: dict[str, torch.Tensor] | None,
        key: str,
        default_value: float,
    ) -> torch.Tensor:
        if priors is None or key not in priors:
            return torch.full((self.num_items,), float(default_value))
        value = torch.as_tensor(priors[key], dtype=torch.float32).detach().flatten()
        if value.numel() == self.num_items:
            return value.clone()
        return value.mean().expand(self.num_items).clone()

    def _positive_item_init(
        self,
        priors: dict[str, torch.Tensor] | None,
        key: str,
        default_value: float,
    ) -> torch.Tensor:
        return self._item_init(priors, key, default_value).clamp_min(EPS)

    def _probability_logit_init(
        self,
        priors: dict[str, torch.Tensor] | None,
        key: str,
        default_probability: float,
    ) -> torch.Tensor:
        if priors is None or key not in priors:
            return torch.full((self.num_items,), _logit(default_probability))
        value = torch.as_tensor(priors[key], dtype=torch.float32).detach().flatten()
        if value.numel() == self.num_items:
            return value.clone()
        return value.mean().expand(self.num_items).clone()

    @classmethod
    def compute_prob(
        cls,
        ability: torch.Tensor,
        difficulty: torch.Tensor,
        discriminatory: torch.Tensor | None = None,
        guessing: torch.Tensor | None = None,
        slipping: torch.Tensor | None = None,
        loading_factor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute 1PL-4PL probabilities."""
        device = ability.device
        dtype = ability.dtype
        difficulty = difficulty.to(device=device, dtype=dtype)
        if discriminatory is None:
            discriminatory = torch.ones_like(difficulty)
        else:
            discriminatory = discriminatory.to(device=device, dtype=dtype)
        if guessing is None:
            guessing = torch.zeros_like(difficulty)
        else:
            guessing = guessing.to(device=device, dtype=dtype)
        if slipping is None:
            slipping = torch.zeros_like(difficulty)
        else:
            slipping = slipping.to(device=device, dtype=dtype)
        if loading_factor is None:
            loading_shape = difficulty.shape + (ability.shape[-1],)
            loading_factor = torch.ones(
                loading_shape,
                device=device,
                dtype=dtype,
            )
        else:
            loading_factor = loading_factor.to(device=device, dtype=dtype)

        ability_term = (ability.unsqueeze(-2) * loading_factor).sum(dim=-1)
        corr_prob = torch.sigmoid(discriminatory * ability_term + difficulty)
        return _safe_prob((1.0 - slipping) * corr_prob + guessing * (1.0 - corr_prob))

    def get_emission_parameters(self) -> Iterator[torch.nn.Parameter]:
        yield self.difficulty
        if self.PL >= 2:
            yield self.discrimination_raw
        if self.PL >= 3:
            yield self.guess_logits
        if self.PL >= 4:
            yield self.slip_logits
        if self.update_qmatrix:
            yield self.loading_logits

    def get_transition_parameters(
        self,
        index: torch.Tensor | list[int] | None = None,
    ) -> Iterator[torch.nn.Parameter]:
        yield self.student_ability
        if self.train_solution_rationality:
            yield self.solution_rationality

    def get_discrimination(self) -> torch.Tensor:
        if self.PL >= 2:
            return F.softplus(self.discrimination_raw) + EPS
        return self.fixed_discrimination

    def get_guessing(self) -> torch.Tensor:
        if self.PL >= 3:
            return torch.sigmoid(self.guess_logits)
        return self.fixed_guess

    def get_slipping(self) -> torch.Tensor:
        if self.PL >= 4:
            return torch.sigmoid(self.slip_logits)
        return self.fixed_slip

    @property
    def qmatrix(self) -> torch.Tensor:
        return self.loading_logits

    def get_loading_factor(self) -> torch.Tensor:
        return self.loading_logits

    def _all_item_probs(self, ability: torch.Tensor) -> torch.Tensor:
        loading = self.get_loading_factor()
        ability_term = ability @ loading.T
        corr_prob = torch.sigmoid(
            self.get_discrimination().unsqueeze(0) * ability_term
            + self.difficulty.unsqueeze(0)
        )
        guessing = self.get_guessing().unsqueeze(0)
        slipping = self.get_slipping().unsqueeze(0)
        return _safe_prob((1.0 - slipping) * corr_prob + guessing * (1.0 - corr_prob))

    def _item_prob(
        self,
        ability: torch.Tensor,
        item_idx: torch.Tensor,
    ) -> torch.Tensor:
        item_idx = item_idx.long().clamp(min=0, max=self.num_items - 1)
        difficulty = self.difficulty[item_idx]
        discrimination = self.get_discrimination()[item_idx]
        guessing = self.get_guessing()[item_idx]
        slipping = self.get_slipping()[item_idx]
        loading = self.get_loading_factor()[item_idx]
        ability_term = (ability * loading).sum(dim=1)
        corr_prob = torch.sigmoid(discrimination * ability_term + difficulty)
        return _safe_prob((1.0 - slipping) * corr_prob + guessing * (1.0 - corr_prob))

    def forward(
        self,
        index: torch.Tensor,
        observations: torch.Tensor,
        mask: torch.Tensor,
        length: torch.Tensor,
        max_t: int | None = None,
        solution_indices: torch.Tensor | None = None,
        rubric_solution_indices: torch.Tensor | None = None,
        rubric_question_indices: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        device = self.student_ability.device
        observations = observations.to(device).float()  # (B, T, R)
        mask = mask.to(device).bool()  # (B, T, R)
        student_idx = index.to(device).long().clamp(min=0, max=self.num_students - 1)
        scored_observed = ~mask
        if solution_indices is not None and rubric_solution_indices is not None:
            solution_indices = solution_indices.to(device)
            rubric_solution_indices = rubric_solution_indices.to(device)
            scored_observed = scored_rubric_mask(
                scored_observed,
                solution_indices,
                rubric_solution_indices,
            )

        max_length = min(int(length.max().item()), observations.shape[1])
        if max_t is None:
            max_t = max_length
        max_length = min(max_t, max_length)

        ability = self.student_ability[student_idx]
        total_ll = torch.tensor(0.0, device=device)
        all_p_emit: list[torch.Tensor] = []

        for pos in range(max_length):
            observed = scored_observed[:, pos]
            obs_t = observations[:, pos]
            p_emit = self._all_item_probs(ability)
            all_p_emit.append(p_emit)

            obs_f = obs_t[observed]
            p_masked = p_emit[observed]
            if p_masked.numel() > 0:
                total_ll = (
                    total_ll
                    + (
                        obs_f * torch.log(p_masked)
                        + (1.0 - obs_f) * torch.log(1.0 - p_masked)
                    ).sum()
                )

            total_ll = total_ll + self._solution_choice_log_likelihood(
                p_emit,
                ~mask[:, pos] & (pos < length.to(device)).unsqueeze(1),
                student_idx,
                solution_indices[:, pos] if solution_indices is not None else None,
                rubric_question_indices,
                rubric_solution_indices,
            )

        return total_ll, all_p_emit, ability

    def save_parameters(self, output_dir: str | Path) -> None:
        """Save constrained IRT parameters to JSON."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "student_ability": self.student_ability.detach().cpu().tolist(),
            "difficulty": self.difficulty.detach().cpu().tolist(),
            "discrimination": self.get_discrimination().detach().cpu().tolist(),
            "guessing": self.get_guessing().detach().cpu().tolist(),
            "slipping": self.get_slipping().detach().cpu().tolist(),
            "loading": self.get_loading_factor().detach().cpu().tolist(),
            "qmatrix": self.qmatrix.detach().cpu().tolist(),
            "PL": self.PL,
            "D": self.num_skills,
            "update_qmatrix": self.update_qmatrix,
        }
        if self.train_solution_rationality:
            payload["solution_rationality"] = (
                self.get_solution_rationality().detach().cpu().tolist()
            )
        with open(output_dir / "irt_parameters.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)


__all__ = ["ItemResponseTheory"]
