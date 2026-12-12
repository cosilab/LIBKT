"""Classic Bayesian Knowledge Tracing baseline with the LIBKT DBN API.

The baseline collapses the skill space into a single latent mastery variable
per student.  It accepts the same batched tensors as :class:`LIBKTModel` and
returns ``(log_likelihood, emission_probabilities, final_belief)`` so it can be
trained and evaluated by the shared MLE runner.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn

from ...data.dataset import scored_rubric_mask

EPS = 1e-6


def _logit(probability: float) -> float:
    probability = min(max(float(probability), EPS), 1.0 - EPS)
    return math.log(probability / (1.0 - probability))


def _bounded_sigmoid(
    value: torch.Tensor,
    lower: float = EPS,
    upper: float = 1.0 - EPS,
) -> torch.Tensor:
    return lower + (upper - lower) * torch.sigmoid(value)


def _safe_prob(value: torch.Tensor) -> torch.Tensor:
    return value.clamp(EPS, 1.0 - EPS)


class BayesianKnowledgeTracing(nn.Module):
    """Single-skill BKT with per-student transitions and shared emissions."""

    def __init__(
        self,
        num_students: int = 1,
        num_skills: int = 1,
        num_rubrics: int | None = None,
        priors: dict[str, torch.Tensor] | None = None,
        device: torch.device | str = torch.device("cpu"),
        init_prior: float = 0.2,
        init_learn: float = 0.1,
        init_forget: float = 0.01,
        init_guess: float = 0.2,
        init_slip: float = 0.1,
        min_prob: float = EPS,
        max_prob: float = 1.0 - EPS,
        num_items: int | None = None,
        num_concepts: int | None = None,
        **_,
    ) -> None:
        super().__init__()
        if num_students <= 0:
            raise ValueError("num_students must be positive.")
        if not 0.0 < min_prob < max_prob < 1.0:
            raise ValueError("min_prob and max_prob must lie inside (0, 1).")

        resolved_rubrics = num_rubrics if num_rubrics is not None else num_items
        if resolved_rubrics is None:
            resolved_rubrics = 1
        if resolved_rubrics <= 0:
            raise ValueError("num_rubrics must be positive.")

        self.num_students = int(num_students)
        self.num_skills = int(num_skills or num_concepts or 1)
        self.num_rubrics = int(resolved_rubrics)
        self.num_c = 1
        self.num_concepts = 1
        self.min_prob = float(min_prob)
        self.max_prob = float(max_prob)
        self.device = torch.device(device)

        self.prior_logits = nn.Parameter(
            self._student_init_logits(priors, "prior", init_prior)
        )
        self.learn_logits = nn.Parameter(
            self._student_init_logits(priors, "beta", init_learn)
        )
        self.forget_logits = nn.Parameter(
            self._student_init_logits(priors, "eta", init_forget)
        )
        self.guess_logits = nn.Parameter(
            self._shared_init_logit(priors, "guessing", init_guess)
        )
        self.slip_logits = nn.Parameter(
            self._shared_init_logit(priors, "slipping", init_slip)
        )
        self.to(self.device)

    def _student_init_logits(
        self,
        priors: dict[str, torch.Tensor] | None,
        key: str,
        default_probability: float,
    ) -> torch.Tensor:
        if priors is None or key not in priors:
            return torch.full((self.num_students,), _logit(default_probability))

        value = torch.as_tensor(priors[key], dtype=torch.float32).detach().clone()
        if value.ndim == 2:
            if value.shape[0] == self.num_students:
                return value.mean(dim=1)
            if value.shape[0] == 1:
                return value.mean(dim=1).expand(self.num_students).clone()
        if value.ndim == 1:
            if value.numel() == self.num_students:
                return value
            return value.mean().expand(self.num_students).clone()
        return torch.full((self.num_students,), _logit(default_probability))

    @staticmethod
    def _shared_init_logit(
        priors: dict[str, torch.Tensor] | None,
        key: str,
        default_probability: float,
    ) -> torch.Tensor:
        if priors is None or key not in priors:
            return torch.tensor(_logit(default_probability), dtype=torch.float32)
        return torch.as_tensor(priors[key], dtype=torch.float32).detach().mean().clone()

    def get_emission_parameters(self) -> Iterator[torch.nn.Parameter]:
        yield self.guess_logits
        yield self.slip_logits

    def get_transition_parameters(self, *_) -> Iterator[torch.nn.Parameter]:
        yield self.prior_logits
        yield self.learn_logits
        yield self.forget_logits

    def probabilities(
        self, student_idx: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Return constrained BKT probabilities."""
        if student_idx is None:
            prior_logits = self.prior_logits
            learn_logits = self.learn_logits
            forget_logits = self.forget_logits
        else:
            student_idx = student_idx.long().clamp(min=0, max=self.num_students - 1)
            prior_logits = self.prior_logits[student_idx]
            learn_logits = self.learn_logits[student_idx]
            forget_logits = self.forget_logits[student_idx]
        return {
            "prior": _bounded_sigmoid(prior_logits, self.min_prob, self.max_prob),
            "learn": _bounded_sigmoid(learn_logits, self.min_prob, self.max_prob),
            "forget": _bounded_sigmoid(forget_logits, self.min_prob, self.max_prob),
            "guess": _bounded_sigmoid(
                self.guess_logits,
                self.min_prob,
                self.max_prob,
            ),
            "slip": _bounded_sigmoid(
                self.slip_logits,
                self.min_prob,
                self.max_prob,
            ),
        }

    def forward(
        self,
        index: torch.Tensor,
        observations: torch.Tensor,
        mask: torch.Tensor,
        length: torch.Tensor,
        max_t: int | None = None,
        solution_indices: torch.Tensor | None = None,
        rubric_solution_indices: torch.Tensor | None = None,
        **_,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """Run differentiable Bayesian filtering over rubric observations."""
        device = self.prior_logits.device
        responses = observations.to(device).float()
        masks = mask.to(device).bool()
        student_idx = index.to(device).long()
        scored_observed = ~masks
        if solution_indices is not None and rubric_solution_indices is not None:
            solution_indices = solution_indices.to(device)
            rubric_solution_indices = rubric_solution_indices.to(device)
            scored_observed = scored_rubric_mask(
                scored_observed,
                solution_indices,
                rubric_solution_indices,
            )
        max_length = min(int(length.max().item()), responses.shape[1])
        if max_t is None:
            max_t = max_length
        max_length = min(max_t, max_length)

        batch_size, _, num_rubrics = responses.shape
        params = self.probabilities(student_idx)
        prior = params["prior"]
        learn = params["learn"]
        forget = params["forget"]
        guess = params["guess"]
        slip = params["slip"]
        belief = prior
        total_ll = torch.tensor(0.0, device=device)
        all_p_emit: list[torch.Tensor] = []

        for pos in range(max_length):
            obs_t = responses[:, pos]
            observed = scored_observed[:, pos]
            p_correct = _safe_prob(belief * (1.0 - slip) + (1.0 - belief) * guess)
            p_emit = p_correct.unsqueeze(1).expand(batch_size, num_rubrics)
            all_p_emit.append(_safe_prob(p_emit))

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

            for rubric_idx in range(num_rubrics):
                valid_r = observed[:, rubric_idx]
                if not valid_r.any().item():
                    continue
                response_r = obs_t[:, rubric_idx]
                p_r = _safe_prob(belief * (1.0 - slip) + (1.0 - belief) * guess)
                posterior_if_correct = _safe_prob(belief * (1.0 - slip) / p_r)
                posterior_if_incorrect = _safe_prob(
                    belief * slip / _safe_prob(1.0 - p_r)
                )
                posterior = torch.where(
                    response_r > 0.5,
                    posterior_if_correct,
                    posterior_if_incorrect,
                )
                belief = torch.where(valid_r, posterior, belief)

            if pos < max_length - 1:
                belief = _safe_prob(belief * (1.0 - forget) + (1.0 - belief) * learn)

        return total_ll, all_p_emit, belief

    def save_parameters(self, output_dir: str | Path) -> None:
        """Save constrained BKT parameters to JSON."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        params = self.probabilities()
        payload = {
            "prior": params["prior"].detach().cpu().tolist(),
            "learn": params["learn"].detach().cpu().tolist(),
            "forget": params["forget"].detach().cpu().tolist(),
            "guess": float(params["guess"].detach().cpu()),
            "slip": float(params["slip"].detach().cpu()),
        }
        with open(output_dir / "bkt_parameters.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)


__all__ = ["BayesianKnowledgeTracing"]
