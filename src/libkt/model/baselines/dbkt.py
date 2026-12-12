"""Dynamic Bayesian Knowledge Tracing baseline with the LIBKT DBN API.

DBKT is implemented as a mean-field, multi-skill BKT model.  It shares the
DBN model's constructor, parameter accessor, forward, and serialization
contracts so the common MLE trainer/evaluator can run it directly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn

from ...data.dataset import scored_rubric_mask
from ._qmatrix import resolve_qmatrix
from ._solution import StudentSolutionRationalityMixin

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


def _as_qmatrix(
    qmatrix: list[list[float]] | torch.Tensor | None,
    num_rubrics: int,
    num_skills: int,
) -> torch.Tensor:
    matrix = resolve_qmatrix(qmatrix, num_rubrics, num_skills)

    empty_rows = matrix.sum(dim=1) <= 0
    if empty_rows.any():
        matrix = matrix.clone()
        matrix[empty_rows] = 1.0
    return matrix / matrix.sum(dim=1, keepdim=True).clamp_min(EPS)


def _parse_skill_graph(
    raw: dict[Any, Any] | None,
    num_skills: int,
) -> dict[int, list[int]]:
    graph: dict[int, list[int]] = {}
    for raw_skill, raw_prereqs in (raw or {}).items():
        skill = int(raw_skill)
        if not 0 <= skill < num_skills:
            continue
        prereqs = sorted(
            {
                int(prereq)
                for prereq in (raw_prereqs or [])
                if 0 <= int(prereq) < num_skills and int(prereq) != skill
            }
        )
        if prereqs:
            graph[skill] = prereqs
    return graph


def _dependency_mask(
    skill_graph: dict[int, list[int]],
    num_skills: int,
) -> torch.Tensor:
    mask = torch.zeros(num_skills, num_skills, dtype=torch.float32)
    for skill, prereqs in skill_graph.items():
        for prereq in prereqs:
            mask[skill, prereq] = 1.0
    return mask


class DynamicBayesianKnowledgeTracing(StudentSolutionRationalityMixin, nn.Module):
    """Mean-field DBKT with student-specific transition parameters."""

    def __init__(
        self,
        num_students: int = 1,
        num_skills: int = 1,
        num_rubrics: int | None = None,
        qmatrix: list[list[float]] | torch.Tensor | None = None,
        skill_graph: dict[Any, Any] | None = None,
        priors: dict[str, torch.Tensor] | None = None,
        update_qmatrix: bool = False,
        device: torch.device | str = torch.device("cpu"),
        init_prior: float = 0.2,
        init_learn: float = 0.1,
        init_forget: float = 0.01,
        init_guess: float = 0.2,
        init_slip: float = 0.1,
        init_dependency_weight: float = 0.0,
        min_prob: float = EPS,
        max_prob: float = 1.0 - EPS,
        num_items: int | None = None,
        train_solution_rationality: bool = False,
        solution_rationality_init: float = 1.0,
        **_,
    ) -> None:
        super().__init__()
        resolved_rubrics = num_rubrics if num_rubrics is not None else num_items
        if resolved_rubrics is None:
            raise ValueError("num_rubrics must be provided.")
        if resolved_rubrics <= 0:
            raise ValueError("num_rubrics must be positive.")
        if num_skills <= 0:
            raise ValueError("num_skills must be positive.")
        if num_students <= 0:
            raise ValueError("num_students must be positive.")
        if not 0.0 < min_prob < max_prob < 1.0:
            raise ValueError("min_prob and max_prob must lie inside (0, 1).")

        self.num_students = int(num_students)
        self.num_skills = int(num_skills)
        self.num_rubrics = int(resolved_rubrics)
        self.num_items = self.num_rubrics
        self.num_c = self.num_skills
        self.min_prob = float(min_prob)
        self.max_prob = float(max_prob)
        self.device = torch.device(device)
        self.skill_graph = _parse_skill_graph(skill_graph, self.num_skills)
        self.trained_qmatrix = update_qmatrix

        normalized_qmatrix = _as_qmatrix(qmatrix, self.num_rubrics, self.num_skills)
        if update_qmatrix:
            self.qmatrix = nn.Parameter(normalized_qmatrix)
        else:
            self.register_buffer("qmatrix", normalized_qmatrix)
        self.register_buffer(
            "skill_dependency_mask",
            _dependency_mask(self.skill_graph, self.num_skills),
        )

        self.prior_logits = nn.Parameter(
            self._student_skill_init_logits(priors, "prior", init_prior)
        )
        self.learn_logits = nn.Parameter(
            self._student_skill_init_logits(priors, "beta", init_learn)
        )
        self.forget_logits = nn.Parameter(
            self._student_skill_init_logits(priors, "eta", init_forget)
        )
        self.guess_logits = nn.Parameter(
            self._skill_init_logits(priors, "guessing", init_guess, normalized_qmatrix)
        )
        self.slip_logits = nn.Parameter(
            self._skill_init_logits(priors, "slipping", init_slip, normalized_qmatrix)
        )
        self.dependency_weights = nn.Parameter(
            torch.full(
                (self.num_skills, self.num_skills),
                float(init_dependency_weight),
            )
        )
        self._initialize_solution_rationality(
            train_solution_rationality, solution_rationality_init
        )
        self.to(self.device)

    def _student_skill_init_logits(
        self,
        priors: dict[str, torch.Tensor] | None,
        key: str,
        default_probability: float,
    ) -> torch.Tensor:
        if priors is None or key not in priors:
            return torch.full(
                (self.num_students, self.num_skills),
                _logit(default_probability),
            )

        value = torch.as_tensor(priors[key], dtype=torch.float32).detach().clone()
        if value.shape == (self.num_students, self.num_skills):
            return value
        if value.shape == (self.num_skills,):
            return value.unsqueeze(0).expand(self.num_students, -1).clone()
        if value.shape == (self.num_students,):
            return value.unsqueeze(1).expand(-1, self.num_skills).clone()
        return torch.full(
            (self.num_students, self.num_skills),
            _logit(default_probability),
        )

    def _skill_init_logits(
        self,
        priors: dict[str, torch.Tensor] | None,
        key: str,
        default_probability: float,
        qmatrix: torch.Tensor,
    ) -> torch.Tensor:
        if priors is None or key not in priors:
            return torch.full((self.num_skills,), _logit(default_probability))

        value = (
            torch.as_tensor(priors[key], dtype=torch.float32)
            .detach()
            .flatten()
            .to(qmatrix.device)
        )
        if value.numel() == self.num_skills:
            return value.clone()
        if value.numel() == self.num_rubrics:
            denom = qmatrix.sum(dim=0).clamp_min(EPS)
            return (qmatrix.T @ value / denom).clone()
        return value.mean().expand(self.num_skills).clone()

    def get_emission_parameters(self) -> Iterator[torch.nn.Parameter]:
        yield self.guess_logits
        yield self.slip_logits
        yield self.dependency_weights
        if self.trained_qmatrix:
            yield self.qmatrix

    def get_transition_parameters(
        self,
        index: torch.Tensor | list[int] | None = None,
    ) -> Iterator[torch.nn.Parameter]:
        yield self.prior_logits
        yield self.learn_logits
        yield self.forget_logits
        if self.train_solution_rationality:
            yield self.solution_rationality

    def _selected_logits(
        self,
        student_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if student_idx is None:
            return {
                "prior": self.prior_logits,
                "learn": self.learn_logits,
                "forget": self.forget_logits,
            }
        student_idx = student_idx.long().clamp(min=0, max=self.num_students - 1)
        return {
            "prior": self.prior_logits[student_idx],
            "learn": self.learn_logits[student_idx],
            "forget": self.forget_logits[student_idx],
        }

    def probabilities(
        self,
        student_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        logits = self._selected_logits(student_idx)
        return {
            "prior": _bounded_sigmoid(logits["prior"], self.min_prob, self.max_prob),
            "learn": _bounded_sigmoid(logits["learn"], self.min_prob, self.max_prob),
            "forget": _bounded_sigmoid(
                logits["forget"],
                self.min_prob,
                self.max_prob,
            ),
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

    def _masked_dependency_weights(self) -> torch.Tensor:
        return self.dependency_weights * self.skill_dependency_mask

    def _predict_rubrics(
        self,
        belief: torch.Tensor,
        params: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        skill_probs = belief * (1.0 - params["slip"]) + (1.0 - belief) * params["guess"]
        return _safe_prob(skill_probs @ self.qmatrix.T)

    def _bayes_update(
        self,
        belief: torch.Tensor,
        obs_t: torch.Tensor,
        observed: torch.Tensor,
        params: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        for rubric_idx in range(self.num_rubrics):
            valid_r = observed[:, rubric_idx]
            if not valid_r.any().item():
                continue

            skill_mask = self.qmatrix[rubric_idx] > 0
            if not skill_mask.any().item():
                continue

            response = obs_t[:, rubric_idx].float().unsqueeze(1)
            p_known = 1.0 - params["slip"]
            p_unknown = params["guess"]
            likelihood_known = response * p_known + (1.0 - response) * (1.0 - p_known)
            likelihood_unknown = response * p_unknown + (1.0 - response) * (
                1.0 - p_unknown
            )
            numerator = belief * likelihood_known
            denominator = numerator + (1.0 - belief) * likelihood_unknown
            posterior = _safe_prob(numerator / denominator.clamp_min(EPS))
            update_mask = valid_r.unsqueeze(1) & skill_mask.unsqueeze(0)
            belief = torch.where(update_mask, posterior, belief)
        return belief

    def _transition(
        self,
        belief: torch.Tensor,
        logits: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        dependency_signal = belief @ self._masked_dependency_weights().T
        learn = _bounded_sigmoid(
            logits["learn"] + dependency_signal,
            self.min_prob,
            self.max_prob,
        )
        forget = _bounded_sigmoid(
            logits["forget"] - dependency_signal,
            self.min_prob,
            self.max_prob,
        )
        return _safe_prob((1.0 - belief) * learn + belief * (1.0 - forget))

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
        device = self.prior_logits.device
        observations = observations.to(device).float()
        mask = mask.to(device).bool()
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

        logits = self._selected_logits(student_idx)
        params = self.probabilities(student_idx)
        belief = params["prior"]
        total_ll = torch.tensor(0.0, device=device)
        all_p_emit: list[torch.Tensor] = []

        for pos in range(max_length):
            observed = scored_observed[:, pos]
            obs_t = observations[:, pos]
            p_emit = self._predict_rubrics(belief, params)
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

            belief = self._bayes_update(belief, obs_t, observed, params)
            if pos < max_length - 1:
                belief = self._transition(belief, logits)

        return total_ll, all_p_emit, belief

    def save_parameters(self, output_dir: str | Path) -> None:
        """Save constrained DBKT parameters to JSON."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        params = self.probabilities()
        payload = {
            "prior": params["prior"].detach().cpu().tolist(),
            "learn": params["learn"].detach().cpu().tolist(),
            "forget": params["forget"].detach().cpu().tolist(),
            "guess": params["guess"].detach().cpu().tolist(),
            "slip": params["slip"].detach().cpu().tolist(),
            "dependency_weights": self._masked_dependency_weights()
            .detach()
            .cpu()
            .tolist(),
            "qmatrix": self.qmatrix.detach().cpu().tolist(),
        }
        if self.train_solution_rationality:
            payload["solution_rationality"] = (
                self.get_solution_rationality().detach().cpu().tolist()
            )
        with open(output_dir / "dbkt_parameters.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)


__all__ = ["DynamicBayesianKnowledgeTracing"]
