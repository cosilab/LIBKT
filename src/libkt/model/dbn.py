"""
Dynamic Bayesian Network Model
=============================================

This module bridges the TransitionModel and EmissionModel into a
full Dynamic Bayesian Network inference loop.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .emission import EmissionModel, constrain_asymptotes
from .transition import TransitionModel

logger = logging.getLogger(__name__)

EPS = 1e-6
MAX_EXACT_BELIEF_SKILLS = 20

QMATRIX_UPDATE_MODES = {"none", "gradient", "llm"}


def normalize_qmatrix_update_mode(value: str | bool | None) -> str:
    """Return a canonical Q-matrix mode while accepting legacy booleans."""
    if value is None or value is False:
        return "none"
    if value is True:
        return "gradient"
    mode = str(value).strip().lower()
    if mode not in QMATRIX_UPDATE_MODES:
        raise ValueError(
            "update_qmatrix must be one of 'none', 'gradient', or 'llm'; "
            f"got {value!r}."
        )
    return mode


def _sanitize_probs(x: torch.Tensor) -> torch.Tensor:
    """Clamp probabilities to a strict open interval in a dtype-safe way."""
    eps = float(max(EPS, torch.finfo(x.dtype).eps))
    return x.clamp(eps, 1.0 - eps)


# def masked_softmax_pytorch(x, mask):
#     masked_x = x.masked_fill(mask == 0, float("-inf"))
#     softmax_out = F.softmax(masked_x, dim=-1)
#     softmax_out = torch.nan_to_num(softmax_out, nan=0.0)
#     return softmax_out


class LIBKTModel(nn.Module):
    """
    LIBKT Model backed by PyTorch.

    Parameters:
    """

    def __init__(
        self,
        num_students: int,
        num_skills: int,
        num_rubrics: int,
        qmatrix: torch.Tensor | None,
        skill_graph: Dict[int, List[int]],
        priors: Dict[str, torch.Tensor],
        update_qmatrix: str | bool = "none",
        solution_rationality_init: float = 1.0,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        super().__init__()
        # Number of variables
        self.num_students = num_students
        self.num_skills = num_skills
        self.num_rubrics = num_rubrics
        self.skill_graph = skill_graph
        self.update_qmatrix = normalize_qmatrix_update_mode(update_qmatrix)
        self.solution_rationality_init = float(solution_rationality_init)
        self.device = torch.device(device)
        self._binary_state_cache: dict[
            tuple[int, torch.device, torch.dtype], torch.Tensor
        ] = {}
        self.build(priors=priors, qmatrix=qmatrix)

    def _move_unregistered_tensors(self) -> None:
        """Move tensors that are not tracked by nn.Module.to()."""
        # Loading is a plain tensor outside gradient mode, so it is not moved
        # by nn.Module.to(). Keep it aligned with the model device.
        if not isinstance(self.emission_model.loading, nn.Parameter):
            self.emission_model.loading = self.emission_model.loading.to(self.device)
        # else:
        #     self.emission_model.loading_mask = self.emission_model.loading_mask.to(
        #         self.device
        #     )

        # Transition sub-models keep parameters in custom Python containers.
        # Move their underlying storage explicitly.
        for transition_model in self.transition_models:
            transition_model.prior.data = transition_model.prior.data.to(self.device)
            transition_model.beta.data = transition_model.beta.data.to(self.device)
            transition_model.eta.data = transition_model.eta.data.to(self.device)
            transition_model.solution_rationality.data = (
                transition_model.solution_rationality.data.to(self.device)
            )
            for n, g in transition_model.gamma.items():
                transition_model.gamma[n].data = g.data.to(self.device)

    def to(self, *args, **kwargs):
        """Extend nn.Module.to() to include custom, non-registered tensors."""
        module = super().to(*args, **kwargs)

        target_device = kwargs.get("device", None)
        if target_device is None and len(args) > 0:
            if isinstance(args[0], (torch.device, str)):
                target_device = args[0]

        if target_device is not None:
            self.device = torch.device(target_device)
            self._binary_state_cache.clear()
            self._move_unregistered_tensors()

        return module

    def build(
        self, priors: Dict[str, torch.Tensor], qmatrix: Optional[torch.Tensor]
    ) -> None:
        logger.info("Building PyTorch DBN backend...")

        self.emission_model = EmissionModel(
            num_skills=self.num_skills,
            num_rubrics=self.num_rubrics,
            qmatrix=qmatrix,
            update_qmatrix=self.update_qmatrix == "gradient",
            init_a=priors["discrimination"],
            init_b=priors["difficulty"],
            init_c=priors["guessing"],
            init_d=priors["slipping"],
        )

        self.transition_models = []

        def student_prior(value: torch.Tensor, student_index: int) -> torch.Tensor:
            """Accept either shared ``(N,)`` or per-student ``(S, N)`` priors."""
            return value if value.ndim == 1 else value[student_index]

        for sidx in range(self.num_students):
            gamma_init = {k: student_prior(v, sidx) for k, v in priors["gamma"].items()}
            self.transition_models.append(
                TransitionModel(
                    num_skills=self.num_skills,
                    skill_graph=self.skill_graph,
                    init_prior=student_prior(priors["prior"], sidx),
                    init_beta=student_prior(priors["beta"], sidx),
                    init_eta=student_prior(priors["eta"], sidx),
                    init_gamma=gamma_init,
                    init_solution_rationality=self.solution_rationality_init,
                )
            )

        self._move_unregistered_tensors()

    def get_emission_parameters(self) -> Iterator[torch.nn.Parameter]:
        return self.emission_model.parameters()

    @property
    def qmatrix(self) -> torch.Tensor:
        """Return the currently effective rubric-to-skill loading matrix."""
        return self.get_emission_constrained()[-1]

    def update_qmatrix_from_llm(self, qmatrix: torch.Tensor) -> None:
        """Replace the fixed loading matrix produced by an LLM revision.

        LLM updates are deliberately unavailable in the other modes: ``none``
        must remain immutable and ``gradient`` owns an optimizer-bound
        parameter. Rows are normalized in the same way as initialization,
        while an intentionally empty row remains all zero.
        """
        if self.update_qmatrix != "llm":
            raise RuntimeError(
                "LLM Q-matrix replacement requires update_qmatrix='llm'; "
                f"current mode is {self.update_qmatrix!r}."
            )

        replacement = torch.as_tensor(qmatrix).detach()
        expected_shape = (self.num_rubrics, self.num_skills)
        if tuple(replacement.shape) != expected_shape:
            raise ValueError(
                f"Q-matrix must have shape {expected_shape}, got "
                f"{tuple(replacement.shape)}."
            )
        if not torch.isfinite(replacement).all():
            raise ValueError("Q-matrix values must all be finite.")
        if bool((replacement < 0).any()):
            raise ValueError("Q-matrix values must be non-negative.")

        current = self.emission_model.loading
        replacement = replacement.to(device=current.device, dtype=current.dtype)
        replacement = replacement / replacement.sum(dim=1, keepdim=True).clamp_min(
            1e-12
        )
        replacement.requires_grad_(False)
        self.emission_model.loading = replacement

    def get_transition_parameters(
        self, index: torch.Tensor | List[int]
    ) -> Iterator[torch.nn.Parameter]:
        for i in index:
            idx = int(i.item()) if isinstance(i, torch.Tensor) else int(i)
            yield from self.transition_models[idx].parameters()

    # ------------------------------------------------------------------
    # Constrained parameter accessors
    # ------------------------------------------------------------------
    def get_emission_constrained(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return constrained (a, b, c, d, loading)."""
        a = F.softplus(self.emission_model.a) + EPS
        b = self.emission_model.b
        c, d = constrain_asymptotes(
            self.emission_model.c,
            self.emission_model.d,
        )
        loading = self.emission_model.loading
        if self.update_qmatrix == "gradient":
            # loading = masked_softmax_pytorch(loading, self.emission_model.loading_mask)
            loading = F.softmax(self.emission_model.loading, dim=-1)
        return a, b, c, d, loading

    def get_students_constrained(
        self,
        index: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[int, torch.Tensor]]:
        """Apply sigmoid to get constrained student parameters."""
        if index is None:
            index = torch.arange(self.num_students)

        priors = []
        betas = []
        etas = []
        gammas: Dict[int, List[torch.Tensor]] = {}
        for i in index:
            idx = int(i.item()) if isinstance(i, torch.Tensor) else int(i)
            transition_model = self.transition_models[idx]
            priors.append(transition_model.prior)
            betas.append(transition_model.beta)
            etas.append(transition_model.eta)
            for n, g in transition_model.gamma.items():
                n = int(n)  # ensure key is an integer
                if n not in gammas:
                    gammas[n] = []
                gammas[n].append(g)

        priors_output = torch.sigmoid(torch.stack(priors))
        betas_output = torch.sigmoid(torch.stack(betas))
        etas_output = torch.sigmoid(torch.stack(etas))
        gammas_output = {n: torch.sigmoid(torch.stack(g)) for n, g in gammas.items()}
        return priors_output, betas_output, etas_output, gammas_output

    def get_solution_rationality(
        self,
        index: torch.Tensor | List[int] | None = None,
    ) -> torch.Tensor:
        """Return positive per-student solution-choice rationalities."""
        if index is None:
            index = list(range(self.num_students))
        values = []
        for i in index:
            idx = int(i.item()) if isinstance(i, torch.Tensor) else int(i)
            values.append(self.transition_models[idx].solution_rationality)
        return F.softplus(torch.stack(values)) + EPS

    def mf_transition(
        self,
        q_prev: torch.Tensor,
        beta: torch.Tensor,
        eta: torch.Tensor,
        gamma: Dict[int, torch.Tensor],
    ) -> torch.Tensor:
        """Mean-field transition: update per-skill marginals.

        Parameters
        ----------
        q_prev : (B, N) tensor
            P(S_{t-1}^n = 1) for each skill.
        beta, eta : (B, N) tensors
            Learning / forgetting rates.
        gamma : dict
            ``{skill_id: (B, K) tensor}`` penalty rates for prerequisites.

        Returns
        -------
        q_next : (B, N) tensor
            Updated marginals P(S_t^n = 1).
        """
        q_next = torch.zeros_like(q_prev)
        for n in range(self.num_skills):
            prereqs = self.skill_graph.get(n, [])
            q_n_prev = q_prev[:, n]

            if len(prereqs) == 0:
                q_next[:, n] = beta[:, n] * (1 - q_n_prev) + (1 - eta[:, n]) * q_n_prev
            else:
                gamma_n = gamma[n]  # (B, K)
                prereq_q = q_prev[:, prereqs]  # (B, K)
                mf_prod_un = torch.prod(prereq_q + (1 - prereq_q) * gamma_n, dim=1)
                p_learn = beta[:, n] * mf_prod_un
                mf_prod_le = torch.prod(prereq_q * gamma_n + (1 - prereq_q), dim=1)
                p_retain = 1.0 - eta[:, n] * mf_prod_le
                q_next[:, n] = (1 - q_n_prev) * p_learn + q_n_prev * p_retain

        return _sanitize_probs(q_next)

    def mf_emission_probs(
        self,
        q_skills: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        loading: torch.Tensor,
    ) -> torch.Tensor:
        """P(Y^r = 1 | skills) under mean-field.

        4PL-IRT: P = c·(1−φ) + (1−d)·φ, where
        φ = σ(a·(logit(L·q) − b)).

        Parameters
        ----------
        q_skills : (..., N) tensor
            Skill marginals.

        Returns
        -------
        (..., R) predicted probabilities.
        """
        proj = torch.logit(_sanitize_probs(torch.matmul(q_skills, loading.T)))
        phi = torch.sigmoid(a * (proj - b))
        p = c * (1.0 - phi) + (1.0 - d) * phi
        return _sanitize_probs(p)

    def observation_probabilities(
        self,
        latent_probabilities: torch.Tensor,
        rubric_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map latent rubric outcomes to reported grades (identity by default)."""
        return latent_probabilities

    def mf_update_beliefs(
        self,
        q_skills: torch.Tensor,
        obs_t: torch.Tensor,
        observed: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        loading: torch.Tensor,
    ) -> torch.Tensor:
        """Exactly update skill marginals for a factorized incoming prior.

        For each active batch row, enumerate the binary states of only the
        skills connected to an observed rubric, multiply their factorized
        prior by the complete observed-rubric likelihood, normalize in log
        space, and return the posterior marginals.  The posterior correlations
        are discarded because this interface carries only per-skill marginals.

        Returns
        -------
        (B, N) updated skill marginals.
        """
        q_new = q_skills.detach().clone()
        active_rows = observed.any(dim=1)
        if not bool(active_rows.any()):
            return q_new

        detached_parameters = tuple(
            parameter.detach() for parameter in (a, b, c, d, loading)
        )
        a_fixed, b_fixed, c_fixed, d_fixed, loading_fixed = detached_parameters

        with torch.no_grad():
            for batch_index in torch.nonzero(active_rows, as_tuple=False).flatten():
                row_index = int(batch_index.item())
                rubric_indices = torch.nonzero(
                    observed[row_index],
                    as_tuple=False,
                ).flatten()
                observed_loading = loading_fixed[rubric_indices]
                relevant_skills = torch.nonzero(
                    observed_loading.abs().sum(dim=0).gt(0),
                    as_tuple=False,
                ).flatten()
                if relevant_skills.numel() == 0:
                    continue
                if relevant_skills.numel() > MAX_EXACT_BELIEF_SKILLS:
                    raise ValueError(
                        "Exact Bayesian belief update requires enumerating "
                        f"2^{int(relevant_skills.numel())} states, exceeding the "
                        f"supported limit of {MAX_EXACT_BELIEF_SKILLS} connected "
                        "skills."
                    )

                states = self._binary_states(
                    int(relevant_skills.numel()),
                    device=q_skills.device,
                    dtype=q_skills.dtype,
                )
                prior = _sanitize_probs(q_skills[row_index, relevant_skills].detach())
                log_one_minus_prior = torch.log1p(-prior)
                log_prior = log_one_minus_prior.sum() + states @ (
                    torch.log(prior) - log_one_minus_prior
                )

                probabilities = self.mf_emission_probs(
                    states,
                    a_fixed[rubric_indices],
                    b_fixed[rubric_indices],
                    c_fixed[rubric_indices],
                    d_fixed[rubric_indices],
                    observed_loading[:, relevant_skills],
                )
                probabilities = self.observation_probabilities(
                    probabilities, rubric_indices
                )
                outcomes = obs_t[row_index, rubric_indices].to(
                    device=q_skills.device,
                    dtype=q_skills.dtype,
                )
                log_likelihood = (
                    outcomes * torch.log(probabilities)
                    + (1.0 - outcomes) * torch.log1p(-probabilities)
                ).sum(dim=1)
                posterior = torch.softmax(log_prior + log_likelihood, dim=0)
                q_new[row_index, relevant_skills] = posterior @ states

        return q_new

    def _binary_states(
        self,
        num_skills: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return all binary states for ``num_skills`` in a reusable tensor."""
        key = (int(num_skills), torch.device(device), dtype)
        states = self._binary_state_cache.get(key)
        if states is None:
            state_ids = torch.arange(
                1 << num_skills,
                device=device,
                dtype=torch.long,
            )
            shifts = torch.arange(num_skills, device=device, dtype=torch.long)
            states = state_ids.unsqueeze(1).bitwise_right_shift(shifts).bitwise_and(1)
            states = states.to(dtype=dtype)
            self._binary_state_cache[key] = states
        return states

    def forward(
        self,
        index: torch.Tensor,
        observations: torch.Tensor,
        mask: torch.Tensor,
        length: torch.Tensor,
        max_t: int | None = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        a, b, c, d, loading = self.get_emission_constrained()
        priors, betas, etas, gammas = self.get_students_constrained(index)
        observations = observations.to(self.device)  # (B, T, R)
        mask = mask.to(self.device)  # (B, T, R)
        length = length.to(self.device)

        max_length = int(length.max().item())
        if max_t is None:
            max_t = max_length
        max_length = min(max_t, max_length, observations.shape[1])
        q_skills = priors  # (B, N)
        total_ll = torch.tensor(0.0, device=self.device)
        all_p_emit = []

        for t in range(max_length):
            observed = ~mask[:, t]
            obs_t = observations[:, t].float()
            p_emit = self.mf_emission_probs(q_skills, a, b, c, d, loading)
            p_emit = self.observation_probabilities(p_emit)
            all_p_emit.append(p_emit)

            if bool(observed.any()):
                obs_f = obs_t[observed]
                p_masked = p_emit[observed]
                ll_t = (
                    obs_f * torch.log(p_masked) + (1 - obs_f) * torch.log(1 - p_masked)
                ).sum()
                total_ll = total_ll + ll_t

            q_skills = self.mf_update_beliefs(
                q_skills, obs_t, observed, a, b, c, d, loading
            )

            if t < max_length - 1:
                q_skills = self.mf_transition(q_skills, betas, etas, gammas)
        return total_ll, all_p_emit, q_skills

    def save_parameters(self, output_dir: str) -> None:
        """Save model parameters to JSON files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save emission parameters
        a, b, c, d, loading = self.get_emission_constrained()
        with open(output_dir / "emission_parameters.json", "w") as f:
            json.dump(
                {
                    "discrimination": a.detach().cpu().tolist(),
                    "difficulty": b.detach().cpu().tolist(),
                    "guessing": c.detach().cpu().tolist(),
                    "slipping": d.detach().cpu().tolist(),
                    "loading": loading.detach().cpu().tolist(),
                },
                f,
                indent=4,
            )

        # Save transition parameters
        transition_params = {}
        for i, model in enumerate(self.transition_models):
            priors = model.prior.detach().cpu().tolist()
            betas = model.beta.detach().cpu().tolist()
            etas = model.eta.detach().cpu().tolist()
            gammas = {n: g.detach().cpu().tolist() for n, g in model.gamma.items()}
            transition_params[i] = {
                "prior": priors,
                "beta": betas,
                "eta": etas,
                "gamma": gammas,
                "solution_rationality": float(
                    F.softplus(model.solution_rationality).detach().cpu().item()
                ),
            }
        with open(output_dir / "transition_parameters.json", "w") as f:
            json.dump(transition_params, f, indent=4)
