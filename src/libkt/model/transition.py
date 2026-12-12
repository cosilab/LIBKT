"""
Skill transition model:  p(S_t^n | P_t^n)
==========================================

Stores parameters for the following reparameterised transition probabilities:

.. math::

    P(S_t^n = 1 | S_{t-1}^n, S_{t-1}^{k_1}, ..., S_{t-1}^{k_K}) =
        \\begin{cases}
            \\beta_n \\prod_{k} \\gamma_{kn}^{1 - S_{t-1}^k}
                & \\text{if } S_{t-1}^n = 0 \\\\
            1 - \\eta_n \\prod_{k} \\gamma_{kn}^{S_{t-1}^k}
                & \\text{if } S_{t-1}^n = 1
        \\end{cases}

The number of parameters per skill is **K + 2** (β, η, and one γ per
prerequisite), which is linear rather than the exponential :math:`2^{K+1}`
of a full CPT.

Parameters are stored as unconstrained logits and transformed to probabilities
by the model and inference routines.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)
EPS = 1e-6


def _softplus_inverse(value: float | torch.Tensor) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32).clamp_min(EPS)
    return torch.log(torch.expm1(tensor))


class TransitionModel(nn.Module):
    """Manages the reparameterised transition parameters for all skills.

    Parameters:
        num_skills:        Number of skills N.
        skill_graph:  ``{skill_idx: [prereq_idx, …]}``.  A skill's own
                           previous state is always implicitly included.
        init_beta:         Initial base learning rate.
        init_eta:          Initial base forgetting rate.
        init_gamma:        Initial penalty factor.
    """

    def __init__(
        self,
        num_skills: int,
        skill_graph: Optional[Dict[int, List[int]]] = None,
        init_prior: float | torch.Tensor = 0.0,
        init_beta: float | torch.Tensor = 0.3,
        init_eta: float | torch.Tensor = 0.05,
        init_gamma: float | torch.Tensor | Dict[int, torch.Tensor] = 0.5,
        init_solution_rationality: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_skills = num_skills
        self.skill_graph = skill_graph or {}

        # ------------------------------------------------------------------
        # Allocate per-skill parameters
        # β_n  (base learning rate)   – shape (N,)
        # η_n  (base forgetting rate) – shape (N,)
        # γ_{kn} (penalty rate)       – stored as a dict  n → tensor(K_n,)
        # ------------------------------------------------------------------
        if isinstance(init_prior, torch.Tensor):
            assert init_prior.shape == (num_skills,)
            self.prior = nn.Parameter(init_prior)
        else:
            self.prior = nn.Parameter(torch.full((num_skills,), init_prior))

        if isinstance(init_beta, torch.Tensor):
            assert init_beta.shape == (num_skills,)
            self.beta = nn.Parameter(init_beta)
        else:
            self.beta = nn.Parameter(torch.full((num_skills,), init_beta))

        if isinstance(init_eta, torch.Tensor):
            assert init_eta.shape == (num_skills,)
            self.eta = nn.Parameter(init_eta)
        else:
            self.eta = nn.Parameter(torch.full((num_skills,), init_eta))

        self.solution_rationality = nn.Parameter(
            _softplus_inverse(init_solution_rationality).reshape(())
        )

        if isinstance(init_gamma, dict):
            assert set(init_gamma.keys()) == set(
                self.skill_graph.keys()
            ), "init_gamma keys must match skill_graph keys"
            self.gamma = {str(n): nn.Parameter(g) for n, g in init_gamma.items()}
        else:
            self.gamma = {}
            for n in range(num_skills):
                prereqs = self.skill_graph.get(n, [])
                if len(prereqs) > 0:
                    if isinstance(init_gamma, torch.Tensor):
                        assert init_gamma.shape == (len(prereqs),)
                        self.gamma[str(n)] = nn.Parameter(init_gamma)
                    else:
                        self.gamma[str(n)] = nn.Parameter(
                            torch.full((len(prereqs),), init_gamma)
                        )
        self.gamma = nn.ParameterDict({n: g for n, g in self.gamma.items()})

    # def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]:
    #     yield self.prior
    #     yield self.beta
    #     yield self.eta
    #     yield self.solution_rationality
    #     for g in self.gamma.values():
    #         yield g

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def state_dict(self, **kwargs) -> dict:
        return {
            "prior": self.prior,
            "beta": self.beta,
            "eta": self.eta,
            "solution_rationality": self.solution_rationality,
            "gamma": {n: g for n, g in self.gamma.items()},
        }

    def load_state_dict(self, d: dict, **kwargs) -> None:
        # Copy into registered parameters so existing optimizers keep their
        # references and restored models do not share parameters with the source.
        with torch.no_grad():
            self.beta.copy_(d["beta"])
            self.eta.copy_(d["eta"])
            for name in ("prior", "solution_rationality"):
                if name in d:
                    getattr(self, name).copy_(d[name])
        self.gamma.load_state_dict(d["gamma"], **kwargs)
