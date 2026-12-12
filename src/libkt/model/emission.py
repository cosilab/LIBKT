"""
Emission (observation) model:  p(Y^r_{t,j} | S_t)
==================================================

Implements the following 4PL-IRT-inspired emission probabilities:

.. math::

    P(Y^r_{t,j} = 1 | \\mathbf{S}_t) =
        c \\cdot (1 - \\varphi) + (1 - d) \\cdot \\varphi

    \\varphi = \\sigma\\bigl(
        a \\, (\\operatorname{logit}(\\mathbf{l}^\\top \\mathbf{s}) - b)
    \\bigr)

where

* ``a``  — discrimination parameter (per rubric)
* ``b``  — difficulty parameter (per rubric)
* ``c``  — guessing probability (per rubric)
* ``d``  — slipping probability (per rubric)
* ``l``  — loading vector linking skills to the rubric (N-dim)
* ``s``  — binary skill mastery vector

This module stores per-rubric parameters and normalized skill loadings for
PyTorch-based inference. Skill states can be scored directly without
constructing a full conditional probability table.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)
EPS = 1e-6
ASYMPTOTE_PARAMETERIZATION = "ordered_4pl_v1"
ASYMPTOTE_PARAMETERIZATION_VERSION = 1


def _softplus_inverse(value: float | torch.Tensor) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32).clamp_min(EPS)
    return torch.log(torch.expm1(tensor))


def constrain_asymptotes(
    guessing_logit: torch.Tensor,
    conditional_slip_logit: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ordered 4PL guessing and slipping probabilities.

    ``conditional_slip_logit`` parameterizes slipping as a fraction of the
    probability mass above the guessing floor.  This guarantees
    ``guessing < 1 - slipping`` with a numerical gap of at least ``EPS``.
    """
    guessing = torch.sigmoid(guessing_logit).clamp(EPS, 1.0 - 2.0 * EPS)
    max_slipping = 1.0 - guessing - EPS
    slipping = max_slipping * torch.sigmoid(conditional_slip_logit)
    return guessing, slipping


def ordered_slip_logit(
    guessing: torch.Tensor,
    slipping: torch.Tensor,
) -> torch.Tensor:
    """Encode constrained slipping under the ordered 4PL parameterization."""
    guessing = guessing.clamp(EPS, 1.0 - 2.0 * EPS)
    max_slipping = 1.0 - guessing - EPS
    dtype_eps = max(EPS, torch.finfo(slipping.dtype).eps)
    conditional_slipping = (slipping / max_slipping).clamp(
        dtype_eps,
        1.0 - dtype_eps,
    )
    return torch.logit(conditional_slipping)


def migrate_independent_slip_logit(
    guessing_logit: torch.Tensor,
    slipping_logit: torch.Tensor,
) -> torch.Tensor:
    """Convert the legacy independent slip logit to the ordered form."""
    guessing = torch.sigmoid(guessing_logit)
    slipping = torch.sigmoid(slipping_logit)
    return ordered_slip_logit(guessing, slipping)


class EmissionModel(nn.Module):
    """Manages the 4PL IRT-style emission parameters for all rubrics.

    Parameters:
        num_skills:      Number of skills N.
        num_rubrics:     Total number of rubric slots across all questions.
        qmatrix:        Binary or soft Q-matrix of shape ``(num_rubrics, num_skills)``.
                         Entry ``(r, n)`` indicates the degree to which rubric ``r``
                         depends on skill ``n``.
        init_a:          Initial discrimination.
        init_b:          Initial difficulty.
        init_c:          Initial unconstrained guessing logit.
        init_d:          Initial legacy independent slipping logit, converted
                         to the ordered conditional-slip parameterization.
    """

    def __init__(
        self,
        num_skills: int,
        num_rubrics: int,
        qmatrix: Optional[torch.Tensor] = None,
        update_qmatrix: bool = False,
        init_a: float | List[float] | torch.Tensor = 1.0,
        init_b: float | List[float] | torch.Tensor = 0.0,
        init_c: float | List[float] | torch.Tensor = 0.1,
        init_d: float | List[float] | torch.Tensor = 0.1,
    ) -> None:
        super().__init__()
        self.num_skills = num_skills
        self.num_rubrics = num_rubrics

        # Loading vectors l  (num_rubrics, num_skills)
        if qmatrix is not None:
            assert qmatrix.shape == (num_rubrics, num_skills)
            loading = qmatrix
        else:
            # Default: uniform loading (unknown Q-matrix)
            loading = torch.ones(num_rubrics, num_skills)
        if update_qmatrix:
            # self.loading_mask = self.loading.clone().detach()  # fixed mask for training
            self.loading = nn.Parameter(
                loading / loading.sum(dim=1, keepdim=True).clamp_min(1e-12)
            )
        else:
            # A semantic criterion may intentionally have no assigned skills.
            # Preserve that zero-loading row instead of dividing it by zero.
            self.register_buffer(
                "loading", loading / loading.sum(dim=1, keepdim=True).clamp_min(1e-12)
            )
            self.loading.requires_grad = False

        # IRT parameters — shape (num_rubrics,)
        if isinstance(init_a, torch.Tensor):
            assert init_a.shape == (
                num_rubrics,
            ), "Shape of init_a tensor must match num_rubrics"
            self.a = nn.Parameter(_softplus_inverse(init_a))  # discrimination
        elif isinstance(init_a, list):
            assert (
                len(init_a) == num_rubrics
            ), "Length of init_a list must match num_rubrics"
            self.a = nn.Parameter(
                _softplus_inverse(torch.tensor(init_a, dtype=torch.float))
            )  # discrimination
        else:
            self.a = nn.Parameter(
                _softplus_inverse(torch.full((num_rubrics,), init_a))
            )  # discrimination

        if isinstance(init_b, torch.Tensor):
            assert init_b.shape == (
                num_rubrics,
            ), "Shape of init_b tensor must match num_rubrics"
            self.b = nn.Parameter(init_b)  # difficulty
        elif isinstance(init_b, list):
            assert (
                len(init_b) == num_rubrics
            ), "Length of init_b list must match num_rubrics"
            self.b = nn.Parameter(torch.tensor(init_b, dtype=torch.float))  # difficulty
        else:
            self.b = nn.Parameter(torch.full((num_rubrics,), init_b))  # difficulty
        if isinstance(init_c, torch.Tensor):
            assert init_c.shape == (
                num_rubrics,
            ), "Shape of init_c tensor must match num_rubrics"
            self.c = nn.Parameter(init_c)  # guessing
        elif isinstance(init_c, list):
            assert (
                len(init_c) == num_rubrics
            ), "Length of init_c list must match num_rubrics"
            self.c = nn.Parameter(torch.tensor(init_c, dtype=torch.float))  # guessing
        else:
            self.c = nn.Parameter(torch.full((num_rubrics,), init_c))  # guessing
        if isinstance(init_d, torch.Tensor):
            assert init_d.shape == (
                num_rubrics,
            ), "Shape of init_d tensor must match num_rubrics"
            self.d = nn.Parameter(init_d)  # slipping
        elif isinstance(init_d, list):
            assert (
                len(init_d) == num_rubrics
            ), "Length of init_d list must match num_rubrics"
            self.d = nn.Parameter(torch.tensor(init_d, dtype=torch.float))  # slipping
        else:
            self.d = nn.Parameter(torch.full((num_rubrics,), init_d))  # slipping

        # Older initializers provide independent guessing/slipping logits.
        # Convert the slipping storage so valid initial asymptotes are retained
        # exactly while invalid pairs are projected onto the ordered family.
        with torch.no_grad():
            self.d.copy_(migrate_independent_slip_logit(self.c, self.d))

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def state_dict(self, **kwargs) -> dict:
        return {
            "asymptote_parameterization_version": torch.tensor(
                ASYMPTOTE_PARAMETERIZATION_VERSION
            ),
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "d": self.d,
            "loading": self.loading,
        }

    def load_state_dict(self, d: dict, **kwargs) -> None:
        with torch.no_grad():
            self.a.copy_(d["a"])
            self.b.copy_(d["b"])
            self.c.copy_(d["c"])
            version = d.get("asymptote_parameterization_version")
            slipping = d["d"]
            if (
                version is None
                or int(version.item()) != ASYMPTOTE_PARAMETERIZATION_VERSION
            ):
                slipping = migrate_independent_slip_logit(self.c, slipping)
            self.d.copy_(slipping)
            self.loading.copy_(d["loading"])

    def prob_correct(
        self, skill_state: torch.Tensor, rubric_index: int
    ) -> torch.Tensor:
        """Return the rubric probability for one or more skill-state vectors."""
        states = skill_state.to(device=self.a.device, dtype=self.a.dtype)
        loading = self.loading
        if isinstance(loading, nn.Parameter):
            loading = torch.nn.functional.softmax(loading, dim=-1)
        loading = loading[rubric_index]
        projection = (states @ loading).clamp(EPS, 1.0 - EPS)
        discrimination = torch.nn.functional.softplus(self.a[rubric_index]) + EPS
        guessing, slipping = constrain_asymptotes(
            self.c[rubric_index], self.d[rubric_index]
        )
        phi = torch.sigmoid(
            discrimination * (torch.logit(projection) - self.b[rubric_index])
        )
        return (guessing * (1.0 - phi) + (1.0 - slipping) * phi).clamp(EPS, 1.0 - EPS)
