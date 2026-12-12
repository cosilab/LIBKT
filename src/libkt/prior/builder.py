"""
Prior distribution construction for model parameters (Step 2)
=============================================================

Constructs informative priors for the DBN parameters using LLM embeddings.
Default initialization values use the parameter storage conventions of the
model; embedding construction derives values from skill similarities:


1. Prior of β_n  ≈  σ( e_{S^n}^T · e_{S^n} )
   — the base learning rate is related to the "self-similarity" of the
   skill embedding.
2. Prior of η_n  ≈  σ( e_{S^n}^T · ē )   where ē is a context embedding
   — the base forgetting rate.
3. Prior of γ_{kn} ≈ σ( e_{S^k}^T · e_{S^n} )
   — prerequisite penalty is related to the similarity between skills.
4. a, b ~ Normal(0, 1);  c, d ~ Uniform(0, 0.5).
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, Optional, Union

import torch
import torch.nn.functional as F

from ..config import ExperimentConfig
from ..data.schema import Dataset

logger = logging.getLogger(__name__)


class PriorBuilder:
    """Compute prior distributions for DBN transition & emission parameters.

    Parameters:
        config:   Experiment configuration.
        dataset:  Parsed dataset.
    """

    def __init__(self, config: ExperimentConfig, dataset: Dataset) -> None:
        self.config = config
        self.dataset = dataset
        self.num_skills = dataset.num_skills
        self.num_students = dataset.num_students

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def build(
        self,
        skill_embeddings: Optional[torch.Tensor] = None,
        llm_client: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute priors for all model parameters.

        Supply precomputed skill embeddings or an LLM client that embeds the
        skill descriptions.

        Parameters:
            skill_embeddings:  Tensor of shape ``(N, d)`` — skill embeddings.
            llm_client:        An LLM client instance that can generate embeddings. Used if
                               ``skill_embeddings`` is ``None``.

        Returns:
            Dictionary with keys:

            * ``"prior"``, ``"beta"``, ``"eta"`` — per-skill initial values.
              Default construction returns ``(num_students, num_skills)``;
              embedding construction returns shared ``(num_skills,)`` values.
            * ``"gamma"`` — prerequisite values keyed by skill index.
            * ``"discrimination"``, ``"difficulty"``, ``"guessing"``, and
              ``"slipping"`` — per-rubric emission initializers.

        """

        if self.config.dbn.prior_construction_method == "default":
            logger.info("Using default uninformative priors (no embeddings).")
            return self._default_priors()

        if self.config.dbn.prior_construction_method != "embeddings":
            logger.warning(
                "Unknown prior construction method '%s'; "
                "falling back to default uninformative priors.",
                self.config.dbn.prior_construction_method,
            )
            return self._default_priors()

        if skill_embeddings is None:
            if llm_client is None:
                logger.warning(
                    "No embeddings or llm_client provided; "
                    "falling back to default uninformative priors."
                )
                return self._default_priors()

            llm_client.prepare_runner(mode="pooling")
            skill_embeddings = self._embed_skills(llm_client.embed)

        return self._compute_priors(skill_embeddings)

    # ------------------------------------------------------------------
    # Internal: compute priors from embeddings
    # ------------------------------------------------------------------

    def _compute_priors(self, skill_embs: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Derive priors from the skill embedding matrix.

        Parameters:
            skill_embs:  ``(N, d)`` skill embeddings.

        Returns:
            Parameter prior dictionary.
        """
        N = self.num_skills
        total_rubrics = sum(q.num_rubrics for q in self.dataset.questions)

        # Normalise embeddings for cosine-like operations
        e = F.normalize(skill_embs, dim=1)  # (N, d)

        # 1) β_n = σ( e_n^T · e_n )  =  σ(1)  ≈ 0.731
        #    In practice the self-dot-product of a normalised vector is 1,
        #    so we add a learnable bias by using the *un-normalised* version.
        self_sim = (skill_embs * skill_embs).sum(dim=1)  # (N,)
        beta_prior = torch.sigmoid(self_sim)

        # 2) η_n = σ( e_n^T · ē )  where ē = mean embedding
        mean_emb = skill_embs.mean(dim=0)  # (d,)
        eta_logit = skill_embs @ mean_emb  # (N,)
        eta_prior = torch.sigmoid(
            -eta_logit
        )  # negate so high similarity → low forgetting

        # 3) γ_{kn} = σ( e_k^T · e_n )
        sim_matrix = e @ e.T  # (N, N) cosine similarity
        gamma_prior: Dict[int, torch.Tensor] = {}
        for skill in self.dataset.skills:
            n = skill.id
            prereqs = skill.prerequisites
            if prereqs:
                sims = sim_matrix[prereqs, n]  # (K,)
                gamma_prior[n] = torch.sigmoid(sims)

        # 4) IRT parameters: a ~ R+, b ~ N(0,1);  c, d ~ Uniform(0, 0.5)
        a_prior = torch.rand(total_rubrics) * 3.0  # [0, 3]
        b_prior = torch.randn(total_rubrics)
        c_prior = torch.rand(total_rubrics) * 0.5  # [0, 0.5]
        d_prior = torch.rand(total_rubrics) * 0.5  # [0, 0.5]

        priors = {
            "prior": torch.zeros((N,)),  # default 0.5 after sigmoid
            "beta": beta_prior,
            "eta": eta_prior,
            "gamma": gamma_prior,
            "discrimination": a_prior,
            "difficulty": b_prior,
            "guessing": c_prior,
            "slipping": d_prior,
        }

        logger.info(
            "Priors computed from embeddings — " "β mean=%.3f, η mean=%.3f.",
            beta_prior.mean().item(),
            eta_prior.mean().item(),
        )
        return priors

    # ------------------------------------------------------------------
    # Default (uninformative) priors
    # ------------------------------------------------------------------

    def _default_priors(
        self,
    ) -> Dict[str, Union[torch.Tensor, Dict[int, torch.Tensor]]]:
        """Return uninformative default priors.

        Used when no LLM embeddings are available.
        """
        N = self.num_skills
        S = self.num_students
        R = sum(q.num_rubrics for q in self.dataset.questions)

        if self.config.dbn.transition.init_prior is not None:
            prior = torch.full((S, N), self.config.dbn.transition.init_prior)
        else:
            prior = torch.randn((S, N))

        if self.config.dbn.transition.init_beta is not None:
            beta = torch.full((S, N), self.config.dbn.transition.init_beta)
        else:
            beta = torch.randn((S, N))

        if self.config.dbn.transition.init_eta is not None:
            eta = torch.full((S, N), self.config.dbn.transition.init_eta)
        else:
            eta = torch.randn((S, N))

        gamma_prior: Dict[int, torch.Tensor] = {}
        for skill in self.dataset.skills:
            if skill.prerequisites:
                if self.config.dbn.transition.init_gamma is not None:
                    gamma_prior[skill.id] = torch.full(
                        (len(skill.prerequisites),),
                        self.config.dbn.transition.init_gamma,
                    )
                else:
                    gamma_prior[skill.id] = torch.randn((S, len(skill.prerequisites)))

        if self.config.dbn.emission.init_discrimination is not None:
            discrimination = torch.full(
                (R,), self.config.dbn.emission.init_discrimination
            )
        else:
            discrimination = torch.ones((R,))

        if self.config.dbn.emission.init_difficulty is not None:
            difficulty = torch.full((R,), self.config.dbn.emission.init_difficulty)
        else:
            difficulty = torch.randn((R,))

        if self.config.dbn.emission.init_guessing is not None:
            guessing = torch.full((R,), self.config.dbn.emission.init_guessing)
        else:
            guessing = torch.full((R,), -2.0)

        if self.config.dbn.emission.init_slipping is not None:
            slipping = torch.full((R,), self.config.dbn.emission.init_slipping)
        else:
            slipping = torch.full((R,), -2.0)

        return {
            "prior": prior,
            "beta": beta,
            "eta": eta,
            "gamma": gamma_prior,
            "discrimination": discrimination,
            "difficulty": difficulty,
            "guessing": guessing,
            "slipping": slipping,
        }

    # ------------------------------------------------------------------
    # Embedding helper
    # ------------------------------------------------------------------

    def _embed_skills(
        self, embedding_fn: Callable[[str], torch.Tensor]
    ) -> torch.Tensor:
        """Embed all skill descriptions using the provided function.

        Returns:
            ``(N, d)`` tensor.
        """
        embs = []
        for skill in self.dataset.skills:
            text = f"Skill: {skill.name}. {skill.description}"
            embs.append(embedding_fn(text))
        return torch.stack(embs, dim=0)
