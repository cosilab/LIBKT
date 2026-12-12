"""
Expectation-Maximization training engine for LIBKT.

This module implements a Monte Carlo EM loop for latent binary skill states.
The E-step samples binary skill trajectories from an approximate posterior
using a sequential Monte Carlo (particle) sampler. The M-step then maximizes
the expected joint probability objective under those samples:

    E_s [ p(x | s, theta) * p(s | theta) ]

where p(x | s, theta) is the emission model and p(s | theta) is the prior
transition model.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict

import torch
from tqdm import tqdm

from ..config import ExperimentConfig
from ..llm import (
    AnswerLikelihoodScorer,
    BySkillAnswerLikelihoodScorer,
    BySkillAnswerLikelihoodScorerV2,
    VerboseAnswerLikelihoodScorer,
    VLLMClient,
)
from ..llm.usage import configure_token_usage_logging
from ..model.dbn import LIBKTModel
from .trainer import Trainer

logger = logging.getLogger(__name__)

EPS = 1e-6


def _sanitize_probs(x: torch.Tensor) -> torch.Tensor:
    """Force a tensor into a numerically safe open probability interval.

    ``EPS=1e-8`` is too small for float32 because ``1 - EPS`` rounds to 1.0,
    which can reintroduce exact boundary values and unstable gradients.
    """
    eps = float(max(EPS, torch.finfo(x.dtype).eps))
    return x.clamp(eps, 1.0 - eps)


class EMTrainerExact(Trainer):
    """Monte Carlo EM trainer for LIBKT."""

    def __init__(
        self,
        config: ExperimentConfig,
        model: LIBKTModel,
        output_dir: str | Path = "outputs",
    ) -> None:
        super().__init__(config, model, output_dir=output_dir)
        tc = config.training
        self.device = torch.device(tc.device)
        self.llm_client = None
        self.answer_llh_scorer = None
        self._answer_likelihood_skills: list[Any] = []
        self._rubric_skill_tuple_cache: tuple[tuple[int, ...], ...] | None = None

        if str(config.likelihood_llm.mode).lower() != "nonllm":
            c_llm = config.likelihood_llm
            llh_cache_dataset_name = AnswerLikelihoodScorer.dataset_name_from_path(
                config.data.data_path,
                fallback=config.exp_name or "dataset",
            )
            likelihood_mode = str(getattr(c_llm, "mode", "verbose")).lower()
            if likelihood_mode == "verbose":
                scorer_cls = VerboseAnswerLikelihoodScorer
            elif likelihood_mode == "byskill":
                scorer_cls = BySkillAnswerLikelihoodScorer
            elif likelihood_mode in {"byskillv2", "byskill_v2"}:
                scorer_cls = BySkillAnswerLikelihoodScorerV2
            else:
                scorer_cls = AnswerLikelihoodScorer

            if bool(getattr(c_llm, "cache_only", False)):
                logger.info(
                    "Using cached answer likelihoods only; skipping LLM startup."
                )
                self.answer_llh_scorer = scorer_cls(
                    config=c_llm,
                    dataset_name=llh_cache_dataset_name,
                )
                self.llm_client = self.answer_llh_scorer.client
                return

            if c_llm.llm_base_url:
                self.llm_client = VLLMClient(c_llm)
            else:
                from ..llm.vllm_offline_client import VLLMOfflineClient

                self.llm_client = VLLMOfflineClient(c_llm)

            configure_token_usage_logging(
                self.llm_client, self.output_dir, phase="likelihood"
            )
            self.llm_client.prepare_runner(mode="generate")
            self.answer_llh_scorer = scorer_cls(
                config=c_llm,
                client=self.llm_client,
                dataset_name=llh_cache_dataset_name,
            )

    def _close_answer_likelihood_components(self) -> None:
        """Close scorer cache and any vLLM resources owned by this trainer."""
        scorer = getattr(self, "answer_llh_scorer", None)
        if scorer is not None:
            if hasattr(scorer, "close"):
                scorer.close(close_client=False)
            elif hasattr(scorer, "close_cache"):
                scorer.close_cache()

        client = getattr(self, "llm_client", None)
        if client is not None:
            if hasattr(client, "close"):
                client.close()
            else:
                del client

        self.answer_llh_scorer = None
        self.llm_client = None

    def close(self) -> None:
        """Release answer-likelihood LLM resources owned by this trainer."""
        self._close_answer_likelihood_components()

    def __del__(self) -> None:
        if hasattr(self, "answer_llh_scorer") or hasattr(self, "llm_client"):
            self.close()

    # ------------------------------------------------------------------
    # Probability helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_probability_weights(logits: torch.Tensor, dim: int = 1) -> torch.Tensor:
        """Convert arbitrary logits to valid categorical probabilities.

        This guards against NaN/Inf logits and guarantees each row sums to 1
        so downstream sampling (multinomial/systematic resampling) is stable.
        """
        finite_logits = torch.nan_to_num(
            logits,
            nan=-1e30,
            neginf=-1e30,
            posinf=1e30,
        )
        probs = torch.softmax(
            finite_logits - finite_logits.max(dim=dim, keepdim=True).values,
            dim=dim,
        )
        probs = torch.nan_to_num(probs, nan=0.0, neginf=0.0, posinf=0.0)
        probs = probs.clamp_min(0.0)

        denom = probs.sum(dim=dim, keepdim=True)
        num_classes = probs.shape[dim]
        uniform = torch.full_like(probs, 1.0 / float(num_classes))
        return torch.where(denom > 0.0, probs / denom, uniform)

    @staticmethod
    def _bernoulli_log_prob(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        p = _sanitize_probs(p)
        return x * torch.log(p) + (1.0 - x) * torch.log(1.0 - p)

    @staticmethod
    def _response_time_mask(
        mask: torch.Tensor,
        length: torch.Tensor,
        T_max: int,
    ) -> torch.Tensor:
        """Return ``True`` for valid timesteps with at least one observed rubric."""
        valid_time = torch.arange(T_max, device=mask.device).unsqueeze(
            0
        ) < length.unsqueeze(1)
        has_response = (~mask[:, :T_max, :]).any(dim=2)
        return valid_time & has_response

    def build_optimizer(
        self,
        train_loader: torch.utils.data.DataLoader,
    ) -> torch.optim.Optimizer:
        """Build Adam with foreach kernels for many small transition tensors."""
        indices = getattr(train_loader.dataset, "indices", None)
        if indices is None:
            raise AttributeError(
                "train_loader.dataset must expose an 'indices' attribute."
            )

        parameters = list(self.model.get_emission_parameters()) + list(
            self.model.get_transition_parameters(indices)
        )
        return torch.optim.Adam(
            parameters,
            lr=self.config.training.learning_rate,
            foreach=True,
        )

    def _emission_log_likelihood(
        self,
        obs_t: torch.Tensor,
        observed: torch.Tensor,
        states_t: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        loading: torch.Tensor,
    ) -> torch.Tensor:
        """Return log p(x_t | s_t) for a batch of students and particles.

        Parameters
        ----------
        obs_t:
            Tensor of shape (B, R).
        observed:
            Bool tensor of shape (B, R), where True marks observed rubrics.
        states_t:
            Tensor of shape (B, M, N), where M is number of particles.
        """
        B, M, _ = states_t.shape
        if not bool(observed.any()):
            return torch.zeros((B, M), device=states_t.device)

        p_emit = self.model.mf_emission_probs(
            states_t,
            a,
            b,
            c,
            d,
            loading,
        )
        p_emit = _sanitize_probs(p_emit)

        y = obs_t.float().unsqueeze(1)  # (B, 1, R)
        observed_mask = observed.unsqueeze(1)  # (B, 1, R)
        log_prob = y * torch.log(p_emit) + (1.0 - y) * torch.log(1.0 - p_emit)
        log_prob = observed_mask * log_prob  # Zero out unobserved rubrics
        return log_prob.sum(dim=2)

    def _precompute_emission_log_likelihoods(
        self,
        observations: torch.Tensor,
        mask: torch.Tensor,
        length: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        loading: torch.Tensor,
    ) -> torch.Tensor:
        """Pre-compute log p(x_t | s_t^n=v) for all times, skills, states.

        The exact E-step treats one skill at a time and holds all other skills
        at their mean-field value of 0.5 when scoring emission evidence. The
        previous implementation recomputed those ``2 * N`` probe emissions for
        every time step and batch row. Here we compute the probe table once and
        score all observed rubric responses with matrix multiplication.
        """
        observations = observations.to(self.device)
        mask = mask.to(self.device)
        length = length.to(self.device)

        B = observations.shape[0]
        N = self.model.num_skills
        T_max = int(length.max().item())
        if T_max == 0:
            return torch.zeros((B, 0, 2, N), device=self.device)

        R = observations.shape[2]
        dtype = loading.dtype
        probes = torch.full((2, N, N), 0.5, device=self.device, dtype=dtype)
        diag = torch.arange(N, device=self.device)
        probes[0, diag, diag] = 0.0
        probes[1, diag, diag] = 1.0

        p_emit = self.model.mf_emission_probs(
            probes,
            a,
            b,
            c,
            d,
            loading,
        )
        p_emit = _sanitize_probs(p_emit)

        log_p = torch.log(p_emit).reshape(2 * N, R)
        log_not_p = torch.log1p(-p_emit).reshape(2 * N, R)

        obs = observations[:, :T_max, :].to(dtype=dtype)
        observed = (~mask[:, :T_max, :]).to(dtype=dtype)
        positive_counts = (obs * observed).reshape(B * T_max, R)
        negative_counts = ((1.0 - obs) * observed).reshape(B * T_max, R)

        log_likelihood = positive_counts @ log_p.T + negative_counts @ log_not_p.T
        return log_likelihood.reshape(B, T_max, 2, N)

    def _coerce_answer_event(
        self,
        event: dict[str, Any] | tuple[Any, str, list[Any]],
    ) -> tuple[Any, str, list[Any]] | None:
        """Coerce batch-supplied answer metadata into scorer inputs."""
        if isinstance(event, dict):
            question = event.get("question")
            answer_text = event.get("answer_text", "")
            rubric_scores = event.get("rubric_scores", [])
        else:
            if len(event) != 3:
                return None
            question, answer_text, rubric_scores = event

        if question is None:
            return None
        if isinstance(rubric_scores, torch.Tensor):
            rubric_scores = rubric_scores.detach().cpu().flatten().tolist()
        elif not isinstance(rubric_scores, (list, tuple)):
            rubric_scores = [rubric_scores]
        return question, str(answer_text), list(rubric_scores)

    def _batch_answer_events_at_time(
        self,
        batch: dict[str, Any],
        t: int,
        batch_size: int,
    ) -> list[list[tuple[Any, str, list[Any]]]]:
        """Return answer-scoring events for every batch row at time ``t``."""
        metadata = batch.get("metadata")
        if metadata is None:
            return [[] for _ in range(batch_size)]

        rows: list[list[tuple[Any, str, list[Any]]]] = []
        for b_idx in range(batch_size):
            if b_idx >= len(metadata):
                rows.append([])
                continue

            events = []
            per_student = metadata[b_idx]
            for event in per_student[t]:
                coerced = self._coerce_answer_event(event)
                if coerced is not None:
                    events.append(coerced)
            rows.append(events)
        return rows

    def _answer_log_likelihood(
        self,
        batch: dict,
        t: int,
        T_or_states: int | torch.Tensor,
        states_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return log p(answer_t | question_t, s_t) for each probe state."""
        if states_t is None:
            states_t = T_or_states

        scorer = self.answer_llh_scorer
        B, P, _ = states_t.shape
        out = torch.zeros((B, P), device=states_t.device, dtype=states_t.dtype)
        if scorer is None:
            return out

        events_by_row = self._batch_answer_events_at_time(batch, t, B)
        if not any(events_by_row):
            return out

        skills = self._answer_likelihood_skills

        questions: list[Any] = []
        answer_texts: list[str] = []
        skill_states: list[tuple[float, ...]] = []
        rubric_scores: list[list[Any]] = []
        destinations: list[tuple[int, int]] = []
        states_cpu = states_t.detach().cpu()

        for b_idx, events in enumerate(events_by_row):
            if not events:
                continue
            for p_idx in range(P):
                state_values = states_cpu[b_idx, p_idx].flatten().tolist()
                state = tuple(float(value) for value in state_values)
                for question, answer_text, scores in events:
                    questions.append(question)
                    answer_texts.append(answer_text)
                    skill_states.append(state)
                    rubric_scores.append(scores)
                    destinations.append((b_idx, p_idx))

        if not questions:
            return out

        likelihoods = scorer.likelihood(
            questions=questions,
            answer_texts=answer_texts,
            skills=skills,
            skill_states=skill_states,
            observed_rubric_scores=rubric_scores,
            batch_size=self.config.likelihood_llm.batch_size,
        )
        for (b_idx, p_idx), likelihood in zip(destinations, likelihoods):
            out[b_idx, p_idx] += float(likelihood.log_likelihood)

        return out

    def _precompute_answer_log_likelihoods(
        self,
        batch: dict,
        length: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Pre-compute LLM answer evidence with shape ``(B, T, 2, N)``."""
        observations = batch["observations"]
        B = observations.shape[0]
        N = self.model.num_skills
        T_max = int(length.max().item())
        out = torch.zeros((B, T_max, 2, N), device=self.device, dtype=dtype)
        if T_max == 0 or self.answer_llh_scorer is None:
            return out

        probe_rows = torch.full((2 * N, N), 0.5, device=self.device, dtype=dtype)
        for n in range(N):
            probe_rows[2 * n, n] = 0.0
            probe_rows[2 * n + 1, n] = 1.0
        probes = probe_rows.unsqueeze(0).expand(B, -1, -1)

        for t in range(T_max):
            answer_ll = self._answer_log_likelihood(batch, t, probes)
            active_t = (length > t).unsqueeze(1).to(device=self.device, dtype=dtype)
            answer_ll = answer_ll * active_t
            out[:, t, :, :] = answer_ll.reshape(B, N, 2).permute(0, 2, 1)

        return out

    @staticmethod
    def _binary_skill_states(
        num_skills: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        num_states = 1 << num_skills
        state_ids = torch.arange(num_states, device=device, dtype=torch.long)
        bit_ids = torch.arange(num_skills, device=device, dtype=torch.long)
        return ((state_ids.unsqueeze(1) >> bit_ids) & 1).to(dtype=dtype)

    @staticmethod
    def _binary_skill_state_range(
        start: int,
        end: int,
        num_skills: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return binary states for integer ids in ``[start, end)``."""
        state_ids = torch.arange(start, end, device=device, dtype=torch.long)
        bit_ids = torch.arange(num_skills, device=device, dtype=torch.long)
        return ((state_ids.unsqueeze(1) >> bit_ids) & 1).to(dtype=dtype)

    def _rubric_skill_tuples(self) -> tuple[tuple[int, ...], ...]:
        """Return structural Q-matrix skill ids for every rubric."""
        cached = self._rubric_skill_tuple_cache
        if cached is not None:
            return cached

        rubric_skill_mask = self.model.qmatrix.detach().cpu().abs() > EPS
        tuples = tuple(
            tuple(torch.nonzero(row, as_tuple=False).flatten().tolist())
            for row in rubric_skill_mask
        )
        self._rubric_skill_tuple_cache = tuples
        return tuples

    def _indexed_emission_probs(
        self,
        q_skills: torch.Tensor,
        rubric_indices: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        loading: torch.Tensor,
    ) -> torch.Tensor:
        """P(Y_r=1 | skills) for one rubric id per leading batch row.

        ``LIBKTModel.mf_emission_probs`` returns probabilities for all
        rubrics.  The exact M-step only needs the observed cells, so this helper
        evaluates the same 4PL formula for indexed rubric rows and avoids
        allocating a dense ``(..., total_rubrics)`` tensor.
        """
        rubric_indices = rubric_indices.to(device=q_skills.device, dtype=torch.long)
        loading_r = loading.index_select(0, rubric_indices).to(dtype=q_skills.dtype)
        projected = (q_skills * loading_r.unsqueeze(1)).sum(dim=-1)
        projected = torch.logit(_sanitize_probs(projected))

        a_r = a.index_select(0, rubric_indices).to(dtype=q_skills.dtype).unsqueeze(1)
        b_r = b.index_select(0, rubric_indices).to(dtype=q_skills.dtype).unsqueeze(1)
        c_r = c.index_select(0, rubric_indices).to(dtype=q_skills.dtype).unsqueeze(1)
        d_r = d.index_select(0, rubric_indices).to(dtype=q_skills.dtype).unsqueeze(1)

        phi = torch.sigmoid(a_r * (projected - b_r))
        probs = c_r * (1.0 - phi) + (1.0 - d_r) * phi
        return _sanitize_probs(probs)

    def _expected_emission_log_likelihood_all_states(
        self,
        observations: torch.Tensor,
        mask: torch.Tensor,
        gamma_probs: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        loading: torch.Tensor,
    ) -> torch.Tensor:
        """Compute E_q[log p(x_t | S_t)] over local rubric skill states.

        Emission log-likelihood is additive over observed rubric cells, so the
        exact expectation can be computed one rubric-local Q-matrix neighborhood
        at a time.  This avoids enumerating the union of every skill touched by
        a busy time step, which can be exponential in dozens of skills.
        """
        B, T_max, N = gamma_probs.shape
        if T_max == 0:
            return torch.zeros((B, 0), device=self.device, dtype=loading.dtype)

        dtype = loading.dtype
        gamma_probs = _sanitize_probs(gamma_probs.to(device=self.device, dtype=dtype))

        obs = observations[:, :T_max, :].to(device=self.device, dtype=dtype)
        observed_bool = (~mask[:, :T_max, :]).to(device=self.device)
        B_times_T = B * T_max
        flat_obs = obs.reshape(B_times_T, obs.shape[2])
        flat_observed_bool = observed_bool.reshape(B_times_T, obs.shape[2])
        flat_gamma = gamma_probs.reshape(B_times_T, N)

        observed_cells = torch.nonzero(
            flat_observed_bool.detach().cpu(),
            as_tuple=False,
        )
        if observed_cells.numel() == 0:
            return torch.zeros((B, T_max), device=self.device, dtype=dtype)

        rubric_skill_tuples = self._rubric_skill_tuples()
        cells_by_skill_set: dict[tuple[int, ...], tuple[list[int], list[int]]] = {}
        for row_idx, rubric_idx in observed_cells.tolist():
            skill_ids = rubric_skill_tuples[int(rubric_idx)]
            row_indices, rubric_indices = cells_by_skill_set.setdefault(
                skill_ids,
                ([], []),
            )
            row_indices.append(int(row_idx))
            rubric_indices.append(int(rubric_idx))

        max_elements = int(
            getattr(self.config.training, "em_emission_chunk_elements", 5_000_000)
        )

        emit_log = torch.zeros(B_times_T, device=self.device, dtype=dtype)
        for skill_ids, (row_indices, rubric_indices) in cells_by_skill_set.items():
            cell_rows_all = torch.tensor(
                row_indices,
                device=self.device,
                dtype=torch.long,
            )
            cell_rubrics_all = torch.tensor(
                rubric_indices,
                device=self.device,
                dtype=torch.long,
            )
            num_cells = cell_rows_all.numel()

            if len(skill_ids) == 0:
                group_gamma = flat_gamma[cell_rows_all]
                emit_probs = self._indexed_emission_probs(
                    group_gamma.unsqueeze(1),
                    cell_rubrics_all,
                    a,
                    b,
                    c,
                    d,
                    loading,
                ).squeeze(1)
                cell_obs = flat_obs[cell_rows_all, cell_rubrics_all]
                cell_log = cell_obs * torch.log(emit_probs) + (
                    1.0 - cell_obs
                ) * torch.log1p(-emit_probs)
                emit_log = emit_log.index_add(0, cell_rows_all, cell_log)
                continue

            active_skills = torch.tensor(
                skill_ids, device=self.device, dtype=torch.long
            )
            num_states = 1 << len(skill_ids)
            state_chunk_size = max(
                1,
                max_elements // max(1, N + len(skill_ids) + 8),
            )
            state_chunk_size = min(num_states, state_chunk_size)
            cell_chunk_size = max(
                1,
                max_elements // max(1, state_chunk_size * (N + 8)),
            )
            cell_chunk_size = min(num_cells, cell_chunk_size)

            for cell_start in range(0, num_cells, cell_chunk_size):
                cell_end = min(num_cells, cell_start + cell_chunk_size)
                cell_rows = cell_rows_all[cell_start:cell_end]
                cell_rubrics = cell_rubrics_all[cell_start:cell_end]
                cell_obs = flat_obs[cell_rows, cell_rubrics].unsqueeze(1)
                group_gamma = flat_gamma[cell_rows]
                group_gamma_active = group_gamma[:, active_skills]
                cell_log = torch.zeros(
                    cell_rows.numel(),
                    device=self.device,
                    dtype=dtype,
                )

                for state_start in range(0, num_states, state_chunk_size):
                    state_end = min(num_states, state_start + state_chunk_size)
                    state_chunk = self._binary_skill_state_range(
                        state_start,
                        state_end,
                        len(skill_ids),
                        self.device,
                        dtype,
                    )
                    num_chunk_states = state_chunk.shape[0]

                    skill_chunk = (
                        group_gamma.unsqueeze(1)
                        .expand(
                            cell_rows.numel(),
                            num_chunk_states,
                            N,
                        )
                        .clone()
                    )
                    skill_chunk[:, :, active_skills] = state_chunk.unsqueeze(0).expand(
                        cell_rows.numel(),
                        -1,
                        -1,
                    )

                    emit_probs = self._indexed_emission_probs(
                        skill_chunk,
                        cell_rubrics,
                        a,
                        b,
                        c,
                        d,
                        loading,
                    )

                    state_log_likelihood = cell_obs * torch.log(emit_probs) + (
                        1.0 - cell_obs
                    ) * torch.log1p(-emit_probs)
                    state_prob = (
                        state_chunk.unsqueeze(0) * group_gamma_active.unsqueeze(1)
                        + (1.0 - state_chunk).unsqueeze(0)
                        * (1.0 - group_gamma_active).unsqueeze(1)
                    ).prod(dim=2)
                    cell_log = cell_log + (state_prob * state_log_likelihood).sum(dim=1)

                emit_log = emit_log.index_add(0, cell_rows, cell_log)

        return emit_log.reshape(B, T_max)

    # ------------------------------------------------------------------
    # E-step sampler
    # ------------------------------------------------------------------

    def e_step(self, batch: dict) -> Dict[str, torch.Tensor]:
        """E-step via exact per-skill Forward-Backward algorithm.

        For each skill ``n`` independently, we maintain a 2-state HMM
        (``s_t^n ∈ {0, 1}``) and run the standard forward filtering pass
        to compute filtering distributions ``p(s_t^n = 1 | x_{1:t})``. Transition
        probabilities are computed under a mean-field approximation.

        We then perform a backward pass to compute smoothed posteriors and
        pairwise transition probabilities:

            gamma[t, n] = p(s_t^n = 1 | x_{1:T})
            xi[t, n] = p(s_{t-1}^n, s_t^n | x_{1:T})


        Parameters
        ----------
        batch:
            Dict containing ``index``, ``observations``, ``mask``, ``length``.

        Returns
        -------
        sampled_trajectories:
            List of B tensors, each of shape ``(K, T_i, N)``.
        """
        indices = batch["index"].to(self.device)
        observations = batch["observations"].to(self.device)
        mask = batch["mask"].to(self.device)
        length = batch["length"].to(self.device)

        with torch.no_grad():
            a, b, c, d, loading = self.model.get_emission_constrained()
            a = a.detach()
            b = b.detach()
            c = c.detach()
            d = d.detach()
            loading = loading.detach()

            priors, betas, etas, gammas = self.model.get_students_constrained(indices)
            priors = _sanitize_probs(priors.to(self.device).detach())  # (B, N)
            betas = _sanitize_probs(betas.to(self.device).detach())  # (B, N)
            etas = _sanitize_probs(etas.to(self.device).detach())  # (B, N)
            gammas = {
                n: _sanitize_probs(g.to(self.device).detach())
                for n, g in gammas.items()
            }

            B = observations.shape[0]
            N = self.model.num_skills
            T_max = int(length.max().item())

            if T_max == 0:
                empty_gamma = torch.zeros((B, 0, N), device=self.device)
                empty_xi = torch.zeros((B, 0, 2, 2, N), device=self.device)
                return {"gamma": empty_gamma, "xi": empty_xi}

            # ----------------------------------------------------------
            # Pre-compute per-time-step emission log-likelihoods for each
            # binary skill state.  Shape: (B, T_max, 2, N)
            # ----------------------------------------------------------
            emit_ll = self._precompute_emission_log_likelihoods(
                observations,
                mask,
                length,
                a,
                b,
                c,
                d,
                loading,
            )
            emit_ll = emit_ll + self._precompute_answer_log_likelihoods(
                batch,
                length,
                dtype=emit_ll.dtype,
            )

            # ----------------------------------------------------------
            # Forward pass – compute Alpha in log-space.
            # alpha[t, v, n] = log p(x_{1:t}, s_t^n = v)
            # ----------------------------------------------------------
            log_alpha = torch.full((B, T_max, 2, N), float("-inf"), device=self.device)
            log_trans = torch.zeros((B, T_max, 2, 2, N), device=self.device)

            log_prior_0 = torch.log(
                _sanitize_probs(torch.stack([1.0 - priors, priors], dim=1))
            )
            log_alpha[:, 0, :, :] = log_prior_0 + emit_ll[:, 0, :, :]

            mf_marginals = priors.clone()

            for t in range(1, T_max):
                for n in range(N):
                    beta_n = betas[:, n]
                    eta_n = etas[:, n]
                    prereqs = self.model.skill_graph.get(n, [])

                    if len(prereqs) == 0:
                        mf_prod_un = torch.ones(B, device=self.device)
                        mf_prod_le = torch.ones(B, device=self.device)
                    else:
                        gamma_n = gammas[n]
                        prereq_mf = mf_marginals[:, prereqs]
                        mf_prod_un = torch.prod(
                            prereq_mf + (1.0 - prereq_mf) * gamma_n, dim=1
                        )
                        mf_prod_le = torch.prod(
                            prereq_mf * gamma_n + (1.0 - prereq_mf), dim=1
                        )

                    p_learn = (beta_n * mf_prod_un).clamp(EPS, 1.0 - EPS)
                    p_forget = (eta_n * mf_prod_le).clamp(EPS, 1.0 - EPS)
                    p_retain = (1.0 - p_forget).clamp(EPS, 1.0 - EPS)
                    p_stay0 = (1.0 - p_learn).clamp(EPS, 1.0 - EPS)

                    log_trans[:, t, 0, 0, n] = torch.log(p_stay0)
                    log_trans[:, t, 0, 1, n] = torch.log(p_learn)
                    log_trans[:, t, 1, 0, n] = torch.log(p_forget)
                    log_trans[:, t, 1, 1, n] = torch.log(p_retain)

                    la_prev0 = log_alpha[:, t - 1, 0, n]
                    la_prev1 = log_alpha[:, t - 1, 1, n]

                    log_alpha_t_0 = (
                        torch.logaddexp(
                            la_prev0 + log_trans[:, t, 0, 0, n],
                            la_prev1 + log_trans[:, t, 1, 0, n],
                        )
                        + emit_ll[:, t, 0, n]
                    )

                    log_alpha_t_1 = (
                        torch.logaddexp(
                            la_prev0 + log_trans[:, t, 0, 1, n],
                            la_prev1 + log_trans[:, t, 1, 1, n],
                        )
                        + emit_ll[:, t, 1, n]
                    )

                    log_alpha[:, t, 0, n] = log_alpha_t_0
                    log_alpha[:, t, 1, n] = log_alpha_t_1

                log_norm = torch.logaddexp(log_alpha[:, t, 0, :], log_alpha[:, t, 1, :])
                mf_marginals = torch.exp(log_alpha[:, t, 1, :] - log_norm).clamp(
                    EPS, 1.0 - EPS
                )

            # ----------------------------------------------------------
            # Backward Pass - compute Beta in log-space
            # beta[t, v, n] = log p(x_{t+1:T} | s_t^n = v)
            # ----------------------------------------------------------
            log_beta = torch.zeros((B, T_max, 2, N), device=self.device)
            for t in range(T_max - 2, -1, -1):
                active_mask = length > t + 1
                if not bool(active_mask.any()):
                    continue

                for u in (0, 1):
                    term0 = (
                        log_trans[active_mask, t + 1, u, 0, :]
                        + emit_ll[active_mask, t + 1, 0, :]
                        + log_beta[active_mask, t + 1, 0, :]
                    )
                    term1 = (
                        log_trans[active_mask, t + 1, u, 1, :]
                        + emit_ll[active_mask, t + 1, 1, :]
                        + log_beta[active_mask, t + 1, 1, :]
                    )
                    log_beta[active_mask, t, u, :] = torch.logaddexp(term0, term1)

            # ----------------------------------------------------------
            # Compute Smoothed Posteriors (gamma and xi)
            # ----------------------------------------------------------
            log_gamma = log_alpha + log_beta
            log_norm_all = torch.logaddexp(log_gamma[:, :, 0, :], log_gamma[:, :, 1, :])
            gamma_probs = torch.exp(log_gamma[:, :, 1, :] - log_norm_all).clamp(
                EPS, 1.0 - EPS
            )

            log_xi = torch.zeros((B, T_max, 2, 2, N), device=self.device)
            for t in range(1, T_max):
                active_mask = length > t
                if not bool(active_mask.any()):
                    continue

                term00 = (
                    log_alpha[active_mask, t - 1, 0, :]
                    + log_trans[active_mask, t, 0, 0, :]
                    + emit_ll[active_mask, t, 0, :]
                    + log_beta[active_mask, t, 0, :]
                )
                term01 = (
                    log_alpha[active_mask, t - 1, 0, :]
                    + log_trans[active_mask, t, 0, 1, :]
                    + emit_ll[active_mask, t, 1, :]
                    + log_beta[active_mask, t, 1, :]
                )
                term10 = (
                    log_alpha[active_mask, t - 1, 1, :]
                    + log_trans[active_mask, t, 1, 0, :]
                    + emit_ll[active_mask, t, 0, :]
                    + log_beta[active_mask, t, 0, :]
                )
                term11 = (
                    log_alpha[active_mask, t - 1, 1, :]
                    + log_trans[active_mask, t, 1, 1, :]
                    + emit_ll[active_mask, t, 1, :]
                    + log_beta[active_mask, t, 1, :]
                )

                norm0 = torch.logaddexp(term00, term01)
                norm1 = torch.logaddexp(term10, term11)
                norm = torch.logaddexp(norm0, norm1)

                log_xi[active_mask, t, 0, 0, :] = term00 - norm
                log_xi[active_mask, t, 0, 1, :] = term01 - norm
                log_xi[active_mask, t, 1, 0, :] = term10 - norm
                log_xi[active_mask, t, 1, 1, :] = term11 - norm

            xi_probs = torch.exp(log_xi).clamp(EPS, 1.0 - EPS)

            return {"gamma": gamma_probs, "xi": xi_probs}

    # ------------------------------------------------------------------
    # M-step objective
    # ------------------------------------------------------------------

    def m_step(
        self,
        batch: dict,
        smoothed_posteriors: dict,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
    ) -> dict:
        """M-step: maximize expected joint log-likelihood analytically."""
        indices = batch["index"].to(self.device)
        observations = batch["observations"].to(self.device)
        mask = batch["mask"].to(self.device)
        length = batch["length"].to(self.device)

        gamma_probs = smoothed_posteriors["gamma"]  # (B, T, N)
        xi_probs = smoothed_posteriors["xi"]  # (B, T, 2, 2, N)

        B, T_max, N = gamma_probs.shape
        if T_max == 0:
            optimizer.zero_grad()
            return {"nll": 0.0}

        length = torch.clamp(length.to(torch.long), min=0, max=T_max)
        response_time = self._response_time_mask(mask, length, T_max)
        if not bool(response_time.any()):
            optimizer.zero_grad()
            return {"nll": 0.0}

        a, b, c, d, loading = self.model.get_emission_constrained()
        priors, betas, etas, gammas = self.model.get_students_constrained(indices)
        priors = _sanitize_probs(priors.to(self.device))
        betas = _sanitize_probs(betas.to(self.device))
        etas = _sanitize_probs(etas.to(self.device))
        gammas = {n: _sanitize_probs(g.to(self.device)) for n, g in gammas.items()}

        # 1. Prior log-likelihood
        prior_log = self._bernoulli_log_prob(gamma_probs[:, 0, :], priors)

        # 2. Emission log-likelihood
        emit_log = self._expected_emission_log_likelihood_all_states(
            observations,
            mask,
            gamma_probs,
            a,
            b,
            c,
            d,
            loading,
        )

        # 3. Transition log-likelihood
        trans_log = torch.zeros((B, T_max, N), device=self.device)
        if T_max > 1:
            for n in range(N):
                beta_n = betas[:, n].unsqueeze(1)  # (B, 1)
                eta_n = etas[:, n].unsqueeze(1)  # (B, 1)
                prereqs = self.model.skill_graph.get(n, [])

                if len(prereqs) == 0:
                    p_learn = beta_n.expand(B, T_max - 1)
                    p_retain = (1.0 - eta_n).expand(B, T_max - 1)
                else:
                    gamma_n = gammas[n].unsqueeze(1)  # (B, 1, K_n)
                    prereq_q = gamma_probs[:, : T_max - 1, prereqs]  # (B, T-1, K_n)
                    mf_prod_un = torch.prod(
                        prereq_q + (1.0 - prereq_q) * gamma_n, dim=2
                    )
                    mf_prod_le = torch.prod(
                        prereq_q * gamma_n + (1.0 - prereq_q), dim=2
                    )
                    p_learn = beta_n * mf_prod_un
                    p_retain = 1.0 - eta_n * mf_prod_le

                p_forget = 1.0 - p_retain
                p_stay0 = 1.0 - p_learn

                xi_n = xi_probs[:, 1:, :, :, n]  # (B, T-1, 2, 2)

                term_00 = xi_n[:, :, 0, 0] * torch.log(_sanitize_probs(p_stay0))
                term_01 = xi_n[:, :, 0, 1] * torch.log(_sanitize_probs(p_learn))
                term_10 = xi_n[:, :, 1, 0] * torch.log(_sanitize_probs(p_forget))
                term_11 = xi_n[:, :, 1, 1] * torch.log(_sanitize_probs(p_retain))

                trans_log[:, 1:, n] = term_00 + term_01 + term_10 + term_11

        total_log_joint = (
            (prior_log * response_time[:, 0].unsqueeze(1)).sum(dim=1)
            + (emit_log * response_time).sum(dim=1)
            + (trans_log * response_time.unsqueeze(2)).sum(dim=(1, 2))
        )

        expected_log_joint = total_log_joint.mean()
        nll = -expected_log_joint

        optimizer.zero_grad()
        if nll.requires_grad:
            nll.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        return {"nll": float(nll.item())}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        valid_loader: torch.utils.data.DataLoader | None = None,
        skills: list[Any] | None = None,
    ) -> list[dict]:
        """Run Monte Carlo EM training and return epoch history."""
        if skills is not None:
            self._answer_likelihood_skills = list(skills)

        tc = self.config.training
        optimizer = self.build_optimizer(train_loader)
        scheduler = self.build_lr_scheduler(
            optimizer,
            float(getattr(tc, "learning_rate_decay_gamma", 1.0)),
        )
        start_epoch = self.restore_training_state(optimizer, scheduler)
        resume_extra = (
            self._resume_payload.get("extra_state", {})
            if self._resume_payload is not None
            else {}
        )

        if start_epoch <= 1:
            self.history = []
        else:
            logger.info(
                "Resuming EM training at epoch %d/%d.",
                start_epoch,
                tc.num_epochs,
            )

        best_loss = float(resume_extra.get("best_loss", float("inf")))
        best_valid_metric = resume_extra.get("best_valid_metric")
        if best_valid_metric is not None:
            best_valid_metric = float(best_valid_metric)
        best_train_state = (
            resume_extra.get("best_train_state") or self.clone_model_state()
        )
        best_valid_state = (
            resume_extra.get("best_valid_state") or self.clone_model_state()
        )
        no_improvement_epochs = int(resume_extra.get("no_improvement_epochs", 0))
        used_validation_monitor = bool(
            resume_extra.get("used_validation_monitor", False)
        )

        validation_epoch = int(getattr(tc, "validation_epoch", 5))
        validation_patience = int(getattr(tc, "validation_patience", 15))
        validation_metric = str(getattr(tc, "validation_metric", "auc"))

        logger.info("Starting EM training for %d epochs.", tc.num_epochs)

        completed_epoch = start_epoch - 1
        if start_epoch > tc.num_epochs:
            logger.info(
                "Checkpoint already reached epoch %d; skipping training.",
                completed_epoch,
            )

        for epoch in range(start_epoch, tc.num_epochs + 1):
            t0 = time.time()
            optimizer.zero_grad()
            epoch_nll = 0.0
            num_batches = 0

            for batch in tqdm(train_loader, desc="Epoch %d" % epoch):
                smoothed_posteriors = self.e_step(batch)
                m_stats = self.m_step(batch, smoothed_posteriors, optimizer, scheduler)

                epoch_nll += m_stats["nll"]
                num_batches += 1

            avg_nll = epoch_nll / max(1, num_batches)
            elapsed = time.time() - t0

            epoch_entry = {
                "epoch": epoch,
                "train_nll": avg_nll,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "time": elapsed,
            }
            self.history.append(epoch_entry)

            if epoch % tc.log_every == 0 or epoch == 1:
                logger.info(
                    "[Epoch %d/%d] NLL: %.4f | time %.2fs",
                    epoch,
                    tc.num_epochs,
                    avg_nll,
                    elapsed,
                )

            train_improved = avg_nll < best_loss
            if train_improved:
                best_loss = avg_nll
                best_train_state = self.clone_model_state()

            if valid_loader is not None and epoch % validation_epoch == 0:
                from ..evaluation import build_evaluator

                snapshot = self.clone_model_state()
                try:
                    evaluator = build_evaluator(
                        self.config,
                        self.model,
                        output_dir=str(self.output_dir),
                    )
                    evaluator.setup(em_engine=self)
                    evaluator.evaluate(valid_loader)
                    valid_metrics = evaluator.metrics or {}
                finally:
                    self.restore_model_state(snapshot)

                valid_value = valid_metrics.get(validation_metric)
                if valid_value is None:
                    logger.warning(
                        "Validation metric '%s' not found in metrics=%s. "
                        "Skipping validation-based early stopping this epoch.",
                        validation_metric,
                        sorted(valid_metrics.keys()),
                    )
                else:
                    used_validation_monitor = True
                    epoch_entry["valid_metrics"] = valid_metrics
                    epoch_entry["valid_monitor_metric"] = validation_metric
                    epoch_entry["valid_monitor_value"] = float(valid_value)

                    if self.has_metric_improved(
                        validation_metric,
                        float(valid_value),
                        best_valid_metric,
                    ):
                        best_valid_metric = float(valid_value)
                        best_valid_state = self.clone_model_state()
                        no_improvement_epochs = 0
                    else:
                        no_improvement_epochs += 1

                    best_valid_for_log = (
                        float(best_valid_metric)
                        if best_valid_metric is not None
                        else float("nan")
                    )

                    logger.info(
                        "[Epoch %d/%d] valid %s: %.4f | best: %.4f | no-improve: %d/%d",
                        epoch,
                        tc.num_epochs,
                        validation_metric,
                        float(valid_value),
                        best_valid_for_log,
                        no_improvement_epochs,
                        validation_patience,
                    )

                    if (
                        validation_patience > 0
                        and no_improvement_epochs >= validation_patience
                    ):
                        logger.info(
                            "Validation early stopping triggered at epoch %d "
                            "(metric=%s did not improve for %d epochs).",
                            epoch,
                            validation_metric,
                            validation_patience,
                        )
                        completed_epoch = epoch
                        break

            if valid_loader is None:
                if train_improved:
                    no_improvement_epochs = 0
                else:
                    no_improvement_epochs += 1

                if tc.patience > 0 and no_improvement_epochs >= tc.patience:
                    logger.info(
                        "EM early stopping at epoch %d "
                        "(no train NLL improvement for %d epochs).",
                        epoch,
                        tc.patience,
                    )
                    completed_epoch = epoch
                    break

            checkpoint_extra = {
                "best_loss": best_loss,
                "best_valid_metric": best_valid_metric,
                "best_train_state": best_train_state,
                "best_valid_state": best_valid_state,
                "no_improvement_epochs": no_improvement_epochs,
                "used_validation_monitor": used_validation_monitor,
            }
            self.maybe_save_checkpoint(
                epoch,
                optimizer,
                scheduler,
                extra_state=checkpoint_extra,
            )
            completed_epoch = epoch

        if used_validation_monitor and best_valid_metric is not None:
            self.restore_model_state(best_valid_state)
            logger.info(
                "EM training complete. Restored best checkpoint by validation %s=%.4f.",
                validation_metric,
                best_valid_metric,
            )
        else:
            self.restore_model_state(best_train_state)
            logger.info("EM training complete. Restored best checkpoint by train NLL.")

        self.save_checkpoint(
            completed_epoch,
            optimizer,
            scheduler,
            filename="model_state.pt",
            extra_state={
                "best_loss": best_loss,
                "best_valid_metric": best_valid_metric,
                "best_train_state": best_train_state,
                "best_valid_state": best_valid_state,
                "no_improvement_epochs": no_improvement_epochs,
                "used_validation_monitor": used_validation_monitor,
            },
        )
        return self.history
