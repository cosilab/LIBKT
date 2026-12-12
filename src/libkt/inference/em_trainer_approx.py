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
from typing import Any, Dict, Iterable, List

import torch
from tqdm import tqdm

from ..config import ExperimentConfig
from ..llm import (
    AnswerLikelihoodScorer,
    BySkillAnswerLikelihoodScorer,
    BySkillAnswerLikelihoodScorerV2,
    LLMSFTFinetuner,
    VerboseAnswerLikelihoodScorer,
    VLLMClient,
)
from ..llm.usage import configure_token_usage_logging
from ..model.dbn import LIBKTModel, normalize_qmatrix_update_mode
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


class EMTrainerApprox(Trainer):
    """Monte Carlo EM trainer for LIBKT."""

    def __init__(
        self,
        config: ExperimentConfig,
        model: LIBKTModel,
        output_dir: str | Path = "outputs",
        num_particles: int | None = None,
        resample_threshold: float | None = None,
    ) -> None:
        super().__init__(config, model, output_dir=output_dir)
        tc = config.training

        self.device = torch.device(tc.device)
        if "-forward" in tc.method.lower():
            self.forward_only = True
        else:
            self.forward_only = False
        self.num_particles = (
            int(num_particles)
            if num_particles is not None
            else int(getattr(tc, "em_num_particles", 96))
        )
        self.resample_threshold = (
            float(resample_threshold)
            if resample_threshold is not None
            else float(getattr(tc, "em_resample_threshold", 0.5))
        )
        self._prerequisite_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.llm_client = None
        self.answer_llh_scorer = None
        self.llm_finetuner: LLMSFTFinetuner | None = None
        self._active_lora_epoch: int | None = None
        self._answer_likelihood_skills: list[Any] = []
        self._llh_cache_dataset_name = AnswerLikelihoodScorer.dataset_name_from_path(
            config.data.data_path,
            fallback=config.exp_name or "dataset",
        )
        self._llm_finetuning_enabled = self._validate_llm_finetuning_config()
        if self._llm_finetuning_enabled:
            self.llm_finetuner = LLMSFTFinetuner(
                config=config.likelihood_llm,
                output_dir=self.output_dir,
            )

        if str(config.likelihood_llm.mode).lower() != "nonllm":
            self._initialize_answer_likelihood_components()

    # ------------------------------------------------------------------
    # LLM lifecycle and finetuning helpers
    # ------------------------------------------------------------------

    def _epoch_cache_dir(self, epoch: int) -> Path:
        """Return the per-epoch cache directory for finetuning runs."""
        return self.output_dir / "cache" / f"epoch_{int(epoch):04d}"

    def _validate_llm_finetuning_config(self) -> bool:
        """Validate whether this EM trainer may finetune the likelihood LLM."""
        c_llm = self.config.likelihood_llm
        if not bool(getattr(c_llm, "finetune", False)):
            return False

        if str(getattr(c_llm, "mode", "nonllm")).lower() not in [
            "genprob",
            "byskill",
            "byskillv2",
        ]:
            raise ValueError(
                "likelihood_llm.finetune is only supported when "
                "likelihood_llm.mode == 'genprob' | 'byskill' | 'byskillv2'."
            )
        if not c_llm.model_name:
            raise ValueError(
                "likelihood_llm.finetune requires likelihood_llm.model_name."
            )
        if int(getattr(c_llm, "finetune_frequency", 1)) < 1:
            raise ValueError("likelihood_llm.finetune_frequency must be >= 1.")
        return True

    def _should_run_llm_finetuning_epoch(self, epoch: int, total_epochs: int) -> bool:
        """Return whether the current EM epoch should trigger LLM finetuning."""
        if not self._llm_finetuning_enabled or epoch == total_epochs:
            return False
        frequency = int(getattr(self.config.likelihood_llm, "finetune_frequency", 1))
        if frequency < 1:
            raise ValueError("likelihood_llm.finetune_frequency must be >= 1.")
        return int(epoch) % frequency == 0

    def _initialize_answer_likelihood_components(
        self,
        cache_dir: str | Path | None = None,
    ) -> None:
        """Create a likelihood client/scorer for the current LLM config.

        Parameters
        ----------
        cache_dir:
            Override for the SQLite continuation-cache root directory.
            When *None* the scorer uses its default (``"cache"``).
        """
        c_llm = self.config.likelihood_llm
        if str(c_llm.mode).lower() == "nonllm":
            return

        likelihood_mode = str(getattr(c_llm, "mode", "verbose")).lower()
        if likelihood_mode == "verbose":
            scorer_cls = VerboseAnswerLikelihoodScorer
        elif likelihood_mode == "byskill":
            scorer_cls = BySkillAnswerLikelihoodScorer
        elif likelihood_mode in {"byskillv2", "byskill_v2"}:
            scorer_cls = BySkillAnswerLikelihoodScorerV2
        else:
            scorer_cls = AnswerLikelihoodScorer

        scorer_kwargs: dict[str, Any] = {
            "config": c_llm,
            "dataset_name": self._llh_cache_dataset_name,
        }
        if cache_dir is not None:
            scorer_kwargs["cache_dir"] = cache_dir

        if bool(getattr(c_llm, "cache_only", False)):
            logger.info("Using cached answer likelihoods only; skipping LLM startup.")
            self.answer_llh_scorer = scorer_cls(**scorer_kwargs)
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
        scorer_kwargs["client"] = self.llm_client
        self.answer_llh_scorer = scorer_cls(**scorer_kwargs)

    def _close_answer_likelihood_components(self) -> None:
        """Close scorer cache and any vLLM process owned by this trainer."""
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

    def _set_active_lora_adapter(
        self,
        adapter_path: str | Path | None,
        model_name: str | None,
    ) -> None:
        """Update runtime config for the currently served LoRA adapter."""
        c_llm = self.config.likelihood_llm
        c_llm.active_lora_adapter_path = str(adapter_path) if adapter_path else None
        if adapter_path and not model_name:
            model_name = f"libkt_lora_{Path(adapter_path).name}"
        c_llm.active_lora_model_name = str(model_name) if model_name else None

    def _llm_adapter_extra_state(self) -> dict[str, str | int | None]:
        """Return checkpointable state for the active LoRA adapter."""
        c_llm = self.config.likelihood_llm
        return {
            "active_lora_adapter_path": getattr(
                c_llm,
                "active_lora_adapter_path",
                None,
            ),
            "active_lora_model_name": getattr(c_llm, "active_lora_model_name", None),
            "active_lora_epoch": self._active_lora_epoch,
        }

    def _with_llm_adapter_state(self, extra_state: dict[str, Any]) -> dict[str, Any]:
        """Attach active adapter state to a checkpoint extra-state payload."""
        merged = dict(extra_state)
        merged.update(self._llm_adapter_extra_state())
        return merged

    def _restore_active_lora_state(
        self,
        extra_state: dict[str, Any],
        cache_dir: str | Path | None = None,
    ) -> None:
        """Restore and serve an active LoRA adapter from checkpoint metadata.

        Parameters
        ----------
        cache_dir:
            Override for the continuation-cache root passed through to
            :meth:`_initialize_answer_likelihood_components`.
        """
        adapter_path = extra_state.get("active_lora_adapter_path")
        model_name = extra_state.get("active_lora_model_name")
        if not adapter_path:
            self._active_lora_epoch = None
            return

        active_lora_epoch = extra_state.get("active_lora_epoch")
        self._active_lora_epoch = (
            int(active_lora_epoch) if active_lora_epoch is not None else None
        )

        adapter = Path(str(adapter_path))
        if not adapter.exists():
            raise FileNotFoundError(
                f"Checkpoint references missing LoRA adapter: {adapter}"
            )

        self._set_active_lora_adapter(adapter, str(model_name) if model_name else None)
        if str(self.config.likelihood_llm.mode).lower() != "nonllm":
            self._close_answer_likelihood_components()
            self._initialize_answer_likelihood_components(cache_dir=cache_dir)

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
        if hasattr(self.model, "observation_probabilities"):
            p_emit = self.model.observation_probabilities(p_emit)
        p_emit = _sanitize_probs(p_emit)

        y = obs_t.float().unsqueeze(1)  # (B, 1, R)
        observed_mask = observed.unsqueeze(1)  # (B, 1, R)
        log_prob = y * torch.log(p_emit) + (1.0 - y) * torch.log(1.0 - p_emit)
        log_prob = observed_mask * log_prob  # Zero out unobserved rubrics
        return log_prob.sum(dim=2)

    def _coerce_answer_event(
        self,
        event: dict[str, Any] | tuple[Any, str, list[Any]],
    ) -> tuple[Any, str, list[Any]] | None:
        """Coerce batch-supplied answer metadata into scorer inputs."""
        if isinstance(event, dict):
            question = event["question"]
            answer_text = event["answer_text"]
            rubric_scores = event["rubric_scores"]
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
        T: int,
        states_t: torch.Tensor,
    ) -> torch.Tensor:
        """Return log p(answer_t | question_t, s_t) for each particle."""
        scorer = self.answer_llh_scorer
        B, P, _ = states_t.shape
        out = torch.zeros((B, P), device=states_t.device, dtype=states_t.dtype)
        if scorer is None:
            return out

        events_by_row = self._batch_answer_events_at_time(batch, t, B)
        if not any(events_by_row):
            return out

        assert (
            self._answer_likelihood_skills is not None
        ), "Skills must be set to score answer likelihoods."
        skills = self._answer_likelihood_skills

        questions: list[Any] = []
        answer_texts: list[str] = []
        skill_states: list[tuple[int, ...]] = []
        rubric_scores: list[list[Any]] = []
        destinations: list[tuple[int, int]] = []
        states_cpu = states_t.detach().cpu()

        for b_idx, events in enumerate(events_by_row):
            if not events:
                continue
            for p_idx in range(P):
                state = tuple(
                    int(round(float(value)))
                    for value in states_cpu[b_idx, p_idx].flatten().tolist()
                )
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
            desc=f"T={t}/{T}",
        )
        for (b_idx, p_idx), likelihood in zip(destinations, likelihoods):
            out[b_idx, p_idx] += likelihood.log_likelihood

        return out

    # ------------------------------------------------------------------
    # E-step sampler
    # ------------------------------------------------------------------

    @staticmethod
    def _systematic_resample(weights: torch.Tensor) -> torch.Tensor:
        """Systematic resampling indices for batched particle filtering."""
        num_particles = weights.shape[1]
        positions = (
            torch.arange(
                num_particles, device=weights.device, dtype=weights.dtype
            ).unsqueeze(0)
            + torch.rand(
                weights.shape[0],
                1,
                device=weights.device,
                dtype=weights.dtype,
            )
        ) / float(num_particles)
        cdf = torch.cumsum(weights, dim=1)

        # Equivalent to per-row searchsorted(cdf[b], positions[b]), but batched.
        idx = torch.sum(cdf.unsqueeze(1) < positions.unsqueeze(2), dim=2)
        return idx.clamp(max=num_particles - 1).to(torch.long)

    def _sample_smoothed_trajectories_ffbs(
        self,
        state_history: List[torch.Tensor],
        weight_history: List[torch.Tensor],
        length: torch.Tensor,
        beta: torch.Tensor,
        eta: torch.Tensor,
        gamma: Dict[int, torch.Tensor],
        num_samples: int,
        learning_time_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample smoothed trajectories with FFBS from cached filter states.

        Returns the sampled trajectories and their E-step posterior log
        probabilities under the FFBS proposal. When ``learning_time_mask`` is
        provided, an unknown-to-known transition into a masked timestep is
        impossible; known-to-unknown forgetting remains possible.
        """
        T_max = len(state_history)
        sample_count = max(int(num_samples), 0)
        if T_max == 0 or sample_count == 0:
            samples = torch.zeros(
                (length.shape[0], sample_count, T_max, self.model.num_skills),
                device=self.device,
            )
            log_prob = torch.zeros(
                (length.shape[0], sample_count),
                device=self.device,
                dtype=samples.dtype,
            )
            return samples, log_prob

        tiny = torch.finfo(weight_history[0].dtype).tiny
        B, num_particles, num_skills = state_history[0].shape
        dtype = state_history[0].dtype
        lengths = torch.clamp(length.to(torch.long), min=0, max=T_max)
        smoothed = torch.zeros(
            (B, sample_count, T_max, num_skills),
            device=self.device,
            dtype=dtype,
        )
        log_prob = torch.zeros(
            (B, sample_count),
            device=self.device,
            dtype=dtype,
        )

        for final_t in torch.unique(lengths[lengths > 0]):
            t = int(final_t.item()) - 1
            last_step = lengths == (t + 1)
            if not bool(last_step.any()):
                continue

            final_states = state_history[t][last_step]
            final_weights = weight_history[t][last_step]
            final_idx = torch.multinomial(
                final_weights,
                num_samples=sample_count,
                replacement=True,
            )
            smoothed[last_step, :, t, :] = torch.gather(
                final_states,
                dim=1,
                index=final_idx.unsqueeze(-1).expand(-1, -1, num_skills),
            )
            log_prob[last_step, :] = torch.log(
                torch.gather(final_weights.clamp_min(tiny), dim=1, index=final_idx)
            )

        for t in range(T_max - 2, -1, -1):
            active = lengths > (t + 1)
            if not bool(active.any()):
                continue

            states_t = state_history[t][active]  # (B_t, P, N)
            future_t = smoothed[active, :, t + 1, :]  # (B_t, K, N)
            beta_t = beta[active]
            eta_t = eta[active]
            gamma_t = {n: g[active] for n, g in gamma.items()}

            # The transition probabilities depend only on each filtered
            # particle at time t, not on which smoothed sample at t + 1 is
            # being conditioned on. Compute them once per particle, then score
            # all future samples with a batched dot product in log space.
            p_next = self._transition_probabilities(
                states_t,
                beta_t,
                eta_t,
                gamma_t,
            )
            p_next = _sanitize_probs(p_next)

            log_p_next = torch.log(p_next)
            log_not_next = torch.log1p(-p_next)
            log_odds = log_p_next - log_not_next
            log_trans = torch.bmm(
                future_t,
                log_odds.transpose(1, 2),
            ) + log_not_next.sum(dim=2).unsqueeze(1)

            if learning_time_mask is not None:
                learning_allowed = learning_time_mask[active, t + 1].to(
                    device=states_t.device,
                    dtype=torch.bool,
                )
                # (B_t, K, P): each entry counts skills that would have to
                # change from unknown in a filtered particle to known in the
                # proposed future sample. Such paths are impossible without a
                # response, while 1 -> 0 paths remain governed by forgetting.
                learned_skill_count = torch.bmm(
                    future_t,
                    (1.0 - states_t).transpose(1, 2),
                )
                forbidden_learning = learned_skill_count.gt(0)
                log_trans = log_trans.masked_fill(
                    (~learning_allowed).view(-1, 1, 1) & forbidden_learning,
                    float("-inf"),
                )

            log_forward = torch.log(weight_history[t][active].clamp_min(tiny))
            backward_logits = (log_forward.unsqueeze(1) + log_trans).reshape(
                -1,
                num_particles,
            )
            backward_weights = self._safe_probability_weights(
                backward_logits,
                dim=1,
            )
            prev_idx_flat = torch.multinomial(
                backward_weights,
                num_samples=1,
                replacement=True,
            )
            prev_idx = prev_idx_flat.reshape(states_t.shape[0], sample_count)
            step_log_prob = torch.log(
                torch.gather(
                    backward_weights.clamp_min(tiny),
                    dim=1,
                    index=prev_idx_flat,
                ).reshape(states_t.shape[0], sample_count)
            )
            log_prob[active, :] = log_prob[active, :] + step_log_prob

            smoothed[active, :, t, :] = torch.gather(
                states_t,
                dim=1,
                index=prev_idx.unsqueeze(-1).expand(-1, -1, num_skills),
            )

        return smoothed, log_prob

    def _forward_filter_log_probs(
        self,
        weight_history: list[torch.Tensor],
        length: torch.Tensor,
    ) -> torch.Tensor:
        """Return final filtering log probabilities for forward-only samples."""
        if not weight_history:
            return torch.zeros(
                (length.shape[0], 0),
                device=self.device,
            )

        T_max = len(weight_history)
        B, num_particles = weight_history[0].shape
        tiny = torch.finfo(weight_history[0].dtype).tiny
        lengths = torch.clamp(length.to(torch.long), min=0, max=T_max)
        log_prob = torch.zeros(
            (B, num_particles),
            device=weight_history[0].device,
            dtype=weight_history[0].dtype,
        )

        for final_t in torch.unique(lengths[lengths > 0]):
            t = int(final_t.item()) - 1
            last_step = lengths == (t + 1)
            log_prob[last_step, :] = torch.log(
                weight_history[t][last_step].clamp_min(tiny)
            )

        return log_prob

    def _e_step_packed(
        self,
        batch: dict,
        return_log_probs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return padded E-step samples, optionally with posterior log scores."""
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
            priors = _sanitize_probs(priors.to(self.device).detach())
            betas = _sanitize_probs(betas.to(self.device).detach())
            etas = _sanitize_probs(etas.to(self.device).detach())
            gammas = {
                n: _sanitize_probs(g.to(self.device).detach())
                for n, g in gammas.items()
            }

            B = observations.shape[0]
            P = self.num_particles
            N = self.model.num_skills
            T_max = int(length.max().item())

            if T_max == 0:
                K = P if self.forward_only else self.num_particles
                samples = torch.zeros((B, K, 0, N), device=self.device)
                if return_log_probs:
                    return samples, torch.zeros((B, K), device=self.device)
                return samples

            state_history: List[torch.Tensor] = []
            weight_history: List[torch.Tensor] = []

            s_t = torch.bernoulli(priors.unsqueeze(1).expand(-1, P, -1))

            log_joint = self._emission_log_likelihood(
                observations[:, 0, :],
                ~mask[:, 0, :],
                s_t,
                a,
                b,
                c,
                d,
                loading,
            )
            log_joint = log_joint + self._answer_log_likelihood(batch, 0, T_max, s_t)
            log_joint = log_joint * (length > 0).unsqueeze(1).to(log_joint.dtype)

            for t in range(1, T_max):
                active_t = length > t

                w = self._safe_probability_weights(log_joint, dim=1)
                state_history.append(s_t.clone())
                weight_history.append(w)

                ess = 1.0 / torch.sum(w * w, dim=1)
                do_resample = active_t & (ess < self.resample_threshold * float(P))

                if bool(do_resample.any()):
                    ancestors = self._systematic_resample(w)
                    resampled_states = torch.gather(
                        s_t,
                        dim=1,
                        index=ancestors.unsqueeze(-1).expand(-1, -1, N),
                    )
                    s_t[do_resample, :, :] = resampled_states[do_resample]
                    log_joint[do_resample, :] = 0.0

                s_prev = s_t
                p_next = self._transition_probabilities(
                    s_prev,
                    betas,
                    etas,
                    gammas,
                )
                p_next = _sanitize_probs(p_next)
                s_t = torch.bernoulli(p_next)

                emission_ll = self._emission_log_likelihood(
                    observations[:, t, :],
                    ~mask[:, t, :],
                    s_t,
                    a,
                    b,
                    c,
                    d,
                    loading,
                )
                answer_ll = self._answer_log_likelihood(batch, t, T_max, s_t)
                time_mask = active_t.unsqueeze(1).to(log_joint.dtype)
                log_joint = log_joint + (emission_ll + answer_ll) * time_mask

            state_history.append(s_t.clone())
            weight_history.append(self._safe_probability_weights(log_joint, dim=1))

            if self.forward_only:
                samples = torch.stack(state_history, dim=2)  # (B, P, T, N)
                log_probs = self._forward_filter_log_probs(weight_history, length)
            else:
                samples, log_probs = self._sample_smoothed_trajectories_ffbs(
                    state_history=state_history,
                    weight_history=weight_history,
                    length=length,
                    beta=betas,
                    eta=etas,
                    gamma=gammas,
                    num_samples=self.num_particles,
                )

            if return_log_probs:
                return samples, log_probs
            return samples

    def e_step(self, batch: dict) -> List[torch.Tensor]:
        """E-step: sample variable-length latent trajectories via FFBS."""
        samples = self._e_step_packed(batch)
        T_max = samples.shape[2]
        lengths = (
            torch.clamp(batch["length"].to(torch.long), min=0, max=T_max).cpu().tolist()
        )
        return [
            samples[b_idx, :, :L, :].contiguous() for b_idx, L in enumerate(lengths)
        ]

    # ------------------------------------------------------------------
    # M-step objective
    # ------------------------------------------------------------------

    def _pack_sampled_trajectories(
        self,
        sampled_trajectories: List[torch.Tensor] | torch.Tensor,
    ) -> torch.Tensor:
        """Pack variable-length sampled trajectories into a padded batch tensor.

        Returns
        -------
        torch.Tensor
            Tensor of shape (B, K, T_max, N).
        """
        if isinstance(sampled_trajectories, torch.Tensor):
            return sampled_trajectories.to(self.device).contiguous()

        if len(sampled_trajectories) == 0:
            return torch.zeros(
                (0, 0, 0, self.model.num_skills),
                device=self.device,
            )

        # Convert each sample from (K, T_i, N) to (T_i, K, N), then pad on T.
        time_major = [
            sample.to(self.device).permute(1, 0, 2) for sample in sampled_trajectories
        ]
        padded = torch.nn.utils.rnn.pad_sequence(time_major, batch_first=True)

        # Back to (B, K, T_max, N).
        return padded.permute(0, 2, 1, 3).contiguous()

    def _prerequisite_index_mask(
        self,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return padded prerequisite indices and a validity mask."""
        key = str(device)
        cached = self._prerequisite_cache.get(key)
        if cached is not None:
            return cached

        num_skills = self.model.num_skills
        prereq_lists = [self.model.skill_graph.get(n, []) for n in range(num_skills)]
        max_prereqs = max((len(prereqs) for prereqs in prereq_lists), default=0)

        index = torch.zeros((num_skills, max_prereqs), device=device, dtype=torch.long)
        mask = torch.zeros((num_skills, max_prereqs), device=device, dtype=torch.bool)
        for n, prereqs in enumerate(prereq_lists):
            if len(prereqs) == 0:
                continue
            width = len(prereqs)
            index[n, :width] = torch.tensor(prereqs, device=device, dtype=torch.long)
            mask[n, :width] = True

        self._prerequisite_cache[key] = (index, mask)
        return index, mask

    def _padded_gamma(
        self,
        gamma: Dict[int, torch.Tensor],
        num_skills: int,
        max_prereqs: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Pack prerequisite penalties into shape (B, N, D)."""
        batch_size = next(iter(gamma.values())).shape[0] if gamma else 0
        if batch_size == 0:
            return torch.empty((0, num_skills, max_prereqs), device=device, dtype=dtype)

        rows = []
        for n in range(num_skills):
            values = torch.ones((batch_size, max_prereqs), device=device, dtype=dtype)
            gamma_n = gamma.get(n)
            if gamma_n is not None and gamma_n.numel() > 0:
                width = gamma_n.shape[1]
                values[:, :width] = gamma_n.to(device=device, dtype=dtype)
            rows.append(values)
        return torch.stack(rows, dim=1)

    def _transition_probabilities(
        self,
        s_prev: torch.Tensor,
        beta: torch.Tensor,
        eta: torch.Tensor,
        gamma: Dict[int, torch.Tensor],
    ) -> torch.Tensor:
        """Compute transition probabilities for a batched skill state tensor.

        Parameters
        ----------
        s_prev:
            Tensor of shape (B, K, N) or (B, K, T, N), binary values.
        beta, eta:
            Tensors of shape (B, N).
        gamma:
            Dict n -> tensor(B, K_n) for prerequisite penalties.
        """
        if s_prev.ndim < 3:
            raise ValueError("s_prev must have shape (B, ..., N).")

        device = s_prev.device
        dtype = s_prev.dtype
        batch_size = s_prev.shape[0]
        sample_shape = s_prev.shape[1:-1]
        num_skills = s_prev.shape[-1]

        prereq_index, _ = self._prerequisite_index_mask(device)
        max_prereqs = prereq_index.shape[1]
        beta_b = beta.to(device=device, dtype=dtype).view(
            batch_size, *([1] * len(sample_shape)), num_skills
        )
        eta_b = eta.to(device=device, dtype=dtype).view(
            batch_size, *([1] * len(sample_shape)), num_skills
        )

        gamma_b: torch.Tensor | None = None
        gamma_gap_b: torch.Tensor | None = None
        if max_prereqs > 0:
            gamma_padded = self._padded_gamma(
                gamma,
                num_skills,
                max_prereqs,
                device,
                dtype,
            )
            gamma_b = gamma_padded.view(
                batch_size, *([1] * len(sample_shape)), num_skills, max_prereqs
            )
            gamma_gap_b = 1.0 - gamma_b

        if s_prev.ndim == 4 and max_prereqs > 0:
            B, K, T_max, N = s_prev.shape
            max_elements = int(
                getattr(
                    self.config.training,
                    "em_transition_chunk_elements",
                    5_000_000,
                )
            )
            chunk_size = max(
                1,
                max_elements // max(1, B * K * N * max_prereqs),
            )
            chunk_size = min(T_max, chunk_size)
            if T_max > chunk_size:
                out = torch.empty_like(s_prev)
                for start in range(0, T_max, chunk_size):
                    end = min(T_max, start + chunk_size)
                    out[:, :, start:end, :] = self._transition_probabilities_dense(
                        s_prev[:, :, start:end, :],
                        beta_b,
                        eta_b,
                        prereq_index,
                        gamma_b,
                        gamma_gap_b,
                    )
                return out

        return self._transition_probabilities_dense(
            s_prev,
            beta_b,
            eta_b,
            prereq_index,
            gamma_b,
            gamma_gap_b,
        )

    @staticmethod
    def _apply_learning_time_mask(
        transition_probabilities: torch.Tensor,
        previous_state: torch.Tensor,
        learning_time_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Disable only unknown-to-known transitions at masked timesteps.

        ``previous_state`` has shape ``(B, K, N)`` or ``(B, K, T, N)`` and
        ``learning_time_mask`` respectively has shape ``(B,)`` or ``(B, T)``.
        Probabilities for previously known skills are left unchanged so that
        forgetting can still occur.
        """
        expected_shape = (
            previous_state.shape[0],
            *previous_state.shape[2:-1],
        )
        if tuple(learning_time_mask.shape) != expected_shape:
            raise ValueError(
                "learning_time_mask must have shape "
                f"{expected_shape}, got {tuple(learning_time_mask.shape)}."
            )

        learning_allowed = (
            learning_time_mask.to(
                device=previous_state.device,
                dtype=torch.bool,
            )
            .unsqueeze(1)
            .unsqueeze(-1)
        )
        forbidden_learning = previous_state.lt(0.5) & ~learning_allowed
        return transition_probabilities.masked_fill(forbidden_learning, 0.0)

    def _transition_probabilities_dense(
        self,
        s_prev: torch.Tensor,
        beta_b: torch.Tensor,
        eta_b: torch.Tensor,
        prereq_index: torch.Tensor,
        gamma_b: torch.Tensor | None,
        gamma_gap_b: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute transition probabilities without time chunking."""
        max_prereqs = prereq_index.shape[1]

        if max_prereqs == 0:
            mf_prod_un = torch.ones_like(s_prev)
            mf_prod_le = torch.ones_like(s_prev)
        else:
            prereq_s = s_prev[..., prereq_index]  # (B, ..., N, D)
            mf_prod_un = (gamma_b + prereq_s * gamma_gap_b).prod(dim=-1)
            mf_prod_le = (1.0 - prereq_s * gamma_gap_b).prod(dim=-1)

        p_learn = beta_b * mf_prod_un
        p_retain = 1.0 - eta_b * mf_prod_le
        out = (1.0 - s_prev) * p_learn + s_prev * p_retain
        return _sanitize_probs(out)

    def _emission_log_likelihood_all_times(
        self,
        observations: torch.Tensor,
        mask: torch.Tensor,
        length: torch.Tensor,
        skill_samples: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        loading: torch.Tensor,
    ) -> torch.Tensor:
        """Compute emission log-likelihoods for (B, K, T, N) samples."""
        B, K, T_max, _ = skill_samples.shape
        if T_max == 0:
            return torch.zeros((B, K, 0), device=skill_samples.device)

        num_rubrics = observations.shape[2]
        max_elements = int(
            getattr(self.config.training, "em_emission_chunk_elements", 5_000_000)
        )
        chunk_size = max(1, max_elements // max(1, B * K * num_rubrics))
        chunk_size = min(T_max, chunk_size)

        chunks = []
        for start in range(0, T_max, chunk_size):
            end = min(T_max, start + chunk_size)
            sample_chunk = skill_samples[:, :, start:end, :]
            emit_probs = self.model.mf_emission_probs(
                sample_chunk,
                a,
                b,
                c,
                d,
                loading,
            )
            if hasattr(self.model, "observation_probabilities"):
                emit_probs = self.model.observation_probabilities(emit_probs)
            emit_probs = _sanitize_probs(emit_probs)

            obs = observations[:, start:end, :].to(dtype=emit_probs.dtype).unsqueeze(1)
            observed = (~mask[:, start:end, :]).unsqueeze(1)
            emit_log = obs * torch.log(emit_probs) + (1.0 - obs) * torch.log1p(
                -emit_probs
            )
            chunks.append((observed * emit_log).sum(dim=-1))

        emit_ll = torch.cat(chunks, dim=2)
        length = torch.clamp(length.to(torch.long), min=0, max=T_max)
        response_time = self._response_time_mask(
            mask.to(skill_samples.device),
            length.to(skill_samples.device),
            T_max,
        )
        return emit_ll * response_time.unsqueeze(1).to(dtype=emit_ll.dtype)

    def _complete_log_joint(
        self,
        observations: torch.Tensor,
        mask: torch.Tensor,
        length: torch.Tensor,
        skill_samples: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        loading: torch.Tensor,
        prior: torch.Tensor,
        beta: torch.Tensor,
        eta: torch.Tensor,
        gamma: Dict[int, torch.Tensor],
    ) -> torch.Tensor:
        """Compute log p(x, s | theta) for all students and samples.

        Returns
        -------
        torch.Tensor
            Tensor with shape (B, K), where K is number of posterior samples.
        """
        B, K, T_max, _ = skill_samples.shape
        if T_max == 0:
            return torch.zeros((B, K), device=self.device)

        length = torch.clamp(length.to(torch.long), min=0, max=T_max)
        valid_time = torch.arange(T_max, device=skill_samples.device).unsqueeze(
            0
        ) < length.to(skill_samples.device).unsqueeze(
            1
        )  # (B, T)
        response_time = valid_time & (~mask[:, :T_max, :].to(skill_samples.device)).any(
            dim=2
        )
        if not bool(response_time.any()):
            return torch.zeros(
                (B, K),
                device=skill_samples.device,
                dtype=skill_samples.dtype,
            )

        total = torch.zeros(
            (B, K), device=skill_samples.device, dtype=skill_samples.dtype
        )

        s0 = skill_samples[:, :, 0, :]  # (B, K, N)
        prior_log = self._bernoulli_log_prob(
            s0,
            prior.unsqueeze(1),
        ).sum(dim=2)
        total = total + prior_log * response_time[:, 0].unsqueeze(1).to(total.dtype)

        emit_log = self._emission_log_likelihood_all_times(
            observations=observations,
            mask=mask,
            length=length,
            skill_samples=skill_samples,
            a=a,
            b=b,
            c=c,
            d=d,
            loading=loading,
        )
        total = total + emit_log.sum(dim=2)

        if T_max > 1:
            s_prev = skill_samples[:, :, :-1, :]
            s_t = skill_samples[:, :, 1:, :]
            p_next = self._transition_probabilities(
                s_prev,
                beta,
                eta,
                gamma,
            )
            trans_log = self._bernoulli_log_prob(s_t, p_next).sum(dim=3)
            trans_mask = response_time[:, 1:].unsqueeze(1).to(trans_log.dtype)
            total = total + (trans_log * trans_mask).sum(dim=2)

        return total

    def m_step(
        self,
        batch: dict,
        sampled_trajectories: List[torch.Tensor] | torch.Tensor,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
    ) -> dict:
        """M-step: maximize E[p(x|s,theta) * p(s|theta)] via log-mean-exp."""
        indices = batch["index"].to(self.device)
        observations = batch["observations"].to(self.device)
        mask = batch["mask"].to(self.device)
        length = batch["length"].to(self.device)

        a, b, c, d, loading = self.model.get_emission_constrained()
        priors, betas, etas, gammas = self.model.get_students_constrained(indices)
        priors = _sanitize_probs(priors.to(self.device))
        betas = _sanitize_probs(betas.to(self.device))
        etas = _sanitize_probs(etas.to(self.device))
        gammas = {n: _sanitize_probs(g.to(self.device)) for n, g in gammas.items()}

        skill_samples = self._pack_sampled_trajectories(sampled_trajectories)
        log_joint_samples = self._complete_log_joint(
            observations=observations,
            mask=mask,
            length=length,
            skill_samples=skill_samples,
            a=a,
            b=b,
            c=c,
            d=d,
            loading=loading,
            prior=priors,
            beta=betas,
            eta=etas,
            gamma=gammas,
        )

        # Use a batch-mean objective to keep gradient scale stable.
        expected_log_joint = log_joint_samples.mean(dim=1).mean()
        nll = -expected_log_joint

        optimizer.zero_grad()
        if nll.requires_grad:
            nll.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        return {"nll": float(nll.item())}

    def _filter_top_probability_trajectories(
        self,
        sampled_trajectories: List[torch.Tensor] | torch.Tensor,
        trajectory_log_probs: torch.Tensor,
        num_trajectories_per_student: int,
    ) -> torch.Tensor:
        """Keep each student's top E-step-posterior trajectories for SFT data."""
        samples = self._pack_sampled_trajectories(sampled_trajectories)
        if samples.numel() == 0:
            return samples

        if num_trajectories_per_student < 1:
            raise ValueError("num_trajectories_per_student must be >= 1.")

        batch_size, num_particles, time_steps, num_skills = samples.shape
        keep_count = min(int(num_trajectories_per_student), num_particles)
        if keep_count >= num_particles:
            return samples.contiguous()

        scores = trajectory_log_probs.to(device=samples.device)
        if scores.shape != (batch_size, num_particles):
            raise ValueError(
                "trajectory_log_probs must have shape "
                f"{(batch_size, num_particles)}, got {tuple(scores.shape)}."
            )
        scores = torch.nan_to_num(scores, nan=-float("inf"))
        top_indices = torch.topk(scores, k=keep_count, dim=1).indices
        gather_index = top_indices.view(batch_size, keep_count, 1, 1).expand(
            -1,
            -1,
            time_steps,
            num_skills,
        )
        return torch.gather(samples, dim=1, index=gather_index).contiguous()

    def _iter_llm_sft_records(
        self,
        e_step_batches: Iterable[tuple[dict[str, Any], torch.Tensor]],
        epoch: int,
    ):
        """Yield SFT examples from current-epoch E-step trajectories."""
        scorer = self.answer_llh_scorer
        if scorer is None:
            raise RuntimeError("Cannot build LLM SFT data without a likelihood scorer.")

        if not self._answer_likelihood_skills:
            raise RuntimeError("Skills must be set before LLM finetuning.")
        skills_by_id = {skill.id: skill for skill in self._answer_likelihood_skills}

        max_examples = getattr(
            self.config.likelihood_llm,
            "finetune_max_examples",
            None,
        )
        yielded = 0

        for batch, samples in tqdm(
            e_step_batches,
            desc=f"Building LLM SFT data epoch {epoch}",
        ):
            samples = samples.detach().cpu()
            if samples.numel() == 0:
                continue

            lengths = batch["length"].detach().cpu().tolist()
            metadata = batch.get("metadata") or []
            batch_size, num_particles, time_steps, _ = samples.shape

            for b_idx in range(batch_size):
                if b_idx >= len(metadata):
                    continue

                valid_steps = min(int(lengths[b_idx]), time_steps, len(metadata[b_idx]))
                for t in range(valid_steps):
                    events_at_t = metadata[b_idx][t]
                    if not events_at_t:
                        continue

                    for p_idx in range(num_particles):
                        skill_state = [
                            int(round(float(value)))
                            for value in samples[b_idx, p_idx, t, :].flatten().tolist()
                        ]

                        for event in events_at_t:
                            coerced = self._coerce_answer_event(event)
                            if coerced is None:
                                continue
                            question, answer_text, rubric_scores = coerced
                            question_id = getattr(question, "id", "")
                            if isinstance(event, dict):
                                question_id = event.get("question_id", question_id)

                            finetuning_pairs = scorer.build_finetuning_pairs(
                                question=question,
                                answer_text=answer_text,
                                skills_by_id=skills_by_id,
                                skill_states=skill_state,
                                observed_rubric_scores=rubric_scores,
                            )
                            for prompt_content, completion_content in finetuning_pairs:
                                record = {
                                    "prompt": [
                                        {"role": "user", "content": prompt_content},
                                    ],
                                    "completion": [
                                        {
                                            "role": "assistant",
                                            "content": completion_content,
                                        },
                                    ],
                                    "question_id": str(question_id),
                                    "rubric_scores": list(rubric_scores),
                                    "skill_state": skill_state,
                                }

                                yield record
                                yielded += 1
                                if max_examples is not None and yielded >= int(
                                    max_examples
                                ):
                                    return

    def _run_llm_finetuning_epoch(
        self,
        e_step_batches: Iterable[tuple[dict[str, Any], torch.Tensor]],
        epoch: int,
    ) -> dict[str, Any] | None:
        """Build SFT data, finetune LoRA, and restart vLLM with the adapter."""
        if not self._llm_finetuning_enabled:
            return None
        if self.llm_finetuner is None:
            self.llm_finetuner = LLMSFTFinetuner(
                config=self.config.likelihood_llm,
                output_dir=self.output_dir,
            )

        c_llm = self.config.likelihood_llm
        previous_adapter_path = getattr(c_llm, "active_lora_adapter_path", None)
        previous_model_name = getattr(c_llm, "active_lora_model_name", None)
        previous_adapter_epoch = self._active_lora_epoch

        dataset_path = self.llm_finetuner.write_dataset(
            self._iter_llm_sft_records(e_step_batches, epoch),
            epoch,
        )

        try:
            self._close_answer_likelihood_components()
            result = self.llm_finetuner.finetune_epoch(
                epoch=epoch,
                dataset_path=dataset_path,
                previous_adapter_path=previous_adapter_path,
            )
        except Exception:
            self._set_active_lora_adapter(previous_adapter_path, previous_model_name)
            self._active_lora_epoch = previous_adapter_epoch
            cache_dir = (
                self._epoch_cache_dir(previous_adapter_epoch)
                if previous_adapter_epoch is not None
                else None
            )
            self._initialize_answer_likelihood_components(
                cache_dir=cache_dir,
            )
            raise

        self._set_active_lora_adapter(result.adapter_path, result.model_name)
        self._active_lora_epoch = int(epoch)
        self._initialize_answer_likelihood_components(
            cache_dir=self._epoch_cache_dir(epoch),
        )
        return {
            "llm_finetune_adapter_path": str(result.adapter_path),
            "llm_finetune_model_name": result.model_name,
            "llm_finetune_dataset_path": str(result.dataset_path),
            "llm_finetune_run_config_path": str(result.run_config_path),
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Load a checkpoint and restore the active LoRA adapter, if any.

        When ``finetune: True`` the continuation-cache directory is
        reconstructed from the active adapter's finetuning epoch so that the
        scorer reads the cache that matches the restored adapter weights.
        """
        payload = super().load_checkpoint(path)
        extra = payload.get("extra_state", {})

        cache_dir: str | Path | None = None
        if self._llm_finetuning_enabled:
            cache_epoch = extra.get("active_lora_epoch")
            if cache_epoch is None:
                cache_epoch = payload.get("epoch", 0)
            cache_dir = self._epoch_cache_dir(int(cache_epoch))

        self._restore_active_lora_state(extra, cache_dir=cache_dir)
        return payload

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

        logger.info(
            "Starting EM training for %d epochs (particles=%d).",
            tc.num_epochs,
            self.num_particles,
        )
        if self._llm_finetuning_enabled:
            logger.info(
                "LLM finetuning enabled every %d epoch(s).",
                int(getattr(self.config.likelihood_llm, "finetune_frequency", 1)),
            )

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
            build_llm_sft_data = self._should_run_llm_finetuning_epoch(
                epoch, tc.num_epochs
            )
            sft_trajectories_per_student = getattr(
                self.config.likelihood_llm,
                "finetune_num_trajectories_per_student",
                None,
            )
            llm_sft_batches: list[tuple[dict[str, Any], torch.Tensor]] = []

            for batch in tqdm(train_loader, desc="Epoch %d" % epoch):
                e_step_log_probs = None
                if build_llm_sft_data and sft_trajectories_per_student is not None:
                    sampled_trajectories, e_step_log_probs = self._e_step_packed(
                        batch,
                        return_log_probs=True,
                    )
                else:
                    sampled_trajectories = self._e_step_packed(batch)
                m_stats = self.m_step(
                    batch,
                    sampled_trajectories,
                    optimizer,
                    scheduler,
                )
                if build_llm_sft_data:
                    llm_samples = sampled_trajectories
                    if sft_trajectories_per_student is not None:
                        assert e_step_log_probs is not None
                        llm_samples = self._filter_top_probability_trajectories(
                            sampled_trajectories,
                            e_step_log_probs,
                            int(sft_trajectories_per_student),
                        )
                    llm_sft_batches.append((batch, llm_samples.detach().cpu()))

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

            if build_llm_sft_data:
                finetune_t0 = time.time()
                finetune_stats = self._run_llm_finetuning_epoch(
                    llm_sft_batches,
                    epoch,
                )
                if finetune_stats is not None:
                    finetune_stats["llm_finetune_time"] = time.time() - finetune_t0
                    epoch_entry.update(finetune_stats)
                    logger.info(
                        "[Epoch %d/%d] LLM finetuned adapter: %s",
                        epoch,
                        tc.num_epochs,
                        finetune_stats["llm_finetune_adapter_path"],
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

                if (
                    normalize_qmatrix_update_mode(getattr(tc, "update_qmatrix", "none"))
                    == "llm"
                ):
                    from ..evaluation.em_evaluator_code import (
                        update_qmatrix_from_validation,
                    )

                    qmatrix_update = update_qmatrix_from_validation(
                        self.config,
                        self.model,
                        evaluator,
                        valid_loader,
                        epoch=epoch,
                        output_dir=self.output_dir,
                    )
                    epoch_entry["qmatrix_update"] = qmatrix_update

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
                extra_state=self._with_llm_adapter_state(checkpoint_extra),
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
            extra_state=self._with_llm_adapter_state(
                {
                    "best_loss": best_loss,
                    "best_valid_metric": best_valid_metric,
                    "best_train_state": best_train_state,
                    "best_valid_state": best_valid_state,
                    "no_improvement_epochs": no_improvement_epochs,
                    "used_validation_monitor": used_validation_monitor,
                }
            ),
        )
        return self.history
