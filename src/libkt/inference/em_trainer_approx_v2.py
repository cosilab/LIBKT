"""Solution-aware approximate EM training for CodeWorkoutS19.

This engine reuses the particle filtering, answer-likelihood, and transition
machinery from ``EMTrainerApprox`` without its LLM finetuning path.
CodeWorkout semantic rubrics are grouped by candidate solution. For an
observed response it:

1. uses ground-truth scores for observed semantic rubrics of the selected
   solution and predicted scores from the skill state for unobserved rubrics;
2. computes each solution's utility as the average of those scores over its
   rubrics and models the observed solution with a per-student positive
   rationality and a softmax over those utilities; and
3. includes emission likelihood only for semantic rubrics belonging to the
   observed solution; and
4. optionally includes the frozen verbose-LLM answer likelihood.

Using the observed categorical solution log-probability keeps the rationality
objective fully differentiable without a discrete argmax or sampled mask.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from ..config import ExperimentConfig
from ..data.dataset import scored_rubric_mask as _scored_rubric_mask
from ..data.dataset import selected_rubric_mask as _selected_rubric_mask
from ..llm import VerboseAnswerLikelihoodScorer, VLLMClient
from ..llm.usage import configure_token_usage_logging
from ..model.dbn import LIBKTModel
from .em_trainer_approx import EMTrainerApprox, _sanitize_probs
from .trainer import Trainer

logger = logging.getLogger(__name__)


class LIBKTEMTrainerApprox(EMTrainerApprox):
    """Monte Carlo EM with differentiable solution choice for CodeWorkoutS19."""

    def __init__(
        self,
        config: ExperimentConfig,
        model: LIBKTModel,
        output_dir: str | Path = "outputs",
        num_particles: int | None = None,
        resample_threshold: float | None = None,
    ) -> None:
        # Deliberately bypass EMTrainerApprox.__init__: CodeWorkout supports its
        # frozen verbose answer-likelihood scorer, but not LLM finetuning.
        Trainer.__init__(self, config, model, output_dir=output_dir)
        tc = config.training
        self.device = torch.device(tc.device)
        self.forward_only = "-forward" in tc.method.lower()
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

        # Parent training/checkpoint helpers inspect these fields. Finetuning
        # remains permanently disabled for this engine.
        self.llm_client = None
        self.answer_llh_scorer = None
        self.llm_finetuner = None
        self._active_lora_epoch = None
        self._answer_likelihood_skills: list[Any] = []
        self._llh_cache_dataset_name = (
            VerboseAnswerLikelihoodScorer.dataset_name_from_path(
                config.data.data_path,
                fallback=config.exp_name or "dataset",
            )
        )
        self._llm_finetuning_enabled = False
        if bool(getattr(config.likelihood_llm, "finetune", False)):
            logger.warning(
                "Ignoring likelihood_llm.finetune for LIBKT EM; this "
                "trainer uses a frozen VerboseAnswerLikelihoodScorer."
            )

        likelihood_mode = str(config.likelihood_llm.mode).lower()
        if hasattr(model, "observation_noise_state"):
            from ..config import validate_observation_epsilon

            if (
                validate_observation_epsilon(config.dbn.emission.epsilon)
                != model.epsilon
            ):
                raise ValueError(
                    "LIBKT-noisy model epsilon must match dbn.emission.epsilon."
                )
            if likelihood_mode != "nonllm":
                raise ValueError(
                    "LIBKT-noisy requires likelihood_llm.mode='nonllm' so rubric observations use only the configured noise likelihood."
                )
        if likelihood_mode not in {"nonllm", "verbose"}:
            raise ValueError(
                "LIBKT EM only supports likelihood_llm.mode == "
                "'verbose' (or 'nonllm' to disable LLM likelihood)."
            )
        if likelihood_mode == "verbose":
            self._initialize_answer_likelihood_components()

    def _initialize_answer_likelihood_components(
        self,
        cache_dir: str | Path | None = None,
    ) -> None:
        """Create the frozen verbose answer-likelihood scorer."""
        c_llm = self.config.likelihood_llm
        likelihood_mode = str(c_llm.mode).lower()
        if likelihood_mode == "nonllm":
            return
        if likelihood_mode != "verbose":
            raise ValueError(
                "LIBKT EM only supports VerboseAnswerLikelihoodScorer; "
                "set likelihood_llm.mode to 'verbose' or 'nonllm'."
            )

        scorer_kwargs: dict[str, Any] = {
            "config": c_llm,
            "dataset_name": self._llh_cache_dataset_name,
        }
        if cache_dir is not None:
            scorer_kwargs["cache_dir"] = cache_dir

        if bool(getattr(c_llm, "cache_only", False)):
            logger.info("Using cached answer likelihoods only; skipping LLM startup.")
            self.answer_llh_scorer = VerboseAnswerLikelihoodScorer(**scorer_kwargs)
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
        self.answer_llh_scorer = VerboseAnswerLikelihoodScorer(**scorer_kwargs)

    def close(self) -> None:
        """Release answer-likelihood resources owned by this trainer."""
        self._close_answer_likelihood_components()

    def _should_run_llm_finetuning_epoch(self, epoch: int, total_epochs: int) -> bool:
        return False

    def _with_llm_adapter_state(self, extra_state: dict[str, Any]) -> dict[str, Any]:
        return dict(extra_state)

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Load model/optimizer state without any LoRA restoration."""
        return Trainer.load_checkpoint(self, path)

    def build_optimizer(
        self,
        train_loader: torch.utils.data.DataLoader,
    ) -> torch.optim.Optimizer:
        """Optimize DBN parameters plus CodeWorkout student rationalities."""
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

    @staticmethod
    def _required_solution_tensors(
        batch: dict[str, Any],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        required = (
            "solution_indices",
            "rubric_question_indices",
            "rubric_solution_indices",
        )
        missing = [key for key in required if key not in batch]
        if missing:
            raise KeyError(
                "LIBKT EM batches are missing solution metadata: " + ", ".join(missing)
            )

        solution_indices = batch["solution_indices"].to(device=device, dtype=torch.long)
        question_indices = batch["rubric_question_indices"].to(
            device=device, dtype=torch.long
        )
        rubric_solutions = batch["rubric_solution_indices"].to(
            device=device, dtype=torch.long
        )

        # Static rubric metadata is collated once per student. Accept the
        # unbatched form as well for direct unit tests.
        if question_indices.ndim == 1:
            question_indices = question_indices.unsqueeze(0)
        if rubric_solutions.ndim == 1:
            rubric_solutions = rubric_solutions.unsqueeze(0)
        return solution_indices, question_indices, rubric_solutions

    @staticmethod
    def selected_rubric_mask(
        observed: torch.Tensor,
        solution_indices: torch.Tensor,
        rubric_solution_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Return rubrics belonging to each response's observed solution.

        ``observed`` and ``solution_indices`` may be ``(B, R)`` or ``(B, T, R)``.
        The rubric solution metadata may be ``(R,)`` or ``(B, R)``.
        """
        return _selected_rubric_mask(
            observed,
            solution_indices,
            rubric_solution_indices,
        )

    @staticmethod
    def scored_rubric_mask(
        observed: torch.Tensor,
        solution_indices: torch.Tensor,
        rubric_solution_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Return selected semantic cells plus ungrouped testcase targets."""
        return _scored_rubric_mask(
            observed,
            solution_indices,
            rubric_solution_indices,
        )

    @staticmethod
    def solution_utilities_from_rubric_scores(
        predicted_rubric_scores: torch.Tensor,
        question_rows: torch.Tensor,
        rubric_solution_indices: torch.Tensor,
        candidate_solutions: torch.Tensor,
    ) -> torch.Tensor:
        """Average the supplied rubric scores for every candidate solution.

        ``predicted_rubric_scores`` may have any leading dimensions, but its
        last dimension must index the rubrics described by the metadata tensors.
        The result preserves those leading dimensions and appends one utility
        per candidate solution.
        """
        rubric_count = predicted_rubric_scores.shape[-1]
        metadata = (question_rows, rubric_solution_indices)
        if any(tensor.ndim != 1 for tensor in metadata):
            raise ValueError("Rubric row metadata must be one-dimensional.")
        if any(tensor.shape[0] != rubric_count for tensor in metadata):
            raise ValueError(
                "Predicted rubric scores and rubric metadata must have the "
                "same rubric dimension."
            )

        utilities = []
        for candidate in candidate_solutions.tolist():
            candidate_rows = question_rows & rubric_solution_indices.eq(int(candidate))
            if not bool(candidate_rows.any()):
                raise ValueError(
                    f"Candidate solution {int(candidate)} has no rubric rows."
                )
            utilities.append(predicted_rubric_scores[..., candidate_rows].mean(-1))
        return torch.stack(utilities, dim=-1)

    def _solution_choice_log_likelihood(
        self,
        states_t: torch.Tensor,
        obs_t: torch.Tensor,
        observed: torch.Tensor,
        solution_indices: torch.Tensor,
        question_indices: torch.Tensor,
        rubric_solution_indices: torch.Tensor,
        rationality: torch.Tensor,
        predicted_rubric_scores: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return solution log-likelihood conditioned on observed rubric scores.

        Candidate utilities use ground-truth scores for observed rubrics of the
        selected solution and predicted probabilities for all unobserved
        rubrics. Non-selected solution scores in the dense observations are
        placeholders, so they must also use predictions. This retains the
        mean-score approximation for the unobserved rubrics.

        Parameters
        ----------
        states_t:
            ``(B, K, N)`` binary/mean-field skill states.
        obs_t, observed, solution_indices:
            ``(B, R)`` rubric scores, availability mask, and selected solutions
            for one time step.
        question_indices, rubric_solution_indices:
            Static rubric metadata, normally ``(B, R)`` after collation.
        rationality:
            Positive per-student tensor ``(B,)``.
        predicted_rubric_scores:
            Optional ``(B, K, R)`` rubric-score probabilities. When omitted,
            they are predicted from ``states_t`` with the model's current
            emission parameters.
        """
        batch_size, sample_count, _ = states_t.shape
        output = torch.zeros(
            (batch_size, sample_count),
            device=states_t.device,
            dtype=states_t.dtype,
        )
        if predicted_rubric_scores is None:
            emission_parameters = self.model.get_emission_constrained()
            predicted_rubric_scores = self.model.mf_emission_probs(
                states_t,
                *emission_parameters,
            )
        expected_shape = (batch_size, sample_count, self.model.num_rubrics)
        if predicted_rubric_scores.shape != expected_shape:
            raise ValueError(
                "predicted_rubric_scores must have shape "
                f"{expected_shape}, got {tuple(predicted_rubric_scores.shape)}."
            )

        selected_observed = self.selected_rubric_mask(
            observed,
            solution_indices,
            rubric_solution_indices,
        )
        rubric_scores = torch.where(
            selected_observed.unsqueeze(1),
            obs_t.to(predicted_rubric_scores).unsqueeze(1),
            predicted_rubric_scores,
        )

        for batch_index in range(batch_size):
            static_questions = question_indices[
                min(batch_index, question_indices.shape[0] - 1)
            ]
            static_solutions = rubric_solution_indices[
                min(batch_index, rubric_solution_indices.shape[0] - 1)
            ]
            active = observed[batch_index] & solution_indices[batch_index].gt(0)
            active_questions = torch.unique(static_questions[active])

            for question_index in active_questions.tolist():
                if int(question_index) < 0:
                    continue
                question_rows = static_questions.eq(int(question_index))
                chosen_values = torch.unique(
                    solution_indices[batch_index][question_rows & active]
                )
                chosen_values = chosen_values[chosen_values.gt(0)]
                if chosen_values.numel() == 0:
                    continue
                if chosen_values.numel() != 1:
                    raise ValueError(
                        "A CodeWorkout question/time step must have exactly one "
                        "observed semantic solution."
                    )
                chosen_solution = int(chosen_values.item())

                candidate_solutions = torch.unique(static_solutions[question_rows])
                candidate_solutions = candidate_solutions[candidate_solutions.gt(0)]
                candidate_solutions, _ = torch.sort(candidate_solutions)
                if candidate_solutions.numel() == 0:
                    continue

                solution_utilities = self.solution_utilities_from_rubric_scores(
                    rubric_scores[batch_index],
                    question_rows,
                    static_solutions,
                    candidate_solutions,
                )
                logits = rationality[batch_index] * solution_utilities
                log_probabilities = F.log_softmax(logits, dim=-1)
                target_positions = torch.nonzero(
                    candidate_solutions.eq(chosen_solution),
                    as_tuple=False,
                ).flatten()
                if target_positions.numel() != 1:
                    raise ValueError(
                        f"Observed solution {chosen_solution} is not defined for "
                        f"question index {question_index}."
                    )
                output[batch_index] = (
                    output[batch_index] + log_probabilities[:, target_positions.item()]
                )

        return output

    def _solution_emission_log_likelihood(
        self,
        obs_t: torch.Tensor,
        observed: torch.Tensor,
        solution_indices: torch.Tensor,
        rubric_solution_indices: torch.Tensor,
        states_t: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        loading: torch.Tensor,
    ) -> torch.Tensor:
        selected = self.scored_rubric_mask(
            observed,
            solution_indices,
            rubric_solution_indices,
        )
        return super()._emission_log_likelihood(
            obs_t,
            selected,
            states_t,
            a,
            b,
            c,
            d,
            loading,
        )

    def _e_step_packed(
        self,
        batch: dict,
        return_log_probs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Sample trajectories using semantic emissions and solution choices."""
        indices = batch["index"].to(self.device)
        observations = batch["observations"].to(self.device)
        mask = batch["mask"].to(self.device)
        length = batch["length"].to(self.device)
        solution_indices, question_indices, rubric_solutions = (
            self._required_solution_tensors(batch, self.device)
        )

        with torch.no_grad():
            a, b, c, d, loading = self.model.get_emission_constrained()
            a, b, c, d, loading = (
                a.detach(),
                b.detach(),
                c.detach(),
                d.detach(),
                loading.detach(),
            )

            priors, betas, etas, gammas = self.model.get_students_constrained(indices)
            priors = _sanitize_probs(priors.to(self.device).detach())
            betas = _sanitize_probs(betas.to(self.device).detach())
            etas = _sanitize_probs(etas.to(self.device).detach())
            gammas = {
                n: _sanitize_probs(g.to(self.device).detach())
                for n, g in gammas.items()
            }
            rationality = self.model.get_solution_rationality(indices).detach()

            batch_size = observations.shape[0]
            particle_count = self.num_particles
            num_skills = self.model.num_skills
            max_time = int(length.max().item())

            if max_time == 0:
                samples = torch.zeros(
                    (batch_size, particle_count, 0, num_skills),
                    device=self.device,
                )
                if return_log_probs:
                    return samples, torch.zeros(
                        (batch_size, particle_count), device=self.device
                    )
                return samples

            state_history: List[torch.Tensor] = []
            weight_history: List[torch.Tensor] = []
            valid_time = torch.arange(max_time, device=self.device).unsqueeze(
                0
            ) < length.unsqueeze(1)
            selected_observed = self.scored_rubric_mask(
                ~mask[:, :max_time, :],
                solution_indices[:, :max_time, :],
                rubric_solutions,
            )
            response_time = valid_time & selected_observed.any(dim=2)
            states_t = torch.bernoulli(
                priors.unsqueeze(1).expand(-1, particle_count, -1)
            )

            observed_t = ~mask[:, 0, :]
            predicted_rubric_scores = self.model.mf_emission_probs(
                states_t,
                a,
                b,
                c,
                d,
                loading,
            )
            log_joint = self._solution_emission_log_likelihood(
                observations[:, 0, :],
                observed_t,
                solution_indices[:, 0, :],
                rubric_solutions,
                states_t,
                a,
                b,
                c,
                d,
                loading,
            )
            log_joint = log_joint + self._solution_choice_log_likelihood(
                states_t,
                observations[:, 0, :],
                observed_t,
                solution_indices[:, 0, :],
                question_indices,
                rubric_solutions,
                rationality,
                predicted_rubric_scores,
            )
            log_joint = log_joint + self._answer_log_likelihood(
                batch,
                0,
                max_time,
                states_t,
            )
            log_joint = log_joint * (length > 0).unsqueeze(1).to(log_joint.dtype)

            for time_index in range(1, max_time):
                active_time = length > time_index
                weights = self._safe_probability_weights(log_joint, dim=1)
                state_history.append(states_t.clone())
                weight_history.append(weights)

                ess = 1.0 / torch.sum(weights * weights, dim=1)
                do_resample = active_time & (
                    ess < self.resample_threshold * float(particle_count)
                )
                if bool(do_resample.any()):
                    ancestors = self._systematic_resample(weights)
                    resampled = torch.gather(
                        states_t,
                        dim=1,
                        index=ancestors.unsqueeze(-1).expand(-1, -1, num_skills),
                    )
                    states_t[do_resample] = resampled[do_resample]
                    log_joint[do_resample] = 0.0

                next_probabilities = self._transition_probabilities(
                    states_t,
                    betas,
                    etas,
                    gammas,
                )
                next_probabilities = self._apply_learning_time_mask(
                    next_probabilities,
                    states_t,
                    response_time[:, time_index],
                )
                states_t = torch.bernoulli(next_probabilities)

                observed_t = ~mask[:, time_index, :]
                predicted_rubric_scores = self.model.mf_emission_probs(
                    states_t,
                    a,
                    b,
                    c,
                    d,
                    loading,
                )
                emission_ll = self._solution_emission_log_likelihood(
                    observations[:, time_index, :],
                    observed_t,
                    solution_indices[:, time_index, :],
                    rubric_solutions,
                    states_t,
                    a,
                    b,
                    c,
                    d,
                    loading,
                )
                solution_ll = self._solution_choice_log_likelihood(
                    states_t,
                    observations[:, time_index, :],
                    observed_t,
                    solution_indices[:, time_index, :],
                    question_indices,
                    rubric_solutions,
                    rationality,
                    predicted_rubric_scores,
                )
                answer_ll = self._answer_log_likelihood(
                    batch,
                    time_index,
                    max_time,
                    states_t,
                )
                time_mask = active_time.unsqueeze(1).to(log_joint.dtype)
                log_joint = (
                    log_joint + (emission_ll + solution_ll + answer_ll) * time_mask
                )

            state_history.append(states_t.clone())
            weight_history.append(self._safe_probability_weights(log_joint, dim=1))

            if self.forward_only:
                samples = torch.stack(state_history, dim=2)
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
                    learning_time_mask=response_time,
                )

            if return_log_probs:
                return samples, log_probs
            return samples

    def _complete_log_joint_codeworkout(
        self,
        observations: torch.Tensor,
        mask: torch.Tensor,
        length: torch.Tensor,
        solution_indices: torch.Tensor,
        question_indices: torch.Tensor,
        rubric_solutions: torch.Tensor,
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
        rationality: torch.Tensor,
    ) -> torch.Tensor:
        """Compute semantic emission, solution-choice, and transition log-joint."""
        batch_size, sample_count, max_time, _ = skill_samples.shape
        if max_time == 0:
            return torch.zeros(
                (batch_size, sample_count),
                device=skill_samples.device,
                dtype=skill_samples.dtype,
            )

        length = torch.clamp(length.to(torch.long), min=0, max=max_time)
        valid_time = torch.arange(max_time, device=skill_samples.device).unsqueeze(
            0
        ) < length.to(skill_samples.device).unsqueeze(1)
        selected_observed = self.scored_rubric_mask(
            ~mask[:, :max_time, :],
            solution_indices[:, :max_time, :],
            rubric_solutions,
        )
        response_time = valid_time & selected_observed.any(dim=2)

        total = torch.zeros(
            (batch_size, sample_count),
            device=skill_samples.device,
            dtype=skill_samples.dtype,
        )
        initial_state = skill_samples[:, :, 0, :]
        prior_log = self._bernoulli_log_prob(
            initial_state,
            prior.unsqueeze(1),
        ).sum(dim=2)
        total = total + prior_log * response_time[:, 0].unsqueeze(1).to(total.dtype)

        semantic_missing_mask = ~selected_observed
        emission_log = super()._emission_log_likelihood_all_times(
            observations=observations,
            mask=semantic_missing_mask,
            length=length,
            skill_samples=skill_samples,
            a=a,
            b=b,
            c=c,
            d=d,
            loading=loading,
        )
        total = total + emission_log.sum(dim=2)
        predicted_rubric_scores = self.model.mf_emission_probs(
            skill_samples,
            a,
            b,
            c,
            d,
            loading,
        )

        for time_index in range(max_time):
            choice_log = self._solution_choice_log_likelihood(
                skill_samples[:, :, time_index, :],
                observations[:, time_index, :],
                ~mask[:, time_index, :],
                solution_indices[:, time_index, :],
                question_indices,
                rubric_solutions,
                rationality,
                predicted_rubric_scores[:, :, time_index, :],
            )
            total = total + choice_log * response_time[:, time_index].unsqueeze(1).to(
                total.dtype
            )

        if max_time > 1:
            previous_state = skill_samples[:, :, :-1, :]
            current_state = skill_samples[:, :, 1:, :]
            next_probabilities = self._transition_probabilities(
                previous_state,
                beta,
                eta,
                gamma,
            )
            next_probabilities = self._apply_learning_time_mask(
                next_probabilities,
                previous_state,
                response_time[:, 1:],
            )
            transition_log = self._bernoulli_log_prob(
                current_state,
                next_probabilities,
            ).sum(dim=3)
            transition_mask = valid_time[:, 1:].unsqueeze(1).to(transition_log.dtype)
            total = total + (transition_log * transition_mask).sum(dim=2)

        return total

    def m_step(
        self,
        batch: dict,
        sampled_trajectories: List[torch.Tensor] | torch.Tensor,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ) -> dict:
        """Maximize the solution-aware expected complete-data log-joint."""
        indices = batch["index"].to(self.device)
        observations = batch["observations"].to(self.device)
        mask = batch["mask"].to(self.device)
        length = batch["length"].to(self.device)
        solution_indices, question_indices, rubric_solutions = (
            self._required_solution_tensors(batch, self.device)
        )

        a, b, c, d, loading = self.model.get_emission_constrained()
        priors, betas, etas, gammas = self.model.get_students_constrained(indices)
        priors = _sanitize_probs(priors.to(self.device))
        betas = _sanitize_probs(betas.to(self.device))
        etas = _sanitize_probs(etas.to(self.device))
        gammas = {n: _sanitize_probs(g.to(self.device)) for n, g in gammas.items()}
        rationality = self.model.get_solution_rationality(indices)

        skill_samples = self._pack_sampled_trajectories(sampled_trajectories)
        log_joint_samples = self._complete_log_joint_codeworkout(
            observations=observations,
            mask=mask,
            length=length,
            solution_indices=solution_indices,
            question_indices=question_indices,
            rubric_solutions=rubric_solutions,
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
            rationality=rationality,
        )

        nll = -log_joint_samples.mean(dim=1).mean()
        optimizer.zero_grad()
        if nll.requires_grad:
            nll.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        return {
            "nll": float(nll.item()),
            "mean_solution_rationality": float(rationality.detach().mean().item()),
        }


__all__ = ["LIBKTEMTrainerApprox"]
