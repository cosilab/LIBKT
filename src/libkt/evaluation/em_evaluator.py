"""
EM-based evaluator for LIBKT.

Uses the same autoregressive evaluation strategy as the MLE evaluator, but
replaces gradient-based mean-field optimization with EM:
  - **E-step**: Infer posterior skill trajectories via the configured EM engine.
  - **M-step**: Optimize transition (and optionally emission) parameters
    against the expected complete-data log-joint.
  - **Predict**: Compute emission probabilities at the next unobserved time step.
"""

from __future__ import annotations

import logging
import time

import torch
from tqdm import tqdm

from ..config import ExperimentConfig
from ..inference.em_trainer_approx import EMTrainerApprox
from ..inference.em_trainer_exact import EMTrainerExact
from ..model.dbn import LIBKTModel
from .evaluator import Evaluator
from .metrics import compute_metrics

logger = logging.getLogger(__name__)


class EMEvaluator(Evaluator):
    """Autoregressive evaluation using the configured EM implementation.

    At test time, for each student batch the evaluator walks through
    time steps 1 … T:

    1. Fit transition parameters on observations [0, T_fit) via EM.
    2. Infer posterior skill state at T_fit, then roll forward one transition
       step and compute emission probabilities for time T_fit.
    3. Compare predictions at T_fit against ground truth.

    Parameters
    ----------
    config : ExperimentConfig
        Experiment configuration (uses ``config.training`` for EM settings).
    model : LIBKTModel
        Pre-trained model (emission parameters are kept frozen; transition
        parameters are optimized per-student at test time).
    output_dir : str
        Directory for saving metrics.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        model: LIBKTModel,
        output_dir: str = "outputs",
        em_engine: EMTrainerApprox | EMTrainerExact | None = None,
    ) -> None:
        super().__init__(config, model, output_dir=output_dir)

        tc = config.training
        self.device = torch.device(tc.device)
        self.em_engine = em_engine

        # EM hyper-parameters (reuse the same config knobs as training)
        self.num_particles = int(getattr(tc, "em_num_particles", 96))
        self.resample_threshold = float(getattr(tc, "em_resample_threshold", 0.5))

    # ------------------------------------------------------------------
    # Helper: build an ephemeral EMTrainer wired to *this* model
    # ------------------------------------------------------------------

    def _build_em_engine(self) -> EMTrainerApprox | EMTrainerExact:
        """Construct a throwaway EMTrainer bound to ``self.model``.

        We delegate E-step / M-step logic to EMTrainer so we don't
        duplicate particle-filtering or log-joint code.
        """
        method = self.config.training.method.lower()
        if method == "em-exact":
            return EMTrainerExact(
                self.config,
                self.model,
            )
        elif method.startswith("em-approx"):
            return EMTrainerApprox(
                self.config,
                self.model,
                output_dir=str(self.output_dir),
                num_particles=self.num_particles,
                resample_threshold=self.resample_threshold,
            )
        else:
            raise ValueError(
                f"Unsupported EM evaluation method: {self.config.training.method}"
            )

    # ------------------------------------------------------------------
    # Core evaluation loop
    # ------------------------------------------------------------------

    def evaluate(self, test_loader: torch.utils.data.DataLoader) -> None:
        """Run autoregressive EM evaluation on a test set.

        For each batch of students the loop proceeds as:

        for T_fit in 1 … max_length-1:
            1. Run ``test_num_epochs`` EM iterations on t ∈ [0, T_fit).
            2. E-step: infer posterior skill state up to T_fit.
            3. Predict at time T_fit (one transition step + emission).
            4. Collect (prediction, ground truth) for observed rubrics.
        """
        tc = self.config.training
        if self.em_engine is None:
            em_engine = self._build_em_engine()
        else:
            em_engine = self.em_engine
        pack_trajectories_fn = getattr(em_engine, "_pack_sampled_trajectories", None)
        transition_probabilities_fn = getattr(
            em_engine,
            "_transition_probabilities",
            None,
        )

        logger.info(
            "Starting EM evaluation (particles=%d, test_epochs=%d).",
            self.num_particles,
            tc.test_num_epochs,
        )

        t0 = time.time()
        all_preds: list[torch.Tensor] = []
        all_truth: list[torch.Tensor] = []
        self.predictions = []
        self.student_predictions = {}
        self.initialize_eval_student_transition_parameters(test_loader)

        for batch in tqdm(test_loader, desc="Evaluating (EM)"):
            indices = batch["index"].to(self.device)
            observations = batch["observations"].to(self.device)
            length = batch["length"].to(self.device)
            evaluation_observed = self.evaluation_observed_mask(batch).to(self.device)
            serialization_batch = dict(batch)
            serialization_batch["mask"] = (~evaluation_observed).detach().cpu()

            max_length = int(length.max().item())
            batch_size = observations.shape[0]

            for T_fit in range(1, max_length):
                # -- Build a *truncated* batch for fitting -------------------
                fit_batch = {
                    "index": indices,
                    "observations": observations[:, :T_fit],
                    "mask": ~evaluation_observed[:, :T_fit],
                    "length": torch.clamp(length, max=T_fit),
                    "metadata": batch.get("metadata"),
                }

                # -- Optimise transition params via EM -----------------------
                parameters = list(self.model.get_transition_parameters(indices))
                optimizer = torch.optim.Adam(parameters, lr=tc.test_learning_rate)
                scheduler = None
                test_decay_gamma = float(
                    getattr(tc, "test_learning_rate_decay_gamma", 1.0)
                )
                if test_decay_gamma < 1.0:
                    scheduler = torch.optim.lr_scheduler.ExponentialLR(
                        optimizer,
                        gamma=test_decay_gamma,
                    )

                for _ in range(tc.test_num_epochs):
                    optimizer.zero_grad()
                    if isinstance(em_engine, EMTrainerExact):
                        smoothed_posteriors = em_engine.e_step(fit_batch)
                        _ = em_engine.m_step(
                            fit_batch, smoothed_posteriors, optimizer, scheduler
                        )
                    else:
                        sampled_trajectories = em_engine.e_step(fit_batch)
                        _ = em_engine.m_step(
                            fit_batch, sampled_trajectories, optimizer, scheduler
                        )

                # -- Predict at time T_fit ----------------------------------
                with torch.no_grad():
                    a, b, c, d, loading = self.model.get_emission_constrained()
                    priors, betas, etas, gammas = self.model.get_students_constrained(
                        indices
                    )
                    student_parameters = self.format_student_parameters(
                        priors,
                        betas,
                        etas,
                        gammas,
                    )

                    if isinstance(em_engine, EMTrainerExact):
                        smoothed_posteriors = em_engine.e_step(fit_batch)
                        gamma_probs = smoothed_posteriors["gamma"]  # (B, T, N)

                        fit_length = torch.clamp(length, max=T_fit).to(torch.long)
                        safe_last_idx = torch.clamp(fit_length - 1, min=0)
                        row_idx = torch.arange(batch_size, device=self.device)

                        s_last = gamma_probs[row_idx, safe_last_idx, :]  # (B, N)
                        q_skills = self.model.mf_transition(
                            s_last, betas, etas, gammas
                        )  # (B, N)
                        skill_posteriors = q_skills
                        predicted_probs = self.model.mf_emission_probs(
                            q_skills, a, b, c, d, loading
                        )  # (B, R)
                    else:
                        # Sample posterior trajectories on [0, T_fit)
                        sampled_trajectories = em_engine.e_step(fit_batch)
                        packed_samples = pack_trajectories_fn(
                            sampled_trajectories
                        )  # (B, K, T_fit, N)

                        fit_length = torch.clamp(length, max=T_fit).to(torch.long)
                        safe_last_idx = torch.clamp(fit_length - 1, min=0)
                        row_idx = torch.arange(batch_size, device=self.device)
                        s_last = packed_samples[
                            row_idx, :, safe_last_idx, :
                        ]  # (B, K, N)

                        # Roll forward one transition step for all students at once.
                        s_next_prob = transition_probabilities_fn(
                            s_last,
                            betas,
                            etas,
                            gammas,
                        )  # (B, K, N)
                        skill_posteriors = s_next_prob.mean(1)  # (B, N)
                        q_skills = torch.bernoulli(s_next_prob)  # (B, K, N)

                        # Emission at T_fit for all students.
                        predicted_probs = self.model.mf_emission_probs(
                            q_skills,
                            a,
                            b,
                            c,
                            d,
                            loading,
                        ).mean(
                            1
                        )  # (B, R)

                    self.append_prediction_rows(
                        test_loader,
                        serialization_batch,
                        T_fit,
                        predicted_probs,
                        skill_posteriors=skill_posteriors,
                        student_parameters=student_parameters,
                    )

                    observed = evaluation_observed[:, T_fit]  # (B, R)
                    if not bool(observed.any()):
                        continue

                    obs_t = observations[:, T_fit].float()  # (B, R)
                    all_preds.append(predicted_probs[observed])
                    all_truth.append(obs_t[observed])

        # -- Aggregate metrics ----------------------------------------------
        if all_truth:
            y_true = torch.cat(all_truth, dim=0)
            y_pred = torch.cat(all_preds, dim=0)
        else:
            y_true = torch.empty(0, device=self.device)
            y_pred = torch.empty(0, device=self.device)
        self.metrics = compute_metrics(y_true, y_pred)
        t1 = time.time()

        logger.info("EM evaluation complete. Time: %.2fs", t1 - t0)
