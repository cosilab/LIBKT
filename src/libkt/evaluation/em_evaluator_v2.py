"""Autoregressive EM evaluation for CodeWorkoutS19 semantic rubrics."""

from __future__ import annotations

import logging
import time
from typing import Any

import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm

from ..config import ExperimentConfig
from ..data.dataset import testcase_rubric_mask
from ..inference.em_trainer_approx_v2 import LIBKTEMTrainerApprox
from ..model.dbn import LIBKTModel
from .em_evaluator import EMEvaluator
from .em_evaluator_code import save_evaluation_inputs
from .metrics import (
    compute_metrics,
    compute_solution_balanced_accuracy,
    compute_testcase_metrics,
)

logger = logging.getLogger(__name__)


class LIBKTEMEvaluator(EMEvaluator):
    """Evaluate semantic rubrics and the latent CodeWorkout solution choice.

    Historical observations are fitted with the same solution-aware EM engine
    used during training. Solution metrics infer the most likely solution from
    the average predicted score of the rubrics belonging to each solution.
    Rubric-score and joint metrics use the same ground-truth scores for the
    rubrics belonging to the ground-truth solution. The joint metric additionally
    counts every ground-truth rubric as incorrect when the inferred solution
    itself is incorrect.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        model: LIBKTModel,
        output_dir: str = "outputs",
        em_engine: LIBKTEMTrainerApprox | None = None,
    ) -> None:
        super().__init__(
            config,
            model,
            output_dir=output_dir,
            em_engine=em_engine,
        )

    def _build_em_engine(self) -> LIBKTEMTrainerApprox:
        return LIBKTEMTrainerApprox(
            self.config,
            self.model,
            output_dir=str(self.output_dir),
            num_particles=self.num_particles,
            resample_threshold=self.resample_threshold,
        )

    @staticmethod
    def _latest_question_metadata(metadata):
        """Keep only the dense tensors' last response per question/time."""
        if metadata is None:
            return None
        filtered = []
        for student_steps in metadata:
            filtered_steps = []
            for events in student_steps:
                latest_by_question = {}
                for event in events:
                    if not isinstance(event, dict):
                        continue
                    latest_by_question[str(event.get("question_id", ""))] = event
                filtered_steps.append(list(latest_by_question.values()))
            filtered.append(filtered_steps)
        return filtered

    def _predict_solution_records(
        self,
        states: torch.Tensor,
        observed: torch.Tensor,
        solution_indices: torch.Tensor,
        question_indices: torch.Tensor,
        rubric_solution_indices: torch.Tensor,
        rationality: torch.Tensor,
        predicted_rubric_scores: torch.Tensor | None = None,
    ) -> list[dict[str, Any]]:
        """Predict one solution for every observed question in a batch.

        Solution probabilities follow the training likelihood: each candidate's
        utility is its mean predicted rubric score for each particle. A
        rationality-scaled softmax turns those utilities into probabilities,
        which are then averaged over particles.
        """
        if states.ndim != 3:
            raise ValueError("states must have shape (batch, particles, skills).")
        if question_indices.ndim == 1:
            question_indices = question_indices.unsqueeze(0)
        if rubric_solution_indices.ndim == 1:
            rubric_solution_indices = rubric_solution_indices.unsqueeze(0)

        if predicted_rubric_scores is None:
            emission_parameters = self.model.get_emission_constrained()
            predicted_rubric_scores = self.model.mf_emission_probs(
                states,
                *emission_parameters,
            )
        expected_shape = (states.shape[0], states.shape[1], self.model.num_rubrics)
        if predicted_rubric_scores.shape != expected_shape:
            raise ValueError(
                "predicted_rubric_scores must have shape "
                f"{expected_shape}, got {tuple(predicted_rubric_scores.shape)}."
            )

        records: list[dict[str, Any]] = []

        for batch_index in range(states.shape[0]):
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
                active_question_rows = question_rows & active
                true_solutions = torch.unique(
                    solution_indices[batch_index][active_question_rows]
                )
                true_solutions = true_solutions[true_solutions.gt(0)]
                if true_solutions.numel() != 1:
                    raise ValueError(
                        "A CodeWorkout question/time step must have exactly one "
                        "ground-truth semantic solution."
                    )

                candidates = torch.unique(static_solutions[question_rows])
                candidates = candidates[candidates.gt(0)]
                candidates, _ = torch.sort(candidates)
                if candidates.numel() == 0:
                    continue

                solution_utilities = (
                    LIBKTEMTrainerApprox.solution_utilities_from_rubric_scores(
                        predicted_rubric_scores[batch_index],
                        question_rows,
                        static_solutions,
                        candidates,
                    )
                )
                candidate_probabilities = torch.softmax(
                    rationality[batch_index] * solution_utilities,
                    dim=-1,
                ).mean(dim=0)
                predicted_position = int(candidate_probabilities.argmax().item())
                predicted_solution = int(candidates[predicted_position].item())
                true_solution = int(true_solutions.item())

                records.append(
                    {
                        "batch_index": batch_index,
                        "question_index": int(question_index),
                        "true_solution": true_solution,
                        "predicted_solution": predicted_solution,
                        "predicted_probability": float(
                            candidate_probabilities[predicted_position].item()
                        ),
                        "true_rubric_mask": (
                            active_question_rows & static_solutions.eq(true_solution)
                        ),
                        "predicted_rubric_mask": (
                            active_question_rows
                            & static_solutions.eq(predicted_solution)
                        ),
                    }
                )

        return records

    @staticmethod
    def _solution_metrics(
        true_solutions: list[int],
        predicted_solutions: list[int],
    ) -> tuple[float, float, float, float]:
        """Return multiclass solution accuracy, macro precision/recall, and F1."""
        if not true_solutions:
            return 0.0, 0.0, 0.0, 0.0
        true_tensor = torch.tensor(true_solutions, dtype=torch.long)
        predicted_tensor = torch.tensor(predicted_solutions, dtype=torch.long)
        accuracy = float(true_tensor.eq(predicted_tensor).float().mean().item())
        precision = float(
            precision_score(
                true_tensor.numpy(),
                predicted_tensor.numpy(),
                average="macro",
                zero_division=0,
            )
        )
        recall = float(
            recall_score(
                true_tensor.numpy(),
                predicted_tensor.numpy(),
                average="macro",
                zero_division=0,
            )
        )
        f1 = float(
            f1_score(
                true_tensor.numpy(),
                predicted_tensor.numpy(),
                average="macro",
                zero_division=0,
            )
        )
        return accuracy, precision, recall, f1

    def _annotate_solution_predictions(
        self,
        loader: torch.utils.data.DataLoader,
        batch: dict[str, Any],
        time_step: int,
        records: list[dict[str, Any]],
        *,
        prediction_start: int,
    ) -> None:
        """Persist inferred solutions beside rubric predictions."""
        source_dataset = self._source_dataset(loader)
        if source_dataset is None or not records:
            return

        schema_dataset = source_dataset.dataset
        student_indices = batch["index"].detach().cpu().tolist()
        payloads: dict[tuple[str, str], dict[str, Any]] = {}
        for record in records:
            batch_index = int(record["batch_index"])
            question_index = int(record["question_index"])
            if not (0 <= batch_index < len(student_indices)) or not (
                0 <= question_index < len(schema_dataset.questions)
            ):
                continue
            student_index = int(student_indices[batch_index])
            uid = str(schema_dataset.students[student_index].student_id)
            question_id = str(schema_dataset.questions[question_index].id)
            payloads[(uid, question_id)] = {
                "source_question_id": question_id,
                "true_solution_index": int(record["true_solution"]),
                "predicted_solution_index": int(record["predicted_solution"]),
                "predicted_solution_probability": float(
                    record["predicted_probability"]
                ),
            }
            for key in ("solution_available", "available_solution_indices"):
                if key in record:
                    payloads[(uid, question_id)][key] = record[key]

        for prediction in self.predictions[prediction_start:]:
            payload = payloads.get(
                (
                    str(prediction.get("uid", "")),
                    str(prediction.get("source_question_id", "")),
                )
            )
            if payload is not None:
                prediction.update(
                    {
                        key: value
                        for key, value in payload.items()
                        if key != "source_question_id"
                    }
                )

        by_uid: dict[str, list[dict[str, Any]]] = {}
        for (uid, _), payload in payloads.items():
            by_uid.setdefault(uid, []).append(payload)
        for uid, solution_payloads in by_uid.items():
            student_record = self.student_predictions.get(uid)
            if student_record is None:
                continue
            matching_steps = [
                step
                for step in student_record.get("time_steps", [])
                if int(step.get("time_step", -1)) == int(time_step)
            ]
            if not matching_steps:
                continue
            step_payload = matching_steps[-1]
            step_payload["solution_predictions"] = solution_payloads
            if len(solution_payloads) == 1:
                step_payload.update(
                    {
                        key: value
                        for key, value in solution_payloads[0].items()
                        if key != "source_question_id"
                    }
                )
            solution_by_question = {
                item["source_question_id"]: item for item in solution_payloads
            }
            for rubric_score in step_payload.get("rubric_scores", []):
                solution_payload = solution_by_question.get(
                    str(rubric_score.get("source_question_id", ""))
                )
                if solution_payload is None:
                    continue
                rubric_score.update(
                    {
                        key: value
                        for key, value in solution_payload.items()
                        if key != "source_question_id"
                    }
                )

    def initialize_eval_student_transition_parameters(
        self,
        loader: torch.utils.data.DataLoader,
    ) -> None:
        """Initialize transitions and rationality from training-student means."""
        super().initialize_eval_student_transition_parameters(loader)
        if not hasattr(self.model, "get_solution_rationality"):
            return

        eval_indices = self._loader_student_indices(loader)
        train_indices = self._resolve_train_student_indices(loader)
        if not eval_indices or not train_indices:
            return
        train_set = set(train_indices)
        targets = [index for index in eval_indices if index not in train_set]
        if not targets:
            return

        device = torch.device(self.config.training.device)
        train_tensor = torch.tensor(train_indices, device=device, dtype=torch.long)
        with torch.no_grad():
            mean_rationality = self.model.get_solution_rationality(train_tensor).mean()
            eps = torch.finfo(mean_rationality.dtype).eps
            raw_mean = torch.log(torch.expm1(mean_rationality.clamp_min(eps)))
            for student_index in targets:
                parameter = self.model.transition_models[
                    int(student_index)
                ].solution_rationality
                parameter.copy_(
                    raw_mean.to(device=parameter.device, dtype=parameter.dtype)
                )

    def evaluate(self, test_loader: torch.utils.data.DataLoader) -> None:
        """Run autoregressive evaluation against selected semantic rubrics."""
        tc = self.config.training
        em_engine = self.em_engine or self._build_em_engine()
        if not isinstance(em_engine, LIBKTEMTrainerApprox):
            raise TypeError("CodeWorkout evaluation requires LIBKTEMTrainerApprox.")

        logger.info(
            "Starting LIBKT EM evaluation (particles=%d, test_epochs=%d).",
            self.num_particles,
            tc.test_num_epochs,
        )

        start_time = time.time()
        rubric_predictions: list[torch.Tensor] = []
        shared_truth: list[torch.Tensor] = []
        true_solutions: list[int] = []
        predicted_solutions: list[int] = []
        joint_predictions: list[torch.Tensor] = []
        testcase_truth: list[torch.Tensor] = []
        testcase_predictions: list[torch.Tensor] = []
        code_generation_records: list[dict[str, Any]] = []
        self.predictions = []
        self.student_predictions = {}
        self.initialize_eval_student_transition_parameters(test_loader)

        for batch in tqdm(test_loader, desc="Evaluating (LIBKT EM)"):
            indices = batch["index"].to(self.device)
            observations = batch["observations"].to(self.device)
            mask = batch["mask"].to(self.device)
            length = batch["length"].to(self.device)
            solution_indices, question_indices, rubric_solutions = (
                em_engine._required_solution_tensors(batch, self.device)
            )

            scored_all = em_engine.scored_rubric_mask(
                ~mask,
                solution_indices,
                rubric_solutions,
            )
            testcase_all = testcase_rubric_mask(
                scored_all,
                batch.get("rubric_is_testcase"),
            )
            serialization_batch = dict(batch)
            serialization_batch["mask"] = (~scored_all).detach().cpu()
            serialization_batch["metadata"] = self._latest_question_metadata(
                batch.get("metadata")
            )

            max_length = int(length.max().item())
            batch_size = observations.shape[0]

            for fit_time in range(1, max_length):
                fit_batch = {
                    "index": indices,
                    "observations": observations[:, :fit_time],
                    "mask": mask[:, :fit_time],
                    "length": torch.clamp(length, max=fit_time),
                    "metadata": batch.get("metadata"),
                    "solution_indices": solution_indices[:, :fit_time],
                    "rubric_question_indices": question_indices,
                    "rubric_solution_indices": rubric_solutions,
                }

                parameters = list(self.model.get_transition_parameters(indices))
                optimizer = torch.optim.Adam(
                    parameters,
                    lr=tc.test_learning_rate,
                )
                scheduler = None
                decay = float(getattr(tc, "test_learning_rate_decay_gamma", 1.0))
                if decay < 1.0:
                    scheduler = torch.optim.lr_scheduler.ExponentialLR(
                        optimizer,
                        gamma=decay,
                    )

                for _ in range(tc.test_num_epochs):
                    sampled_trajectories = em_engine.e_step(fit_batch)
                    em_engine.m_step(
                        fit_batch,
                        sampled_trajectories,
                        optimizer,
                        scheduler,
                    )

                with torch.no_grad():
                    a, b, c, d, loading = self.model.get_emission_constrained()
                    priors, betas, etas, gammas = self.model.get_students_constrained(
                        indices
                    )
                    rationality = self.model.get_solution_rationality(indices)
                    student_parameters = self.format_student_parameters(
                        priors,
                        betas,
                        etas,
                        gammas,
                    )
                    for row, value in enumerate(rationality):
                        student_parameters[row]["solution_rationality"] = float(
                            value.item()
                        )

                    sampled_trajectories = em_engine.e_step(fit_batch)
                    packed_samples = em_engine._pack_sampled_trajectories(
                        sampled_trajectories
                    )
                    fit_length = torch.clamp(length, max=fit_time).to(torch.long)
                    safe_last_index = torch.clamp(fit_length - 1, min=0)
                    row_index = torch.arange(batch_size, device=self.device)
                    last_state = packed_samples[
                        row_index,
                        :,
                        safe_last_index,
                        :,
                    ]

                    next_probability = em_engine._transition_probabilities(
                        last_state,
                        betas,
                        etas,
                        gammas,
                    )
                    skill_posteriors = next_probability.mean(dim=1)
                    next_state = torch.bernoulli(next_probability)
                    particle_rubric_scores = self.model.mf_emission_probs(
                        next_state,
                        a,
                        b,
                        c,
                        d,
                        loading,
                    )
                    latent_probabilities = particle_rubric_scores.mean(dim=1)
                    predicted_probabilities = self.model.observation_probabilities(
                        latent_probabilities
                    )

                    observed = ~mask[:, fit_time, :]
                    truth = observations[:, fit_time, :].float()
                    solution_records = self._predict_solution_records(
                        next_state,
                        observed,
                        solution_indices[:, fit_time, :],
                        question_indices,
                        rubric_solutions,
                        rationality,
                        particle_rubric_scores,
                    )
                    prediction_start = len(self.predictions)
                    self.append_prediction_rows(
                        test_loader,
                        serialization_batch,
                        fit_time,
                        predicted_probabilities,
                        skill_posteriors=skill_posteriors,
                        student_parameters=student_parameters,
                        latent_probs=(
                            latent_probabilities
                            if hasattr(self.model, "observation_noise_state")
                            else None
                        ),
                    )
                    self._annotate_solution_predictions(
                        test_loader,
                        serialization_batch,
                        fit_time,
                        solution_records,
                        prediction_start=prediction_start,
                    )
                    testcase_at_time = testcase_all[:, fit_time, :]
                    if bool(testcase_at_time.any()):
                        testcase_truth.append(truth[testcase_at_time])
                        testcase_predictions.append(
                            predicted_probabilities[testcase_at_time]
                        )
                    for record in solution_records:
                        code_record = self._code_generation_record(
                            test_loader,
                            batch,
                            fit_time,
                            record,
                            latent_probabilities,
                            skill_posteriors,
                        )
                        if code_record is not None:
                            if hasattr(self.model, "observation_noise_state"):
                                code_record["observation_noise_epsilon"] = (
                                    self.model.epsilon
                                )
                                code_record["rubric_probability_target"] = (
                                    "latent_outcome"
                                )
                            code_generation_records.append(code_record)
                        true_solution = int(record["true_solution"])
                        predicted_solution = int(record["predicted_solution"])
                        true_solutions.append(true_solution)
                        predicted_solutions.append(predicted_solution)

                        true_mask = record["true_rubric_mask"]
                        batch_index = int(record["batch_index"])
                        true_scores = truth[batch_index, true_mask]
                        shared_truth.append(true_scores)
                        rubric_predictions.append(
                            predicted_probabilities[batch_index, true_mask]
                        )
                        if predicted_solution != true_solution:
                            # A wrong solution predicts zero for each rubric
                            # belonging to the ground-truth solution.
                            joint_predictions.append(torch.zeros_like(true_scores))
                            continue

                        joint_predictions.append(
                            predicted_probabilities[batch_index, true_mask]
                        )

        if shared_truth:
            y_true = torch.cat(shared_truth)
            y_pred = torch.cat(rubric_predictions)
            joint_y_pred = torch.cat(joint_predictions)
        else:
            y_true = torch.empty(0, device=self.device)
            y_pred = torch.empty(0, device=self.device)
            joint_y_pred = torch.empty(0, device=self.device)

        self.metrics = compute_metrics(y_true, y_pred, verbose=False)
        if hasattr(self.model, "observation_noise_state"):
            self.metrics["observation_noise_epsilon"] = self.model.epsilon
            self.metrics["rubric_prediction_target"] = "graded_observation"
        if bool(getattr(tc, "include_testcase_scores", False)):
            if not testcase_truth:
                raise ValueError(
                    "include_testcase_scores=True, but evaluation found no "
                    "autoregressive testcase targets. Check that converted "
                    "responses contain 'testcase_rubric_scores', and that "
                    "testcase targets occur after the first time step."
                )
            testcase_y_true = torch.cat(testcase_truth)
            testcase_y_pred = torch.cat(testcase_predictions)
            self.metrics.update(
                compute_testcase_metrics(testcase_y_true, testcase_y_pred)
            )
            self.metrics["testcase_count"] = int(testcase_y_true.numel())
        solution_accuracy, solution_precision, solution_recall, solution_f1 = (
            self._solution_metrics(
                true_solutions,
                predicted_solutions,
            )
        )
        joint_metrics = compute_metrics(y_true, joint_y_pred, verbose=False)
        self.metrics.update(
            {
                "solution_accuracy": solution_accuracy,
                "solution_balanced_accuracy": compute_solution_balanced_accuracy(
                    true_solutions, predicted_solutions
                ),
                "solution_precision": solution_precision,
                "solution_recall": solution_recall,
                "solution_f1": solution_f1,
                "joint_accuracy": joint_metrics["accuracy"],
                "joint_balanced_accuracy": joint_metrics["balanced_accuracy"],
                "joint_precision": joint_metrics.get("precision", 0.0),
                "joint_recall": joint_metrics.get("recall", 0.0),
                "joint_f1": joint_metrics["f1"],
                "joint_auc": joint_metrics["auc"],
            }
        )
        save_evaluation_inputs(code_generation_records, self.output_dir)
        logger.info(
            "Prediction Metrics — Acc: %.4f | BAcc: %.4f | AUC: %.4f | "
            "Precision: %.4f | Recall: %.4f | F1: %.4f | LogLoss: %.4f",
            self.metrics["accuracy"],
            self.metrics["balanced_accuracy"],
            self.metrics["auc"],
            self.metrics.get("precision", 0.0),
            self.metrics.get("recall", 0.0),
            self.metrics["f1"],
            self.metrics["log_loss"],
        )
        logger.info(
            "Solution Metrics — Acc: %.4f | BAcc: %.4f | Precision: %.4f | "
            "Recall: %.4f | F1: %.4f",
            self.metrics["solution_accuracy"],
            self.metrics["solution_balanced_accuracy"],
            self.metrics["solution_precision"],
            self.metrics["solution_recall"],
            self.metrics["solution_f1"],
        )
        logger.info(
            "Joint Metrics — Acc: %.4f | BAcc: %.4f | AUC: %.4f | "
            "Precision: %.4f | Recall: %.4f | F1: %.4f",
            self.metrics["joint_accuracy"],
            self.metrics["joint_balanced_accuracy"],
            self.metrics["joint_auc"],
            self.metrics["joint_precision"],
            self.metrics["joint_recall"],
            self.metrics["joint_f1"],
        )
        if bool(getattr(tc, "include_testcase_scores", False)):
            logger.info(
                "Testcase Metrics — Acc: %.4f | AUC: %.4f | Precision: %.4f | "
                "Recall: %.4f | F1: %.4f",
                self.metrics["testcase_accuracy"],
                self.metrics["testcase_auc"],
                self.metrics["testcase_precision"],
                self.metrics["testcase_recall"],
                self.metrics["testcase_f1"],
            )
        logger.info(
            "LIBKT EM evaluation complete. Time: %.2fs",
            time.time() - start_time,
        )


__all__ = ["LIBKTEMEvaluator"]
