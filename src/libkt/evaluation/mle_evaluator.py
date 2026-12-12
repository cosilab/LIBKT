"""Maximum-likelihood evaluator for LIBKT."""

from __future__ import annotations

import logging
import time
from typing import Any

import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm

from ..data.dataset import testcase_rubric_mask
from ..model.baselines.irt import ItemResponseTheory
from .em_evaluator_code import save_evaluation_inputs
from .evaluator import Evaluator
from .metrics import (
    compute_metrics,
    compute_solution_balanced_accuracy,
    compute_testcase_metrics,
)

logger = logging.getLogger(__name__)


class MLEEvaluator(Evaluator):
    """Autoregressive maximum-likelihood evaluator for LIBKT."""

    def _uses_libkt_prediction_api(self) -> bool:
        """Whether the model exposes LIBKT's DBN prediction helpers."""
        return all(
            hasattr(self.model, name)
            for name in (
                "get_emission_constrained",
                "get_students_constrained",
                "mf_transition",
                "mf_emission_probs",
            )
        )

    @staticmethod
    def _predict_solution_records(
        predicted_rubric_scores: torch.Tensor,
        observed: torch.Tensor,
        solution_indices: torch.Tensor,
        question_indices: torch.Tensor,
        rubric_solution_indices: torch.Tensor,
        rationality: torch.Tensor | None = None,
    ) -> list[dict[str, Any]]:
        """Predict one semantic solution for each observed question.

        Candidate utility is the average predicted probability of its rubrics.
        The ``_tau`` models scale utilities with the student's learned positive
        rationality, matching their training likelihood. Other models use 1.
        """
        if predicted_rubric_scores.ndim != 2:
            raise ValueError(
                "predicted_rubric_scores must have shape (batch, rubrics)."
            )
        if observed.shape != predicted_rubric_scores.shape:
            raise ValueError(
                "observed and predicted_rubric_scores must have matching shapes."
            )
        if solution_indices.shape != predicted_rubric_scores.shape:
            raise ValueError(
                "solution_indices and predicted_rubric_scores must have "
                "matching shapes."
            )
        if question_indices.ndim == 1:
            question_indices = question_indices.unsqueeze(0)
        if rubric_solution_indices.ndim == 1:
            rubric_solution_indices = rubric_solution_indices.unsqueeze(0)
        learned_rationality = rationality is not None
        if rationality is None:
            rationality = predicted_rubric_scores.new_ones(
                predicted_rubric_scores.shape[0]
            )
        else:
            rationality = rationality.to(predicted_rubric_scores).flatten()
            if rationality.numel() != predicted_rubric_scores.shape[0]:
                raise ValueError("rationality must contain one value per batch row.")

        records: list[dict[str, Any]] = []
        batch_size = predicted_rubric_scores.shape[0]
        for batch_index in range(batch_size):
            static_questions = question_indices[
                min(batch_index, question_indices.shape[0] - 1)
            ].to(predicted_rubric_scores.device)
            static_solutions = rubric_solution_indices[
                min(batch_index, rubric_solution_indices.shape[0] - 1)
            ].to(predicted_rubric_scores.device)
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
                        "A question/time step must have exactly one "
                        "ground-truth semantic solution."
                    )

                candidates = torch.unique(static_solutions[question_rows])
                candidates = candidates[candidates.gt(0)]
                candidates, _ = torch.sort(candidates)
                if candidates.numel() == 0:
                    continue

                utilities = []
                valid_candidates = []
                for candidate in candidates.tolist():
                    candidate_rows = question_rows & static_solutions.eq(int(candidate))
                    if not bool(candidate_rows.any()):
                        continue
                    utilities.append(
                        predicted_rubric_scores[batch_index, candidate_rows].mean()
                    )
                    valid_candidates.append(int(candidate))
                if not utilities:
                    continue

                candidate_probabilities = torch.softmax(
                    rationality[batch_index] * torch.stack(utilities),
                    dim=0,
                )
                predicted_position = int(candidate_probabilities.argmax().item())
                predicted_solution = valid_candidates[predicted_position]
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
                    }
                )
                if learned_rationality:
                    records[-1]["solution_rationality"] = float(
                        rationality[batch_index].item()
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

    def initialize_eval_student_transition_parameters(
        self,
        loader: torch.utils.data.DataLoader,
    ) -> None:
        """Initialize held-out τ values from training students before adaptation."""
        super().initialize_eval_student_transition_parameters(loader)
        if not getattr(self.model, "train_solution_rationality", False):
            return
        train_indices = self._resolve_train_student_indices(loader)
        train_set = set(train_indices)
        target_indices = [
            index
            for index in self._loader_student_indices(loader)
            if index not in train_set
        ]
        self.model.initialize_solution_rationality_from_mean(
            train_indices, target_indices
        )

    def _annotate_solution_predictions(
        self,
        loader: torch.utils.data.DataLoader,
        batch: dict[str, Any],
        prediction_start: int,
        solution_records: list[dict[str, Any]],
    ) -> None:
        """Add inferred solution information to newly serialized rubric rows."""
        if not solution_records:
            return
        source_dataset = self._source_dataset(loader)
        if source_dataset is None:
            return

        schema_dataset = source_dataset.dataset
        student_indices = batch["index"].detach().cpu().tolist()
        annotations: dict[tuple[str, str], dict[str, Any]] = {}
        for record in solution_records:
            batch_index = int(record["batch_index"])
            question_index = int(record["question_index"])
            if batch_index >= len(student_indices) or question_index >= len(
                schema_dataset.questions
            ):
                continue
            student_index = int(student_indices[batch_index])
            uid = str(schema_dataset.students[student_index].student_id)
            question_id = str(schema_dataset.questions[question_index].id)
            annotations[(uid, question_id)] = {
                "predicted_solution": int(record["predicted_solution"]),
                "predicted_solution_probability": float(
                    record["predicted_probability"]
                ),
            }
            if "solution_rationality" in record:
                annotations[(uid, question_id)]["solution_rationality"] = float(
                    record["solution_rationality"]
                )

        for prediction in self.predictions[prediction_start:]:
            annotation = annotations.get(
                (
                    str(prediction.get("uid", "")),
                    str(prediction.get("source_question_id", "")),
                )
            )
            if annotation is not None:
                prediction.update(annotation)

    def evaluate(self, test_loader: torch.utils.data.DataLoader) -> None:
        """Run the full MLE evaluation loop."""
        tc = self.config.training

        logger.info(
            "Starting evaluation(method=%s).",
            tc.method,
        )

        t0 = time.time()
        all_preds: list[torch.Tensor] = []
        all_truth: list[torch.Tensor] = []
        true_solutions: list[int] = []
        predicted_solutions: list[int] = []
        joint_truth: list[torch.Tensor] = []
        joint_predictions: list[torch.Tensor] = []
        testcase_truth: list[torch.Tensor] = []
        testcase_predictions: list[torch.Tensor] = []
        code_generation_records: list[dict[str, Any]] = []
        self.predictions = []
        self.student_predictions = {}
        self.initialize_eval_student_transition_parameters(test_loader)
        uses_libkt_prediction_api = self._uses_libkt_prediction_api()
        is_irt = isinstance(self.model, ItemResponseTheory)

        for batch in tqdm(test_loader, desc="Evaluating"):
            max_length = int(batch["length"].max().item())
            evaluation_observed = self.evaluation_observed_mask(batch)
            prediction_batch = dict(batch)
            prediction_batch["mask"] = ~evaluation_observed
            parameters = list(self.model.get_transition_parameters(batch["index"]))
            optimizer = (
                torch.optim.Adam(parameters, lr=tc.test_learning_rate)
                if parameters
                else None
            )
            scheduler = None
            test_decay_gamma = float(getattr(tc, "test_learning_rate_decay_gamma", 1.0))
            if optimizer is not None and test_decay_gamma < 1.0:
                scheduler = torch.optim.lr_scheduler.ExponentialLR(
                    optimizer,
                    gamma=test_decay_gamma,
                )

            for t_fit in range(1, max_length):
                if optimizer is not None:
                    for _ in range(tc.test_num_epochs):
                        optimizer.zero_grad()
                        optim_ll, *_ = self.model.forward(
                            **prediction_batch,
                            max_t=t_fit,
                        )
                        if not optim_ll.requires_grad:
                            continue
                        (-optim_ll).backward()
                        optimizer.step()
                        if scheduler is not None:
                            scheduler.step()

                with torch.no_grad():
                    prediction_start = len(self.predictions)
                    skill_posteriors = None
                    if uses_libkt_prediction_api:
                        _, _, q_previous = self.model.forward(
                            **prediction_batch,
                            max_t=t_fit,
                        )
                        a, b, c, d, loading = self.model.get_emission_constrained()
                        priors, betas, etas, gammas = (
                            self.model.get_students_constrained(batch["index"])
                        )
                        q_skills = self.model.mf_transition(
                            q_previous,
                            betas,
                            etas,
                            gammas,
                        )
                        skill_posteriors = q_skills
                        pred_t = self.model.mf_emission_probs(
                            q_skills,
                            a,
                            b,
                            c,
                            d,
                            loading,
                        )
                        student_parameters = self.format_student_parameters(
                            priors,
                            betas,
                            etas,
                            gammas,
                        )
                        self.append_prediction_rows(
                            test_loader,
                            prediction_batch,
                            t_fit,
                            pred_t,
                            skill_posteriors=q_skills,
                            student_parameters=student_parameters,
                        )
                    else:
                        _, all_p_emit, student_state = self.model.forward(
                            **prediction_batch,
                            max_t=t_fit + 1,
                        )
                        pred_t = all_p_emit[t_fit]
                        if is_irt:
                            # IRT fits unbounded abilities; the shared generation
                            # prompt represents skill state on the [0, 1] scale.
                            skill_posteriors = torch.sigmoid(student_state)
                        student_parameters = None
                        if getattr(self.model, "train_solution_rationality", False):
                            student_parameters = [
                                {"solution_rationality": float(value)}
                                for value in self.model.get_solution_rationality(
                                    batch["index"]
                                )
                            ]
                        self.append_prediction_rows(
                            test_loader,
                            prediction_batch,
                            t_fit,
                            pred_t,
                            skill_posteriors=skill_posteriors,
                            student_parameters=student_parameters,
                        )

                    solution_records: list[dict[str, Any]] = []
                    required_solution_keys = (
                        "solution_indices",
                        "rubric_question_indices",
                        "rubric_solution_indices",
                    )
                    if all(key in batch for key in required_solution_keys):
                        rationality = None
                        if getattr(self.model, "train_solution_rationality", False):
                            rationality = self.model.get_solution_rationality(
                                batch["index"]
                            )
                        solution_records = self._predict_solution_records(
                            pred_t,
                            ~batch["mask"][:, t_fit].to(pred_t.device).bool(),
                            batch["solution_indices"][:, t_fit]
                            .to(pred_t.device)
                            .long(),
                            batch["rubric_question_indices"],
                            batch["rubric_solution_indices"],
                            rationality=rationality,
                        )
                    self._annotate_solution_predictions(
                        test_loader,
                        batch,
                        prediction_start,
                        solution_records,
                    )
                    if skill_posteriors is not None:
                        for record in solution_records:
                            code_record = self._code_generation_record(
                                test_loader,
                                batch,
                                t_fit,
                                record,
                                pred_t,
                                skill_posteriors,
                            )
                            if code_record is not None:
                                code_generation_records.append(code_record)

                    observed = evaluation_observed[:, t_fit].to(pred_t.device)
                    testcase_observed = testcase_rubric_mask(
                        observed,
                        batch.get("rubric_is_testcase"),
                    )
                    semantic_observed = observed & ~testcase_observed
                    if not bool(observed.any()):
                        continue

                    obs_t = batch["observations"][:, t_fit].float().to(pred_t.device)
                    if bool(semantic_observed.any()):
                        all_preds.append(pred_t[semantic_observed])
                        all_truth.append(obs_t[semantic_observed])
                    if bool(testcase_observed.any()):
                        testcase_predictions.append(pred_t[testcase_observed])
                        testcase_truth.append(obs_t[testcase_observed])
                    for record in solution_records:
                        true_solution = int(record["true_solution"])
                        predicted_solution = int(record["predicted_solution"])
                        true_solutions.append(true_solution)
                        predicted_solutions.append(predicted_solution)

                        batch_index = int(record["batch_index"])
                        true_mask = record["true_rubric_mask"]
                        true_scores = obs_t[batch_index, true_mask]
                        joint_truth.append(true_scores)
                        if predicted_solution != true_solution:
                            joint_predictions.append(torch.zeros_like(true_scores))
                        else:
                            joint_predictions.append(pred_t[batch_index, true_mask])

        if all_truth:
            y_true = torch.cat(all_truth, dim=0)
            y_pred = torch.cat(all_preds, dim=0)
        else:
            device = getattr(self.model, "device", torch.device("cpu"))
            y_true = torch.empty(0, device=device)
            y_pred = torch.empty(0, device=device)
        self.metrics = compute_metrics(y_true, y_pred)
        if bool(getattr(tc, "include_testcase_scores", False)):
            if testcase_truth:
                testcase_y_true = torch.cat(testcase_truth, dim=0)
                testcase_y_pred = torch.cat(testcase_predictions, dim=0)
            else:
                testcase_y_true = torch.empty(0, device=y_true.device)
                testcase_y_pred = torch.empty(0, device=y_pred.device)
            self.metrics.update(
                compute_testcase_metrics(testcase_y_true, testcase_y_pred)
            )
        if true_solutions:
            solution_accuracy, solution_precision, solution_recall, solution_f1 = (
                self._solution_metrics(
                    true_solutions,
                    predicted_solutions,
                )
            )
            joint_metrics = compute_metrics(
                torch.cat(joint_truth),
                torch.cat(joint_predictions),
                verbose=False,
            )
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
                    "joint_precision": joint_metrics["precision"],
                    "joint_recall": joint_metrics["recall"],
                    "joint_f1": joint_metrics["f1"],
                    "joint_auc": joint_metrics["auc"],
                }
            )
        if is_irt or uses_libkt_prediction_api:
            save_evaluation_inputs(code_generation_records, self.output_dir)
        t1 = time.time()

        logger.info("Evaluation complete. Time: %.2fs", t1 - t0)
