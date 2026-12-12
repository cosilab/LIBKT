"""Most-frequent-label baseline for rubric prediction.

The baseline has no learned parameters.  Its fitting pass records:

* one global majority label over all scored training rubric observations; and
* the solution indices observed for every question represented in training.

Evaluation uses the fixed rubric statistic and samples uniformly from the
solutions available for each held-out question.  It reports the same rubric,
solution, joint, and optional testcase metrics as the other LIBKT baselines.
"""

from __future__ import annotations

import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score

from ...data.dataset import scored_rubric_mask, testcase_rubric_mask
from ...evaluation.evaluator import Evaluator
from ...evaluation.metrics import (
    compute_metrics,
    compute_solution_balanced_accuracy,
    compute_testcase_metrics,
)
from ...inference.trainer import Trainer

logger = logging.getLogger(__name__)


def _smallest_mode(counts: Counter[int]) -> int:
    """Return the most frequent key, resolving ties to the smaller label."""
    if not counts:
        raise ValueError("Cannot compute a majority label from empty counts.")
    highest_count = max(counts.values())
    return min(label for label, count in counts.items() if count == highest_count)


class MajorityBaseline(nn.Module):
    """A parameter-free majority classifier fitted on the training split."""

    def __init__(
        self,
        *,
        num_rubrics: int,
        device: str | torch.device = "cpu",
        **_: Any,
    ) -> None:
        super().__init__()
        self.num_rubrics = int(num_rubrics)
        self.register_buffer("_device_anchor", torch.empty(0, device=device))

        self.rubric_counts: Counter[int] = Counter()
        self.majority_rubric_label: int | None = None
        self.solution_counts: dict[str, Counter[int]] = {}
        self.majority_solution_by_question: dict[str, int] = {}
        self.global_solution_counts: Counter[int] = Counter()
        self.global_majority_solution: int | None = None
        self.fitted = False

    @staticmethod
    def _training_targets(batch: dict[str, Any]) -> torch.Tensor:
        """Return all supervised rubric targets from one training batch."""
        observed = scored_rubric_mask(
            ~batch["mask"].bool(),
            batch.get("solution_indices"),
            batch.get("rubric_solution_indices"),
        )
        return batch["observations"][observed].detach().cpu().long()

    @staticmethod
    def _iter_solution_events(batch: dict[str, Any]) -> Iterable[tuple[str, int]]:
        """Yield one positive ``(question_id, solution_index)`` per response."""
        for student_steps in batch.get("metadata") or []:
            for events_at_t in student_steps:
                for event in events_at_t:
                    if not isinstance(event, dict):
                        continue
                    question_id = str(event.get("question_id", ""))
                    solution_index = event.get("solution_index")
                    if not question_id or solution_index is None:
                        continue
                    solution_index = int(solution_index)
                    if solution_index > 0:
                        yield question_id, solution_index

    def fit(self, train_loader: torch.utils.data.DataLoader) -> None:
        """Compute fixed majority statistics from the training split once."""
        rubric_counts: Counter[int] = Counter()
        solution_counts: defaultdict[str, Counter[int]] = defaultdict(Counter)
        global_solution_counts: Counter[int] = Counter()

        for batch in train_loader:
            targets = self._training_targets(batch)
            invalid = targets[(targets != 0) & (targets != 1)]
            if invalid.numel():
                raise ValueError(
                    "Majority baseline expects binary rubric scores, but found "
                    f"{sorted(set(invalid.tolist()))}."
                )
            rubric_counts.update(int(value) for value in targets.tolist())

            for question_id, solution_index in self._iter_solution_events(batch):
                solution_counts[question_id][solution_index] += 1
                global_solution_counts[solution_index] += 1

        if not rubric_counts:
            raise ValueError(
                "The training split contains no scored rubric observations for "
                "the Majority baseline."
            )

        self.rubric_counts = rubric_counts
        self.majority_rubric_label = _smallest_mode(rubric_counts)
        self.solution_counts = {
            question_id: Counter(counts)
            for question_id, counts in solution_counts.items()
        }
        self.majority_solution_by_question = {
            question_id: _smallest_mode(counts)
            for question_id, counts in self.solution_counts.items()
        }
        self.global_solution_counts = global_solution_counts
        self.global_majority_solution = (
            _smallest_mode(global_solution_counts) if global_solution_counts else None
        )
        self.fitted = True

        logger.info(
            "Majority statistics fitted: rubric label=%d from counts %s; "
            "%d question-specific solution inventories.",
            self.majority_rubric_label,
            dict(sorted(self.rubric_counts.items())),
            len(self.majority_solution_by_question),
        )

    def predict_rubric_probabilities(
        self,
        batch_size: int,
        *,
        device: torch.device | str,
    ) -> torch.Tensor:
        """Return hard majority-label probabilities for a batch."""
        self._require_fitted()
        return torch.full(
            (int(batch_size), self.num_rubrics),
            float(self.majority_rubric_label),
            dtype=torch.float32,
            device=device,
        )

    def _solution_candidates(
        self,
        question_id: str,
        available_solutions: Iterable[int] | None = None,
    ) -> list[int]:
        """Return sorted positive candidates for one solution prediction."""
        if available_solutions is not None:
            return sorted(
                {int(solution) for solution in available_solutions if int(solution) > 0}
            )

        counts = self.solution_counts.get(str(question_id))
        if not counts:
            counts = self.global_solution_counts
        return sorted(int(solution) for solution in counts if int(solution) > 0)

    def predict_solution(
        self,
        question_id: str,
        available_solutions: Iterable[int] | None = None,
    ) -> int | None:
        """Choose uniformly from the solutions available for a question."""
        self._require_fitted()
        candidates = self._solution_candidates(
            question_id,
            available_solutions,
        )
        return random.choice(candidates) if candidates else None

    def solution_probability(
        self,
        question_id: str,
        solution_index: int,
        available_solutions: Iterable[int] | None = None,
    ) -> float:
        """Return the probability assigned by uniform solution sampling."""
        self._require_fitted()
        candidates = self._solution_candidates(
            question_id,
            available_solutions,
        )
        if int(solution_index) not in candidates:
            return 0.0
        return 1.0 / len(candidates)

    def _require_fitted(self) -> None:
        if not self.fitted or self.majority_rubric_label is None:
            raise RuntimeError(
                "Majority baseline has not been fitted on a training loader."
            )

    def statistics(self) -> dict[str, Any]:
        """Return JSON-safe fitted statistics."""
        self._require_fitted()
        return {
            "rubric_counts": {
                str(label): int(count)
                for label, count in sorted(self.rubric_counts.items())
            },
            "majority_rubric_label": int(self.majority_rubric_label),
            "solution_counts_by_question": {
                question_id: {
                    str(solution): int(count)
                    for solution, count in sorted(counts.items())
                }
                for question_id, counts in sorted(self.solution_counts.items())
            },
            "majority_solution_by_question": dict(
                sorted(self.majority_solution_by_question.items())
            ),
            "global_solution_counts": {
                str(solution): int(count)
                for solution, count in sorted(self.global_solution_counts.items())
            },
            "global_majority_solution": self.global_majority_solution,
        }

    def save_parameters(self, output_dir: str | Path) -> None:
        """Persist the frequency statistics used by the baseline."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        with (output_path / "majority_statistics.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(self.statistics(), file, indent=2)
            file.write("\n")


class MajorityTrainer(Trainer):
    """Trainer adapter whose only operation is counting training labels."""

    model: MajorityBaseline

    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        valid_loader: torch.utils.data.DataLoader | None = None,
        skills: list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        del valid_loader, skills
        self.model.fit(train_loader)
        self.history = [{"fit": "frequency_counts", **self.model.statistics()}]
        return self.history


class MajorityEvaluator(Evaluator):
    """Evaluate Majority rubric and random-solution predictions."""

    model: MajorityBaseline

    @staticmethod
    def _solution_metrics(
        true_solutions: list[int],
        predicted_solutions: list[int],
    ) -> tuple[float, float, float, float]:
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

    def _solution_records(
        self,
        test_loader: torch.utils.data.DataLoader,
        batch: dict[str, Any],
        time_step: int,
        evaluation_observed: torch.Tensor,
    ) -> list[dict[str, Any]]:
        required = (
            "solution_indices",
            "rubric_question_indices",
            "rubric_solution_indices",
        )
        if not all(key in batch for key in required):
            return []

        source_dataset = self._source_dataset(test_loader)
        if source_dataset is None:
            return []
        questions = source_dataset.dataset.questions

        solution_indices = batch["solution_indices"][:, time_step].long()
        question_indices = batch["rubric_question_indices"].long()
        rubric_solution_indices = batch["rubric_solution_indices"].long()
        if question_indices.ndim == 1:
            question_indices = question_indices.unsqueeze(0)
        if rubric_solution_indices.ndim == 1:
            rubric_solution_indices = rubric_solution_indices.unsqueeze(0)

        records: list[dict[str, Any]] = []
        for batch_index in range(solution_indices.shape[0]):
            static_questions = question_indices[
                min(batch_index, question_indices.shape[0] - 1)
            ]
            static_solutions = rubric_solution_indices[
                min(batch_index, rubric_solution_indices.shape[0] - 1)
            ]
            active = evaluation_observed[batch_index] & solution_indices[
                batch_index
            ].gt(0)

            for question_index in torch.unique(static_questions[active]).tolist():
                question_index = int(question_index)
                if question_index < 0 or question_index >= len(questions):
                    continue
                question_rows = static_questions.eq(question_index)
                active_question_rows = question_rows & active
                true_values = torch.unique(
                    solution_indices[batch_index][active_question_rows]
                )
                true_values = true_values[true_values.gt(0)]
                if true_values.numel() != 1:
                    raise ValueError(
                        "A question/time step must have exactly one positive "
                        "ground-truth semantic solution."
                    )

                candidates = torch.unique(static_solutions[question_rows])
                candidates = candidates[candidates.gt(0)]
                candidates, _ = torch.sort(candidates)
                if candidates.numel() == 0:
                    continue

                question_id = str(questions[question_index].id)
                candidate_values = [int(value) for value in candidates.tolist()]
                predicted_solution = self.model.predict_solution(
                    question_id,
                    candidate_values,
                )
                if predicted_solution not in candidate_values:
                    logger.warning(
                        "No random solution available for question %s; using the "
                        "smallest valid solution %d.",
                        question_id,
                        candidate_values[0],
                    )
                    predicted_solution = candidate_values[0]

                true_solution = int(true_values.item())
                records.append(
                    {
                        "batch_index": batch_index,
                        "question_id": question_id,
                        "true_solution": true_solution,
                        "predicted_solution": int(predicted_solution),
                        "predicted_probability": self.model.solution_probability(
                            question_id,
                            int(predicted_solution),
                            candidate_values,
                        ),
                        "true_rubric_mask": (
                            active_question_rows & static_solutions.eq(true_solution)
                        ),
                    }
                )
        return records

    def _annotate_solution_predictions(
        self,
        test_loader: torch.utils.data.DataLoader,
        batch: dict[str, Any],
        time_step: int,
        prediction_start: int,
        solution_records: list[dict[str, Any]],
    ) -> None:
        source_dataset = self._source_dataset(test_loader)
        if source_dataset is None:
            return
        student_indices = batch["index"].detach().cpu().tolist()
        annotations: dict[tuple[str, str, int], dict[str, Any]] = {}
        for record in solution_records:
            batch_index = int(record["batch_index"])
            student_index = int(student_indices[batch_index])
            uid = str(source_dataset.dataset.students[student_index].student_id)
            annotations[(uid, str(record["question_id"]), time_step)] = {
                "predicted_solution": int(record["predicted_solution"]),
                "predicted_solution_probability": float(
                    record["predicted_probability"]
                ),
            }

        for prediction in self.predictions[prediction_start:]:
            annotation = annotations.get(
                (
                    str(prediction.get("uid", "")),
                    str(prediction.get("source_question_id", "")),
                    int(prediction.get("time_step", -1)),
                )
            )
            if annotation is not None:
                prediction.update(annotation)

    def evaluate(self, test_loader: torch.utils.data.DataLoader) -> None:
        """Predict every held-out next step without test-time fitting."""
        self.model._require_fitted()
        all_truth: list[torch.Tensor] = []
        all_predictions: list[torch.Tensor] = []
        testcase_truth: list[torch.Tensor] = []
        testcase_predictions: list[torch.Tensor] = []
        true_solutions: list[int] = []
        predicted_solutions: list[int] = []
        joint_truth: list[torch.Tensor] = []
        joint_predictions: list[torch.Tensor] = []
        self.predictions = []
        self.student_predictions = {}

        for batch in test_loader:
            evaluation_observed = self.evaluation_observed_mask(batch)
            prediction_batch = dict(batch)
            prediction_batch["mask"] = ~evaluation_observed
            max_length = int(batch["length"].max().item())

            # Match the other KT baselines: predict t >= 1 from prior history.
            for time_step in range(1, max_length):
                observations = batch["observations"][:, time_step]
                pred_t = self.model.predict_rubric_probabilities(
                    observations.shape[0],
                    device=observations.device,
                )
                prediction_start = len(self.predictions)
                self.append_prediction_rows(
                    test_loader,
                    prediction_batch,
                    time_step,
                    pred_t,
                )

                observed = evaluation_observed[:, time_step]
                solution_records = self._solution_records(
                    test_loader,
                    batch,
                    time_step,
                    observed,
                )
                self._annotate_solution_predictions(
                    test_loader,
                    batch,
                    time_step,
                    prediction_start,
                    solution_records,
                )

                testcase_observed = testcase_rubric_mask(
                    observed,
                    batch.get("rubric_is_testcase"),
                )
                semantic_observed = observed & ~testcase_observed
                truth_t = observations.float()
                if bool(semantic_observed.any()):
                    all_truth.append(truth_t[semantic_observed])
                    all_predictions.append(pred_t[semantic_observed])
                if bool(testcase_observed.any()):
                    testcase_truth.append(truth_t[testcase_observed])
                    testcase_predictions.append(pred_t[testcase_observed])

                for record in solution_records:
                    true_solution = int(record["true_solution"])
                    predicted_solution = int(record["predicted_solution"])
                    true_solutions.append(true_solution)
                    predicted_solutions.append(predicted_solution)

                    batch_index = int(record["batch_index"])
                    true_mask = record["true_rubric_mask"]
                    true_scores = truth_t[batch_index, true_mask]
                    joint_truth.append(true_scores)
                    if predicted_solution == true_solution:
                        joint_predictions.append(pred_t[batch_index, true_mask])
                    else:
                        joint_predictions.append(torch.zeros_like(true_scores))

        empty = torch.empty(0, dtype=torch.float32)
        rubric_truth = torch.cat(all_truth) if all_truth else empty
        rubric_predictions = torch.cat(all_predictions) if all_predictions else empty
        self.metrics = compute_metrics(rubric_truth, rubric_predictions)

        if bool(getattr(self.config.training, "include_testcase_scores", False)):
            tc_truth = torch.cat(testcase_truth) if testcase_truth else empty
            tc_predictions = (
                torch.cat(testcase_predictions) if testcase_predictions else empty
            )
            self.metrics.update(compute_testcase_metrics(tc_truth, tc_predictions))

        if true_solutions:
            solution_accuracy, solution_precision, solution_recall, solution_f1 = (
                self._solution_metrics(true_solutions, predicted_solutions)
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

        logger.info("Majority evaluation complete: %s", self.metrics)


Majority = MajorityBaseline

__all__ = [
    "Majority",
    "MajorityBaseline",
    "MajorityEvaluator",
    "MajorityTrainer",
]
