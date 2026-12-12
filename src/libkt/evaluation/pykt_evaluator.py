"""Evaluator wrapper for pykt-library baseline models."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from typing import Any

import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import Subset

from ..model.baselines.pykt import (
    PyKTExport,
    PyKTKnowledgeTracing,
    _build_rkt_relation,
    _evaluate_time_steps,
    _export_pykt_data,
    _make_loader,
    _set_torch_mode,
)
from .evaluator import Evaluator
from .metrics import compute_metrics, compute_solution_balanced_accuracy

logger = logging.getLogger(__name__)


class PyKTEvaluator(Evaluator):
    """Evaluate pykt models through LIBKT's evaluator API."""

    def __init__(
        self,
        config,
        model: PyKTKnowledgeTracing,
        output_dir: str = "outputs",
    ) -> None:
        if not isinstance(model, PyKTKnowledgeTracing):
            raise TypeError("PyKTEvaluator requires a PyKTKnowledgeTracing model.")
        super().__init__(config, model, output_dir=output_dir)
        self.model: PyKTKnowledgeTracing

    @staticmethod
    def _unwrap_loader_dataset(
        loader: torch.utils.data.DataLoader,
    ) -> tuple[Any, list[int]]:
        """Return the root LIBKT dataset wrapper and root student indices."""
        dataset = loader.dataset
        indices: list[int] | None = None

        while isinstance(dataset, Subset):
            subset_indices = [int(index) for index in dataset.indices]
            if indices is None:
                indices = subset_indices
            else:
                indices = [subset_indices[index] for index in indices]
            dataset = dataset.dataset

        if indices is None:
            indices = list(range(len(dataset)))
        return dataset, indices

    def _export_from_test_loader(
        self,
        test_loader: torch.utils.data.DataLoader,
    ) -> PyKTExport:
        test_root, test_indices = self._unwrap_loader_dataset(test_loader)
        if not hasattr(test_root, "dataset"):
            raise TypeError(
                "PyKTEvaluator expects loaders built from libkt.data.LIBKTDataset."
            )

        return _export_pykt_data(
            test_root.dataset,
            output_dir=self.output_dir,
            seed=int(self.config.training.seed),
            max_time_steps=int(
                getattr(
                    test_root,
                    "max_time_steps",
                    getattr(self.config.data, "max_time_steps", -1),
                )
            ),
            split_indices={"test": test_indices},
            split_source="dataloader",
            libkt_dataset=test_root,
        )

    def _metrics_payload(self, metrics: dict[str, float]) -> dict[str, Any]:
        payload: dict[str, Any] = dict(metrics)
        validation_path = self.output_dir / "validation_metrics.json"
        if not validation_path.exists():
            return payload

        with open(validation_path, encoding="utf-8") as f:
            validation_payload = json.load(f)
        if "validation_metrics" in validation_payload:
            payload["validation_metrics"] = validation_payload["validation_metrics"]
        if "best_epoch" in validation_payload:
            payload["best_epoch"] = validation_payload["best_epoch"]
        return payload

    def _align_export_to_trained_model(self, export: PyKTExport) -> PyKTExport:
        """Use the trained pykt sequence length when evaluating test records."""
        trained_maxlen: int | None = None
        run_config = self.model._run_config or {}
        data_config = (
            run_config.get("data_config") if isinstance(run_config, dict) else None
        )
        if isinstance(data_config, dict) and data_config.get("maxlen") is not None:
            trained_maxlen = int(data_config["maxlen"])
        elif self.model._export is not None:
            trained_maxlen = int(self.model._export.sequence_length)

        if trained_maxlen is None:
            return export

        export.sequence_length = max(2, trained_maxlen)
        export.data_config["maxlen"] = export.sequence_length
        export.mappings["sequence_length"] = export.sequence_length
        if isinstance(export.mappings.get("data_config"), dict):
            export.mappings["data_config"]["maxlen"] = export.sequence_length
        if isinstance(data_config, dict):
            for key in ("num_rgap", "num_sgap", "num_pcount"):
                if data_config.get(key) is not None:
                    export.data_config[key] = int(data_config[key])
                    export.gap_stats[key] = int(data_config[key])
                    if isinstance(export.mappings.get("data_config"), dict):
                        export.mappings["data_config"][key] = int(data_config[key])
        return export

    def _rkt_relation_for_evaluation(
        self,
        trained_export: PyKTExport | None,
        test_export: PyKTExport,
    ) -> Any | None:
        if self.model.model_name != "rkt":
            return None

        relation = getattr(self.model, "_rkt_relation", None)
        if relation is not None:
            return relation

        return _build_rkt_relation(trained_export or test_export)

    @staticmethod
    def _solution_and_joint_metrics(
        prediction_rows: list[dict[str, Any]],
    ) -> tuple[dict[str, float], list[dict[str, Any]]]:
        """Infer semantic solutions and compute EM-compatible joint metrics.

        Rows are grouped by student, time step, and source question. Candidate
        solution utility is the average predicted score of that solution's
        rubrics. A standard softmax supplies probabilities for metric
        computation only; solution choice is not a training objective.
        """
        grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        ordinary_rows: list[dict[str, Any]] = []

        for row in prediction_rows:
            rubric_solution = row.get("solution_index")
            true_solution = row.get("response_solution_index")
            if (
                rubric_solution is None
                or int(rubric_solution) <= 0
                or true_solution is None
                or int(true_solution) <= 0
            ):
                ordinary_rows.append(row)
                continue
            key = (
                row.get("split"),
                str(row.get("uid", "")),
                row.get("time_step"),
                row.get("source_question_id"),
            )
            grouped[key].append(row)

        if not grouped:
            return {}, list(prediction_rows)

        true_solutions: list[int] = []
        predicted_solutions: list[int] = []
        rubric_truth: list[float] = []
        joint_probabilities: list[float] = []
        selected_rows = list(ordinary_rows)

        for rows in grouped.values():
            group_true_solutions = {int(row["response_solution_index"]) for row in rows}
            if len(group_true_solutions) != 1:
                raise ValueError(
                    "A pyKT question/time step must have exactly one "
                    "ground-truth semantic solution."
                )
            true_solution = group_true_solutions.pop()

            candidate_scores: dict[int, list[float]] = defaultdict(list)
            for row in rows:
                candidate_scores[int(row["solution_index"])].append(
                    float(row["pred_prob"])
                )
            candidates = sorted(candidate_scores)
            utilities = torch.tensor(
                [
                    sum(candidate_scores[candidate]) / len(candidate_scores[candidate])
                    for candidate in candidates
                ],
                dtype=torch.float64,
            )
            probabilities = torch.softmax(utilities, dim=0)
            predicted_position = int(probabilities.argmax().item())
            predicted_solution = candidates[predicted_position]
            predicted_probability = float(probabilities[predicted_position].item())

            true_solutions.append(true_solution)
            predicted_solutions.append(predicted_solution)
            solution_is_correct = predicted_solution == true_solution

            for row in rows:
                if int(row["solution_index"]) != true_solution:
                    continue
                selected_row = dict(row)
                selected_row.update(
                    {
                        "predicted_solution": predicted_solution,
                        "predicted_solution_probability": predicted_probability,
                    }
                )
                selected_rows.append(selected_row)
                rubric_truth.append(float(row["true"]))
                joint_probabilities.append(
                    float(row["pred_prob"]) if solution_is_correct else 0.0
                )

        true_tensor = torch.tensor(true_solutions, dtype=torch.long)
        predicted_tensor = torch.tensor(predicted_solutions, dtype=torch.long)
        solution_accuracy = float(
            true_tensor.eq(predicted_tensor).float().mean().item()
        )
        solution_precision = float(
            precision_score(
                true_tensor.numpy(),
                predicted_tensor.numpy(),
                average="macro",
                zero_division=0,
            )
        )
        solution_recall = float(
            recall_score(
                true_tensor.numpy(),
                predicted_tensor.numpy(),
                average="macro",
                zero_division=0,
            )
        )
        solution_f1 = float(
            f1_score(
                true_tensor.numpy(),
                predicted_tensor.numpy(),
                average="macro",
                zero_division=0,
            )
        )
        joint_metrics = compute_metrics(
            torch.tensor(rubric_truth),
            torch.tensor(joint_probabilities),
            verbose=False,
        )
        metrics = {
            "solution_accuracy": solution_accuracy,
            "solution_balanced_accuracy": compute_solution_balanced_accuracy(
                true_solutions, predicted_solutions
            ),
            "solution_precision": solution_precision,
            "solution_recall": solution_recall,
            "solution_f1": solution_f1,
            "joint_accuracy": float(joint_metrics["accuracy"]),
            "joint_balanced_accuracy": float(joint_metrics["balanced_accuracy"]),
            "joint_precision": float(joint_metrics["precision"]),
            "joint_recall": float(joint_metrics["recall"]),
            "joint_f1": float(joint_metrics["f1"]),
            "joint_auc": float(joint_metrics["auc"]),
        }
        return metrics, selected_rows

    def evaluate(self, test_loader: torch.utils.data.DataLoader) -> None:
        """Evaluate a trained or loaded pykt model on a LIBKT test loader."""
        if self.model._inner_model is None:
            raise RuntimeError("PyKT model has no loaded inner model to evaluate.")

        trained_export = self.model._export
        export = self._align_export_to_trained_model(
            self._export_from_test_loader(test_loader)
        )
        rel = self._rkt_relation_for_evaluation(trained_export, export)
        self.model._export = export

        device = torch.device(getattr(self.config.training, "device", "cpu"))
        self.model._inner_model.to(device)
        _set_torch_mode(self.model._inner_model, False)

        test_pykt_loader = _make_loader(
            export.test_records,
            export,
            self.model.model_name,
            batch_size=int(getattr(self.config.training, "batch_size", 32)),
            shuffle=False,
            qmatrix=self.model.qmatrix,
        )
        metrics, predictions = _evaluate_time_steps(
            self.model._inner_model,
            test_pykt_loader,
            export.test_records,
            self.model.model_name,
            device=device,
            rel=rel,
            include_solution_candidates=True,
            include_testcase_scores=bool(
                getattr(self.config.training, "include_testcase_scores", False)
            ),
        )
        solution_metrics, predictions = self._solution_and_joint_metrics(predictions)
        metrics.update(solution_metrics)
        self.model._test_metrics = metrics
        self.model._predictions = predictions
        self.metrics = self._metrics_payload(metrics)
        self.predictions = list(predictions)
        logger.info("PyKT %s evaluation complete: %s", self.model.model_name, metrics)
