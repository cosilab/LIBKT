from __future__ import annotations

import csv
import importlib
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch

from ..config import ExperimentConfig
from ..data.dataset import scored_rubric_mask
from ..model.dbn import LIBKTModel

logger = logging.getLogger(__name__)

ENGINE_MAP = [
    "mle",
    "em-exact",
    "em-approx",
    "em-approx-forward",
    "em-approx-v2",
    "em-approx-v2-forward",
]


class Evaluator(ABC):
    """Abstract base class for LIBKT evaluators.

    Parameters:
        config:      Experiment configuration.
        model:       Pre-built :class:`LIBKTModel` (circuit already compiled).
        output_dir:  Directory for metric outputs.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        model: LIBKTModel,
        output_dir: str = "outputs",
        *kwargs,
    ) -> None:
        self.config = config
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics: dict | None = None
        self.predictions: list[dict[str, Any]] = []
        self.student_predictions: dict[str, dict[str, Any]] = {}
        self.runtime_context: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self, **kwargs) -> None:
        """Move the model to the configured device."""
        tc = self.config.training
        input_em_engine = kwargs.get("em_engine")
        explicit_context = kwargs.get("runtime_context")
        if isinstance(explicit_context, dict):
            self.runtime_context.update(explicit_context)
        if input_em_engine is not None:
            logger.info("Using provided trainer/engine for evaluation.")
            engine_context = getattr(input_em_engine, "runtime_context", None)
            if isinstance(engine_context, dict):
                self.runtime_context.update(engine_context)
            em_engine = getattr(self, "em_engine", None)
            if em_engine is None:
                setattr(self, "em_engine", input_em_engine)
            else:
                logger.warning("EM engine already set. Ignoring provided engine.")
        self.model.to(tc.device)
        logger.info("Model moved to %s.", tc.device)
        logger.info("Evaluator setup complete.")

    @abstractmethod
    def evaluate(self, test_loader: torch.utils.data.DataLoader) -> None:
        """Run evaluation and populate ``self.metrics``."""

    def save_metrics(self) -> None:
        """Save computed metrics to a JSON file."""
        if self.metrics is None:
            logger.warning("No metrics to save. Run evaluate() first.")
            return

        metrics_path = self.output_dir / "metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=4)
        logger.info("Metrics saved to %s.", metrics_path)

    # ------------------------------------------------------------------
    # Prediction serialization
    # ------------------------------------------------------------------

    @staticmethod
    def _source_dataset(loader: torch.utils.data.DataLoader):
        """Return the underlying LIBKT dataset behind optional Subsets."""
        dataset = loader.dataset
        while hasattr(dataset, "dataset") and not hasattr(dataset, "rubric_to_idx"):
            dataset = dataset.dataset
        if hasattr(dataset, "rubric_to_idx") and hasattr(dataset, "dataset"):
            return dataset
        return None

    @staticmethod
    def _loader_student_indices(loader: torch.utils.data.DataLoader) -> list[int]:
        """Return global student indices represented by a loader."""
        dataset = loader.dataset
        indices = getattr(dataset, "indices", None)
        if indices is None:
            try:
                return list(range(len(dataset)))
            except TypeError:
                return []

        if torch.is_tensor(indices):
            raw_indices = indices.detach().cpu().flatten().tolist()
        else:
            raw_indices = list(indices)
        return [int(index) for index in raw_indices]

    @staticmethod
    def evaluation_observed_mask(batch: dict[str, Any]) -> torch.Tensor:
        """Return the rubric targets that should contribute to evaluation.

        Generic datasets evaluate every observed rubric. CodeWorkout batches
        carry positive rubric-solution metadata; for those batches, only the
        rubrics belonging to the response's selected solution are targets.
        """
        return scored_rubric_mask(
            ~batch["mask"].bool(),
            batch.get("solution_indices"),
            batch.get("rubric_solution_indices"),
        )

    def _resolve_train_student_indices(
        self,
        loader: torch.utils.data.DataLoader,
    ) -> list[int]:
        """Return train-split student indices for evaluation initialization."""
        train_loader = self.runtime_context.get("train_loader")
        if train_loader is not None:
            train_indices = self._loader_student_indices(train_loader)
            if train_indices:
                return train_indices

        source_dataset = self._source_dataset(loader)
        if source_dataset is None:
            return []

        schema_dataset = source_dataset.dataset
        data_config = self.config.data
        random_seed = int(getattr(data_config, "random_seed", 42))
        mock_run = bool(self.runtime_context.get("mock_run", False))
        mock_fraction = float(self.runtime_context.get("mock_fraction", 0.1))

        try:
            from ..data.dataset import (
                PREDEFINED_SPLIT_DATASETS,
                _random_split_indices,
                _subsample_indices,
                predefined_split,
            )

            if str(schema_dataset.name).lower() in PREDEFINED_SPLIT_DATASETS:
                data_dir = self.runtime_context.get("data_dir")
                if data_dir is None:
                    data_dir = Path(getattr(data_config, "data_path", "")).parent
                train_indices, _, _ = predefined_split(
                    schema_dataset,
                    data_dir=data_dir,
                )
                if mock_run:
                    train_indices = _subsample_indices(
                        train_indices,
                        fraction=mock_fraction,
                        random_seed=random_seed,
                    )
                return [int(index) for index in train_indices]

            split_indices = list(range(int(schema_dataset.num_students)))
            if mock_run:
                split_indices = _subsample_indices(
                    split_indices,
                    fraction=mock_fraction,
                    random_seed=random_seed,
                )
            train_indices, _, _ = _random_split_indices(
                split_indices,
                train_ratio=float(getattr(data_config, "train_ratio", 0.8)),
                valid_ratio=float(getattr(data_config, "valid_ratio", 0.1)),
                test_ratio=float(getattr(data_config, "test_ratio", 0.1)),
                random_seed=random_seed,
            )
            return [int(index) for index in train_indices]
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not resolve train split for evaluation initialization: %s",
                exc,
            )
            return []

    @staticmethod
    def _mean_probability_to_logit(
        value: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Convert mean constrained probabilities to stable raw logits."""
        value = value.to(device=device, dtype=dtype)
        eps = float(max(1e-6, torch.finfo(dtype).eps))
        return torch.logit(value.clamp(eps, 1.0 - eps))

    def initialize_eval_student_transition_parameters(
        self,
        loader: torch.utils.data.DataLoader,
    ) -> None:
        """Initialize validation/test transition parameters from train means.

        The train means are computed on the constrained probability scale for
        beta, eta, and gamma, then copied back into non-train students as raw
        logits so subsequent per-student adaptation starts from the average
        trained transition behavior.
        """
        if not hasattr(self.model, "transition_models") or not hasattr(
            self.model,
            "get_students_constrained",
        ):
            return

        eval_indices = self._loader_student_indices(loader)
        train_indices = self._resolve_train_student_indices(loader)
        if not eval_indices or not train_indices:
            return

        train_index_set = set(train_indices)
        target_indices = [
            index for index in eval_indices if int(index) not in train_index_set
        ]
        if not target_indices:
            return

        device = getattr(
            self.model,
            "device",
            torch.device(self.config.training.device),
        )
        train_tensor = torch.tensor(train_indices, device=device, dtype=torch.long)

        with torch.no_grad():
            _, train_betas, train_etas, train_gammas = (
                self.model.get_students_constrained(train_tensor)
            )
            mean_beta = train_betas.mean(dim=0)
            mean_eta = train_etas.mean(dim=0)
            mean_gamma = {
                int(skill_id): gamma_value.mean(dim=0)
                for skill_id, gamma_value in train_gammas.items()
            }

            for student_index in target_indices:
                transition = self.model.transition_models[int(student_index)]
                beta_logit = self._mean_probability_to_logit(
                    mean_beta,
                    device=transition.beta.device,
                    dtype=transition.beta.dtype,
                )
                eta_logit = self._mean_probability_to_logit(
                    mean_eta,
                    device=transition.eta.device,
                    dtype=transition.eta.dtype,
                )
                transition.beta.copy_(beta_logit)
                transition.eta.copy_(eta_logit)

                for skill_id, gamma_param in transition.gamma.items():
                    gamma_mean = mean_gamma.get(int(skill_id))
                    if gamma_mean is None:
                        continue
                    gamma_logit = self._mean_probability_to_logit(
                        gamma_mean,
                        device=gamma_param.device,
                        dtype=gamma_param.dtype,
                    )
                    gamma_param.copy_(gamma_logit)

        logger.info(
            "Initialized %d evaluation student(s) from train-set mean beta/eta/gamma.",
            len(target_indices),
        )

    @staticmethod
    def _skill_to_idx(schema_dataset) -> dict[int, int]:
        skill_ids = sorted(int(skill.id) for skill in schema_dataset.skills)
        return {skill_id: idx for idx, skill_id in enumerate(skill_ids)}

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): Evaluator._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [Evaluator._json_safe(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        if torch.is_tensor(value):
            value = value.detach().cpu()
            if value.numel() == 1:
                return value.item()
            return value.tolist()
        return value

    @staticmethod
    def _tensor_row_to_list(value: torch.Tensor, row: int) -> list[float]:
        return [float(item) for item in value[row].detach().cpu().reshape(-1).tolist()]

    @classmethod
    def format_student_parameters(
        cls,
        priors: torch.Tensor,
        betas: torch.Tensor,
        etas: torch.Tensor,
        gammas: dict[int, torch.Tensor],
    ) -> list[dict[str, Any]]:
        """Return JSON-ready constrained transition parameters per batch row."""
        batch_size = int(priors.shape[0])
        rows: list[dict[str, Any]] = []
        gamma_items = sorted(gammas.items(), key=lambda item: int(item[0]))

        for row in range(batch_size):
            rows.append(
                {
                    "prior": cls._tensor_row_to_list(priors, row),
                    "beta": cls._tensor_row_to_list(betas, row),
                    "eta": cls._tensor_row_to_list(etas, row),
                    "gamma": {
                        str(skill_id): cls._tensor_row_to_list(gamma_value, row)
                        for skill_id, gamma_value in gamma_items
                    },
                }
            )
        return rows

    def _skill_metadata(self, source_dataset) -> list[dict[str, Any]]:
        schema_dataset = source_dataset.dataset
        skill_to_idx = self._skill_to_idx(schema_dataset)
        skills = []
        for skill in sorted(schema_dataset.skills, key=lambda item: int(item.id)):
            skills.append(
                {
                    "skill_id": int(skill.id),
                    "skill_index": int(skill_to_idx[int(skill.id)]),
                    "name": skill.name,
                    "prerequisites": [
                        int(skill_id)
                        for skill_id in getattr(skill, "prerequisites", [])
                    ],
                }
            )
        return skills

    def _rubric_metadata(self, source_dataset) -> list[dict[str, Any]]:
        schema_dataset = source_dataset.dataset
        rubrics_by_index: list[dict[str, Any] | None] = [
            None for _ in range(source_dataset.total_rubrics)
        ]

        for question in schema_dataset.questions:
            for rubric_index, rubric in enumerate(question.rubrics):
                rubric_key = f"{question.id}__{rubric_index}"
                question_rubric_idx = source_dataset.rubric_to_idx.get(rubric_key)
                if question_rubric_idx is None:
                    continue

                skill_ids = rubric.skill_ids or question.skill_ids
                rubric_metadata = {
                    "source_question_id": str(question.id),
                    "rubric_id": str(rubric.id),
                    "rubric_key": rubric_key,
                    "question_rubric_idx": int(question_rubric_idx),
                    "skill_ids": [int(skill_id) for skill_id in skill_ids],
                    "rubric_type": str(getattr(rubric, "rubric_type", "semantic")),
                }
                solution_index = getattr(rubric, "solution_index", None)
                if solution_index is not None:
                    rubric_metadata["solution_index"] = int(solution_index)
                    rubric_metadata["criterion"] = getattr(rubric, "criterion", None)
                rubrics_by_index[question_rubric_idx] = rubric_metadata

        return [rubric for rubric in rubrics_by_index if rubric is not None]

    def _student_record(
        self,
        source_dataset,
        student_index: int,
        *,
        split: str,
    ) -> dict[str, Any]:
        schema_dataset = source_dataset.dataset
        student = schema_dataset.students[int(student_index)]
        uid = str(student.student_id)
        if uid not in self.student_predictions:
            self.student_predictions[uid] = {
                "split": split,
                "uid": uid,
                "student_index": int(student_index),
                "time_steps": [],
            }
        return self.student_predictions[uid]

    def append_prediction_rows(
        self,
        loader: torch.utils.data.DataLoader,
        batch: dict[str, Any],
        time_step: int,
        predicted_probs: torch.Tensor,
        skill_posteriors: torch.Tensor | None = None,
        student_parameters: list[dict[str, Any]] | None = None,
        *,
        split: str = "test",
        latent_probs: torch.Tensor | None = None,
    ) -> None:
        """Append flat rows and student-grouped predictions for one time step."""
        source_dataset = self._source_dataset(loader)
        if source_dataset is None:
            return
        self._last_prediction_source_dataset = source_dataset

        schema_dataset = source_dataset.dataset
        q_by_id = {str(question.id): question for question in schema_dataset.questions}
        rubric_to_idx = source_dataset.rubric_to_idx

        probs = predicted_probs.detach().cpu()
        if probs.ndim == 1:
            probs = probs.unsqueeze(0)
        latent = latent_probs.detach().cpu() if latent_probs is not None else None
        if latent is not None:
            if latent.ndim == 1:
                latent = latent.unsqueeze(0)
            if latent.shape != probs.shape:
                raise ValueError(
                    "latent_probs and predicted_probs must have matching shapes."
                )
        skill_probs = None
        if skill_posteriors is not None:
            skill_probs = skill_posteriors.detach().cpu()
            if skill_probs.ndim == 1:
                skill_probs = skill_probs.unsqueeze(0)

        indices = batch["index"].detach().cpu().tolist()
        observations = batch.get("observations")
        mask = batch.get("mask")
        length = batch.get("length")
        if observations is not None:
            observations = observations.detach().cpu()
        if mask is not None:
            mask = mask.detach().cpu()
        if length is not None:
            length = length.detach().cpu()
        metadata = batch.get("metadata") or []
        rubrics = self._rubric_metadata(source_dataset)

        for batch_row, student_index in enumerate(indices):
            if length is not None and time_step >= int(length[batch_row].item()):
                continue

            rubric_scores = []
            for rubric in rubrics:
                question_rubric_idx = int(rubric["question_rubric_idx"])
                if question_rubric_idx >= probs.shape[1]:
                    continue

                observed = False
                true_score = None
                if observations is not None and mask is not None:
                    if (
                        time_step < observations.shape[1]
                        and question_rubric_idx < observations.shape[2]
                    ):
                        observed = not bool(
                            mask[batch_row, time_step, question_rubric_idx].item()
                        )
                        if observed:
                            true_score = int(
                                observations[
                                    batch_row, time_step, question_rubric_idx
                                ].item()
                            )

                if not observed:
                    continue

                pred_prob = float(probs[batch_row, question_rubric_idx].item())
                rubric_scores.append(
                    {
                        **rubric,
                        "observed": observed,
                        "true": true_score,
                        "pred_prob": pred_prob,
                        "probabilities": {
                            "0": float(1.0 - pred_prob),
                            "1": pred_prob,
                        },
                    }
                )
                if latent is not None:
                    rubric_scores[-1].update(
                        latent_pred_prob=float(
                            latent[batch_row, question_rubric_idx].item()
                        ),
                        observation_noise_epsilon=float(self.model.epsilon),
                        probability_target="graded_observation",
                    )

            if rubric_scores:
                student_record = self._student_record(
                    source_dataset,
                    int(student_index),
                    split=split,
                )
                step_payload: dict[str, Any] = {
                    "time_step": int(time_step),
                    "rubric_scores": rubric_scores,
                }
                if student_parameters is not None and batch_row < len(
                    student_parameters
                ):
                    step_payload["student_parameters"] = student_parameters[batch_row]
                if skill_probs is not None and batch_row < skill_probs.shape[0]:
                    step_payload["skill_posterior_probability"] = [
                        float(value)
                        for value in skill_probs[batch_row].reshape(-1).tolist()
                    ]
                student_record["time_steps"].append(self._json_safe(step_payload))

            if batch_row >= len(metadata) or time_step >= len(metadata[batch_row]):
                continue

            student = schema_dataset.students[int(student_index)]
            events_at_t = metadata[batch_row][time_step]
            for event in events_at_t:
                if not isinstance(event, dict):
                    continue

                qid = str(event.get("question_id", ""))
                question = event.get("question") or q_by_id.get(qid)
                if question is None:
                    continue
                qid = str(question.id)
                event_time_step = int(event.get("t", time_step))

                for rubric_index, truth in enumerate(event.get("rubric_scores", [])):
                    rubric_key = f"{qid}__{rubric_index}"
                    question_rubric_idx = rubric_to_idx.get(rubric_key)
                    if (
                        question_rubric_idx is None
                        or question_rubric_idx >= probs.shape[1]
                    ):
                        continue
                    if (
                        mask is not None
                        and event_time_step < mask.shape[1]
                        and bool(
                            mask[
                                batch_row,
                                event_time_step,
                                question_rubric_idx,
                            ].item()
                        )
                    ):
                        continue

                    prediction = {
                        "split": split,
                        "uid": str(student.student_id),
                        "time_step": event_time_step,
                        "source_question_id": qid,
                        "rubric_index": int(rubric_index),
                        "question_rubric_idx": int(question_rubric_idx),
                        "true": int(truth),
                        "pred_prob": float(
                            probs[batch_row, question_rubric_idx].item()
                        ),
                    }
                    if latent is not None:
                        prediction.update(
                            latent_pred_prob=float(
                                latent[batch_row, question_rubric_idx].item()
                            ),
                            observation_noise_epsilon=float(self.model.epsilon),
                            probability_target="graded_observation",
                        )
                    if rubric_index < len(question.rubrics):
                        rubric = question.rubrics[rubric_index]
                        prediction["rubric_type"] = str(
                            getattr(rubric, "rubric_type", "semantic")
                        )
                        solution_index = getattr(rubric, "solution_index", None)
                        if solution_index is not None:
                            prediction["solution_index"] = int(solution_index)
                            prediction["criterion"] = getattr(
                                rubric,
                                "criterion",
                                None,
                            )
                    self.predictions.append(prediction)

    def _code_generation_record(
        self,
        loader: torch.utils.data.DataLoader,
        batch: dict[str, Any],
        time_step: int,
        record: dict[str, Any],
        predicted_probabilities: torch.Tensor,
        skill_posteriors: torch.Tensor,
    ) -> dict[str, Any] | None:
        """Build one JSON-ready input for generated-code evaluation."""
        source_dataset = self._source_dataset(loader)
        if source_dataset is None:
            return None
        schema_dataset = source_dataset.dataset
        batch_index = int(record["batch_index"])
        question_index = int(record["question_index"])
        if not (0 <= question_index < len(schema_dataset.questions)):
            return None

        student_indices = batch["index"].detach().cpu().tolist()
        if not (0 <= batch_index < len(student_indices)):
            return None
        student_index = int(student_indices[batch_index])
        student = schema_dataset.students[student_index]
        question = schema_dataset.questions[question_index]
        question_id = str(question.id)

        metadata = batch.get("metadata") or []
        events = []
        if batch_index < len(metadata) and time_step < len(metadata[batch_index]):
            events = metadata[batch_index][time_step]
        # LIBKTDataset encodes the first response to a repeated question/time
        # pair, so use the same response as the CodeBLEU reference.
        event = next(
            (
                item
                for item in events
                if isinstance(item, dict)
                and str(item.get("question_id", "")) == question_id
            ),
            None,
        )
        if event is None:
            return None

        predicted_solution = int(record["predicted_solution"])
        true_solution = int(record["true_solution"])
        predicted_scores = predicted_probabilities.detach().cpu()
        state_scores = skill_posteriors.detach().cpu()

        semantic_rubrics: list[dict[str, Any]] = []
        predicted_rubrics: list[dict[str, Any]] = []
        ground_truth_rubrics: list[dict[str, Any]] = []
        for rubric_index, rubric in enumerate(question.rubrics):
            solution_index = getattr(rubric, "solution_index", None)
            if solution_index is None:
                continue
            global_index = source_dataset.rubric_to_idx.get(
                f"{question_id}__{rubric_index}"
            )
            if global_index is None:
                continue
            rubric_payload = {
                "criterion": str(getattr(rubric, "criterion", "") or rubric.id),
                "description": str(rubric.description),
                "solution_index": int(solution_index),
                "max_score": float(getattr(rubric, "max_score", 1.0)),
            }
            semantic_rubrics.append(rubric_payload)
            if int(solution_index) == predicted_solution:
                probability = float(predicted_scores[batch_index, global_index].item())
                predicted_rubrics.append(
                    {
                        **rubric_payload,
                        "predicted_probability": probability,
                        "predicted_score": int(probability >= 0.5),
                    }
                )
            if int(solution_index) == true_solution:
                ground_truth_rubrics.append(
                    {
                        **rubric_payload,
                        "score": int(
                            batch["observations"][
                                batch_index,
                                time_step,
                                global_index,
                            ].item()
                        ),
                    }
                )

        skill_to_index = self._skill_to_idx(schema_dataset)
        related_skill_ids = {
            int(skill_id) for skill_id in getattr(question, "skill_ids", [])
        }
        for rubric in question.rubrics:
            related_skill_ids.update(
                int(skill_id) for skill_id in getattr(rubric, "skill_ids", [])
            )
        skills = []
        for skill in sorted(schema_dataset.skills, key=lambda item: int(item.id)):
            skill_id = int(skill.id)
            if related_skill_ids and skill_id not in related_skill_ids:
                continue
            skill_index = skill_to_index.get(skill_id)
            if skill_index is None or skill_index >= state_scores.shape[1]:
                continue
            skills.append(
                {
                    "skill_id": skill_id,
                    "name": str(skill.name),
                    "description": str(getattr(skill, "description", "")),
                    "mastery_probability": float(
                        state_scores[batch_index, skill_index].item()
                    ),
                }
            )

        return {
            "uid": str(student.student_id),
            "student_index": student_index,
            "time_step": int(time_step),
            "source_question_id": question_id,
            "question": str(question.content),
            "student_skill_state": skills,
            "true_solution_index": true_solution,
            "predicted_solution_index": predicted_solution,
            "predicted_solution_probability": float(record["predicted_probability"]),
            "predicted_rubric_scores": predicted_rubrics,
            "semantic_rubrics": semantic_rubrics,
            "ground_truth_rubric_scores": ground_truth_rubrics,
            "ground_truth_testcase_scores": event.get("testcase_rubric_scores"),
            "ground_truth_testcase_score": event.get("testcase_score"),
            "ground_truth_code": str(event.get("answer_text", "")),
        }

    def save_predictions(self) -> None:
        """Save per-rubric testing predictions as JSON and CSV."""
        student_payload = {
            "students": list(self.student_predictions.values()),
        }
        if self.student_predictions:
            source_dataset = getattr(self, "_last_prediction_source_dataset", None)
            if source_dataset is not None:
                student_payload["skills"] = self._skill_metadata(source_dataset)
                student_payload["rubrics"] = self._rubric_metadata(source_dataset)

        json_path = self.output_dir / "predictions.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                self._json_safe(
                    {
                        "predictions": self.predictions,
                    }
                ),
                f,
                indent=2,
            )

        student_json_path = self.output_dir / "student_predictions.json"
        with open(student_json_path, "w", encoding="utf-8") as f:
            json.dump(self._json_safe(student_payload), f, indent=2)

        csv_path = self.output_dir / "predictions.csv"
        base_fieldnames = [
            "split",
            "uid",
            "time_step",
            "source_question_id",
            "rubric_index",
            "question_rubric_idx",
            "true",
            "pred_prob",
        ]
        extra_fieldnames = sorted(
            {
                str(key)
                for row in self.predictions
                for key in row.keys()
                if key not in base_fieldnames
            }
        )
        fieldnames = base_fieldnames + extra_fieldnames
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.predictions:
                csv_row = {
                    str(key): self._csv_safe_value(value) for key, value in row.items()
                }
                writer.writerow(csv_row)

        logger.info("Predictions saved to %s and %s.", json_path, student_json_path)

    @classmethod
    def _csv_safe_value(cls, value: Any) -> Any:
        """Convert nested prediction values into a stable scalar CSV cell."""
        safe_value = cls._json_safe(value)
        if isinstance(safe_value, (dict, list)):
            return json.dumps(safe_value, sort_keys=True)
        return safe_value


def build_evaluator(
    config: ExperimentConfig,
    model: LIBKTModel,
    output_dir: str = "outputs",
) -> Evaluator:
    """Factory for constructing a concrete evaluator from config method."""
    from ..model.baselines.majority import MajorityBaseline, MajorityEvaluator
    from ..model.baselines.pykt import PyKTKnowledgeTracing

    if isinstance(model, MajorityBaseline):
        return MajorityEvaluator(config, model, output_dir=output_dir)

    if isinstance(model, PyKTKnowledgeTracing):
        pykt_module = importlib.import_module(".pykt_evaluator", package=__package__)
        pykt_cls = getattr(pykt_module, "PyKTEvaluator")
        return pykt_cls(config, model, output_dir=output_dir)

    method = config.training.method.lower()

    if method not in ENGINE_MAP:
        raise ValueError(f"Unknown evaluation method: {config.training.method}")

    if method == "mle":
        mle_module = importlib.import_module(".mle_evaluator", package=__package__)
        mle_cls = getattr(mle_module, "MLEEvaluator")
        return mle_cls(config, model, output_dir=output_dir)

    if method.startswith("em-approx-v2"):
        em_module = importlib.import_module(".em_evaluator_v2", package=__package__)
        em_cls = getattr(em_module, "LIBKTEMEvaluator")
    else:
        em_module = importlib.import_module(".em_evaluator", package=__package__)
        em_cls = getattr(em_module, "EMEvaluator")
    return em_cls(config, model, output_dir=output_dir)


__all__ = ["Evaluator", "build_evaluator"]
