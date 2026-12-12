"""
Abstract training interface for LIBKT inference engines.

This module defines the shared trainer lifecycle used by both MLE and EM
training implementations.
"""

from __future__ import annotations

import importlib
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict

import torch

from ..config import ExperimentConfig
from ..model.dbn import LIBKTModel
from ..model.emission import (
    ASYMPTOTE_PARAMETERIZATION,
    migrate_independent_slip_logit,
)

logger = logging.getLogger(__name__)


class Trainer(ABC):
    """Abstract base class for LIBKT training engines."""

    def __init__(
        self,
        config: ExperimentConfig,
        model: LIBKTModel,
        output_dir: str | Path = "outputs",
    ) -> None:
        self.config = config
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.history: list[dict] = []
        self._resume_payload: dict[str, Any] | None = None
        self._resume_epoch: int = 1
        self._migrated_legacy_emission_asymptotes = False
        self.runtime_context: dict[str, Any] = {}

    def setup(self) -> None:
        """Move model to configured device and initialize trainer state."""
        tc = self.config.training
        self.model.to(tc.device)
        logger.info("Model moved to %s.", tc.device)
        logger.info("Trainer setup complete.")

    def set_runtime_context(self, **kwargs: Any) -> None:
        """Receive optional pipeline context used by specialized trainers."""
        self.runtime_context = dict(kwargs)

    def build_optimizer(
        self,
        train_loader: torch.utils.data.DataLoader,
    ) -> torch.optim.Optimizer:
        """Build the optimizer over emission and transition parameters."""
        indices = getattr(train_loader.dataset, "indices", None)
        if indices is None:
            raise AttributeError(
                "train_loader.dataset must expose an 'indices' attribute."
            )

        parameters = list(self.model.get_emission_parameters()) + list(
            self.model.get_transition_parameters(indices)
        )
        return torch.optim.Adam(parameters, lr=self.config.training.learning_rate)

    @staticmethod
    def build_lr_scheduler(
        optimizer: torch.optim.Optimizer,
        decay_gamma: float,
    ) -> torch.optim.lr_scheduler.LRScheduler | None:
        """Build an exponential LR scheduler when decay is enabled."""
        if decay_gamma <= 0:
            raise ValueError("Learning-rate decay gamma must be > 0.")
        if decay_gamma >= 1.0:
            return None
        return torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=decay_gamma,
        )

    def clone_model_state(self) -> Dict[str, Any]:
        """Clone model tensors for in-memory best-checkpoint restores."""
        if not self._uses_custom_state():
            return self._state_dict_to_cpu(self.model)

        return self._clone_custom_model_state()

    def _clone_custom_model_state(self) -> Dict[str, Any]:
        """Clone LIBKT tensors without relying on nn.Module.state_dict()."""
        emission = self.model.emission_model
        emission_state = {
            "asymptote_parameterization": ASYMPTOTE_PARAMETERIZATION,
            "a": emission.a.detach().cpu().clone(),
            "b": emission.b.detach().cpu().clone(),
            "c": emission.c.detach().cpu().clone(),
            "d": emission.d.detach().cpu().clone(),
            "loading": emission.loading.detach().cpu().clone(),
        }

        transition_state: list[dict[str, Any]] = []
        for transition in self.model.transition_models:
            transition_state.append(
                {
                    "prior": transition.prior.detach().cpu().clone(),
                    "beta": transition.beta.detach().cpu().clone(),
                    "eta": transition.eta.detach().cpu().clone(),
                    "solution_rationality": (
                        transition.solution_rationality.detach().cpu().clone()
                    ),
                    "gamma": {
                        n: g.detach().cpu().clone() for n, g in transition.gamma.items()
                    },
                }
            )

        state = {
            "emission": emission_state,
            "transition": transition_state,
        }
        if hasattr(self.model, "observation_noise_state"):
            state["observation_noise"] = self.model.observation_noise_state()
        return state

    @staticmethod
    def _copy_tensor(target: torch.Tensor, source: torch.Tensor) -> None:
        """Copy source tensor into target tensor with matching dtype/device."""
        target.copy_(source.to(device=target.device, dtype=target.dtype))

    def restore_model_state(self, state_dict: Dict[str, Any]) -> None:
        """Restore a cloned model state created by :meth:`clone_model_state`."""
        if not (
            self._uses_custom_state()
            and "emission" in state_dict
            and "transition" in state_dict
        ):
            self.model.load_state_dict(state_dict)
            self.model.to(self.config.training.device)
            return

        self._restore_custom_model_state(state_dict)

    def _restore_custom_model_state(self, state_dict: Dict[str, Any]) -> None:
        """Restore LIBKT tensors in-place to preserve parameter bindings."""
        if hasattr(self.model, "validate_observation_noise_state"):
            self.model.validate_observation_noise_state(
                state_dict.get("observation_noise")
            )
        elif "observation_noise" in state_dict:
            raise ValueError(
                "A LIBKT-noisy checkpoint requires the LIBKT-noisy model and matching epsilon."
            )
        emission = self.model.emission_model
        emission_state = state_dict["emission"]

        with torch.no_grad():
            self._copy_tensor(emission.a, emission_state["a"])
            self._copy_tensor(emission.b, emission_state["b"])
            self._copy_tensor(emission.c, emission_state["c"])
            emission_d = emission_state["d"]
            legacy_asymptotes = (
                emission_state.get("asymptote_parameterization")
                != ASYMPTOTE_PARAMETERIZATION
            )
            if legacy_asymptotes:
                emission_d = migrate_independent_slip_logit(
                    emission_state["c"],
                    emission_d,
                )
            self._copy_tensor(emission.d, emission_d)
            self._migrated_legacy_emission_asymptotes = legacy_asymptotes

            if isinstance(emission.loading, torch.nn.Parameter):
                self._copy_tensor(emission.loading, emission_state["loading"])
            else:
                emission.loading = emission_state["loading"].to(
                    device=emission.loading.device,
                    dtype=emission.loading.dtype,
                )

            for transition, transition_snapshot in zip(
                self.model.transition_models,
                state_dict["transition"],
            ):
                self._copy_tensor(transition.prior, transition_snapshot["prior"])
                self._copy_tensor(transition.beta, transition_snapshot["beta"])
                self._copy_tensor(transition.eta, transition_snapshot["eta"])
                if "solution_rationality" in transition_snapshot:
                    self._copy_tensor(
                        transition.solution_rationality,
                        transition_snapshot["solution_rationality"],
                    )

                for n, gamma_param in transition.gamma.items():
                    gamma_snapshot = transition_snapshot["gamma"][n]
                    self._copy_tensor(gamma_param, gamma_snapshot)

        self.model.to(self.config.training.device)

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    @staticmethod
    def _to_cpu(value: Any) -> Any:
        """Recursively move tensors in a checkpoint payload to CPU."""
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: Trainer._to_cpu(item) for key, item in value.items()}
        if isinstance(value, list):
            return [Trainer._to_cpu(item) for item in value]
        if isinstance(value, tuple):
            return tuple(Trainer._to_cpu(item) for item in value)
        return value

    @staticmethod
    def _state_dict_to_cpu(module: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Clone a standard ``nn.Module`` state dict onto CPU."""
        return {
            key: value.detach().cpu().clone()
            for key, value in module.state_dict().items()
        }

    def _uses_custom_state(self) -> bool:
        """Whether the model needs LIBKT's custom transition serialization."""
        return hasattr(self.model, "emission_model") and hasattr(
            self.model, "transition_models"
        )

    def checkpoint_model_state(self) -> tuple[str, Dict[str, Any]]:
        """Return a serializable model state and its decoder tag."""
        if self._uses_custom_state():
            return "libkt_custom", self.clone_model_state()
        return "state_dict", self._state_dict_to_cpu(self.model)

    def restore_checkpoint_model_state(
        self,
        state_kind: str,
        state: Dict[str, Any],
    ) -> None:
        """Restore a model state saved by :meth:`checkpoint_model_state`."""
        if (
            hasattr(self.model, "observation_noise_state")
            and state_kind != "libkt_custom"
        ):
            raise ValueError(
                "LIBKT-noisy requires a checkpoint containing explicit observation-noise metadata."
            )
        if state_kind == "libkt_custom":
            self.restore_model_state(state)
        elif state_kind == "state_dict":
            current_keys = set(self.model.state_dict())
            checkpoint_keys = set(state)
            missing_keys = current_keys - checkpoint_keys
            unexpected_keys = checkpoint_keys - current_keys
            rationality_keys = {"solution_rationality"}
            if missing_keys <= rationality_keys and unexpected_keys <= rationality_keys:
                compatible_state = {
                    key: value for key, value in state.items() if key in current_keys
                }
                self.model.load_state_dict(compatible_state, strict=False)
            else:
                self.model.load_state_dict(state)
            self.model.to(self.config.training.device)
        else:
            raise ValueError(f"Unsupported checkpoint model state kind: {state_kind}")

    @staticmethod
    def _move_optimizer_state_to_device(
        optimizer: torch.optim.Optimizer,
        device: torch.device | str,
    ) -> None:
        """Move optimizer tensors to the active training device after loading."""
        resolved_device = torch.device(device)
        for state in optimizer.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(resolved_device)

    @staticmethod
    def resolve_checkpoint_path(path: str | Path) -> Path:
        """Resolve a checkpoint file from either a file path or run directory."""
        checkpoint_path = Path(path)
        if checkpoint_path.is_file():
            return checkpoint_path
        if checkpoint_path.is_dir():
            for filename in ("checkpoint_latest.pt", "model_state.pt"):
                candidate = checkpoint_path / filename
                if candidate.exists():
                    return candidate

            epoch_paths = []
            for candidate in checkpoint_path.glob("checkpoint_epoch_*.pt"):
                try:
                    epoch = int(candidate.stem.rsplit("_", 1)[1])
                except (IndexError, ValueError):
                    continue
                epoch_paths.append((epoch, candidate))
            if epoch_paths:
                return max(epoch_paths, key=lambda item: item[0])[1]

        raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")

    def default_checkpoint_path(self) -> Path:
        """Return the latest checkpoint path in this trainer's output directory."""
        return self.resolve_checkpoint_path(self.output_dir)

    def save_checkpoint(
        self,
        epoch: int,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        *,
        filename: str | None = None,
        extra_state: dict[str, Any] | None = None,
    ) -> Path:
        """Persist model/training state for later resume or test-only runs."""
        state_kind, model_state = self.checkpoint_model_state()
        payload: dict[str, Any] = {
            "format_version": 1,
            "epoch": int(epoch),
            "history": self.history,
            "model_class": type(self.model).__name__,
            "model_state_kind": state_kind,
            "model_state": model_state,
            "optimizer_state": (
                optimizer.state_dict() if optimizer is not None else None
            ),
            "scheduler_state": (
                scheduler.state_dict() if scheduler is not None else None
            ),
            "extra_state": extra_state or {},
            "config": self.config.to_dict(),
        }
        payload = self._to_cpu(payload)

        if filename is None:
            filename = f"checkpoint_epoch_{int(epoch):04d}.pt"
        path = self.output_dir / filename
        torch.save(payload, path)

        if filename != "checkpoint_latest.pt":
            torch.save(payload, self.output_dir / "checkpoint_latest.pt")

        logger.info("Checkpoint saved to %s.", path)
        return path

    def maybe_save_checkpoint(
        self,
        epoch: int,
        optimizer: torch.optim.Optimizer | None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        *,
        extra_state: dict[str, Any] | None = None,
    ) -> None:
        """Save a periodic checkpoint when configured."""
        checkpoint_every = int(getattr(self.config.training, "checkpoint_every", 0))
        if checkpoint_every <= 0:
            return
        if epoch % checkpoint_every == 0:
            self.save_checkpoint(
                epoch,
                optimizer,
                scheduler,
                extra_state=extra_state,
            )

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Load model state immediately and stage optimizer/scheduler resume."""
        checkpoint_path = self.resolve_checkpoint_path(path)
        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        if "model_state" in payload:
            self.restore_checkpoint_model_state(
                str(payload.get("model_state_kind", "state_dict")),
                payload["model_state"],
            )
        elif "model_state_dict" in payload:
            self.restore_checkpoint_model_state(
                "state_dict",
                payload["model_state_dict"],
            )
        else:
            self.restore_checkpoint_model_state("state_dict", payload)

        self.history = list(payload.get("history", []))
        self._resume_payload = payload
        self._resume_epoch = int(payload.get("epoch", 0)) + 1
        logger.info(
            "Loaded checkpoint from %s (resume epoch %d).",
            checkpoint_path,
            self._resume_epoch,
        )
        return payload

    def restore_training_state(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    ) -> int:
        """Restore optimizer/scheduler state and return the first epoch to run."""
        if self._resume_payload is None:
            return 1

        optimizer_state = self._resume_payload.get("optimizer_state")
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
            if self._migrated_legacy_emission_asymptotes:
                optimizer.state.pop(self.model.emission_model.d, None)
                logger.warning(
                    "Reset the slipping-parameter optimizer state after migrating "
                    "a legacy independent-asymptote checkpoint."
                )
            self._move_optimizer_state_to_device(
                optimizer,
                self.config.training.device,
            )

        scheduler_state = self._resume_payload.get("scheduler_state")
        if scheduler is not None and scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)

        return self._resume_epoch

    @staticmethod
    def is_higher_better(metric_name: str) -> bool:
        """Whether a metric is expected to improve by increasing."""
        return metric_name != "log_loss"

    def has_metric_improved(
        self,
        metric_name: str,
        current_value: float,
        best_value: float | None,
    ) -> bool:
        """Check whether a monitored metric improved relative to best value."""
        min_delta = float(getattr(self.config.training, "validation_min_delta", 0.0))
        if best_value is None:
            return True

        if self.is_higher_better(metric_name):
            return current_value > best_value + min_delta
        return current_value < best_value - min_delta

    @abstractmethod
    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        valid_loader: torch.utils.data.DataLoader | None = None,
        skills: list[Any] | None = None,
    ) -> list[dict]:
        """Run training and return epoch-level history."""

    def save_history(self, filename: str = "training_history.json") -> None:
        """Persist the training history to a JSON file."""
        path = self.output_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        logger.info("Training history saved to %s.", path)


def build_trainer(
    config: ExperimentConfig,
    model: LIBKTModel,
    output_dir: str | Path = "outputs",
) -> Trainer:
    """Factory for constructing a concrete trainer from config method."""
    from ..model.baselines.majority import MajorityBaseline, MajorityTrainer
    from ..model.baselines.pykt import PyKTKnowledgeTracing

    if isinstance(model, MajorityBaseline):
        return MajorityTrainer(config, model, output_dir=output_dir)

    method = config.training.method.lower()
    if hasattr(model, "observation_noise_state") and not method.startswith(
        "em-approx-v2"
    ):
        raise ValueError(
            "LIBKT-noisy requires training.method='EM-Approx-V2' (or its -forward variant)."
        )
    llm_finetune = bool(getattr(config.likelihood_llm, "finetune", False))
    if llm_finetune and not method.startswith("em-approx"):
        raise ValueError(
            "likelihood_llm.finetune is only supported for EMTrainerApprox "
            "(training.method starting with 'em-approx')."
        )

    if isinstance(model, PyKTKnowledgeTracing):
        pykt_module = importlib.import_module(".pykt_trainer", package=__package__)
        pykt_cls = getattr(pykt_module, "PyKTTrainer")
        return pykt_cls(config, model, output_dir=output_dir)

    if method == "mle":
        mle_module = importlib.import_module(".mle_trainer", package=__package__)
        mle_cls = getattr(mle_module, "MLETrainer")
        return mle_cls(config, model, output_dir=output_dir)

    if method.startswith("em-approx-v2"):
        em_module = importlib.import_module(
            ".em_trainer_approx_v2", package=__package__
        )
        em_cls = getattr(em_module, "LIBKTEMTrainerApprox")
        return em_cls(config, model, output_dir=output_dir)

    if method.startswith("em-approx"):
        em_module = importlib.import_module(".em_trainer_approx", package=__package__)
        em_cls = getattr(em_module, "EMTrainerApprox")
        return em_cls(config, model, output_dir=output_dir)

    if method == "em-exact":
        em_module = importlib.import_module(".em_trainer_exact", package=__package__)
        em_cls = getattr(em_module, "EMTrainerExact")
        return em_cls(config, model, output_dir=output_dir)

    raise ValueError(f"Unknown method: {config.training.method}")
