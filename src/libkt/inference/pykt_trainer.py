"""Trainer implementation for pykt-library baseline models."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset

from ..config import ExperimentConfig
from ..model.baselines.pykt import (
    PyKTExport,
    PyKTKnowledgeTracing,
    _build_pykt_model,
    _build_rkt_relation,
    _evaluate_time_steps,
    _export_pykt_data,
    _make_loader,
    _model_data_config,
    _move_to_device,
    _prepare_model_config,
    _prepare_sidecar_files,
    _set_seed,
    _set_torch_mode,
    _state_dict_to_cpu,
    _training_loss,
    _update_hcgkt_target_network,
    _write_json,
)
from .trainer import Trainer

logger = logging.getLogger(__name__)


def _run_pykt_model(
    export: PyKTExport,
    model_name: str,
    output_dir: Path,
    *,
    qmatrix: torch.Tensor | np.ndarray | None = None,
    skill_graph: dict[int, list[int]] | None = None,
    epochs: int = 50,
    batch_size: int = 32,
    patience: int = 10,
    seed: int = 42,
    device: str | None = None,
    overrides: dict[str, Any] | None = None,
    shuffle: bool = True,
    include_testcase_scores: bool = False,
) -> tuple[nn.Module, dict[str, Any], dict[str, float]]:
    """Train one pykt model and return model, config, and validation metrics."""
    started = time.time()
    _set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_device = torch.device(
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    data_config = _model_data_config(model_name, export, qmatrix=qmatrix)
    model_config, emb_type, learning_rate = _prepare_model_config(
        model_name, export, overrides=overrides
    )
    _prepare_sidecar_files(model_name, data_config)

    model = _build_pykt_model(
        model_name,
        model_config,
        data_config,
        emb_type,
        qmatrix=qmatrix,
        skill_graph=skill_graph,
    )
    model.to(resolved_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_records = export.train_records
    valid_records = export.valid_records or export.train_records
    if not train_records:
        raise ValueError("No training interactions available for baseline training.")

    train_loader = _make_loader(
        train_records,
        export,
        model_name,
        batch_size=batch_size,
        shuffle=shuffle,
        qmatrix=qmatrix,
    )
    valid_loader = _make_loader(
        valid_records,
        export,
        model_name,
        batch_size=batch_size,
        shuffle=False,
        qmatrix=qmatrix,
    )
    rel = _build_rkt_relation(export) if model_name == "rkt" else None

    best_auc = float("-inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        epoch_started = time.time()
        train_losses: list[float] = []
        _set_torch_mode(model, True)

        for batch in train_loader:
            batch = _move_to_device(batch, resolved_device)
            dcur = batch["dcur"]
            dgaps = batch["dgaps"]
            loss = _training_loss(model, model_name, dcur, dgaps, rel)

            optimizer.zero_grad()
            loss.backward()
            if model_name == "rkt":
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), getattr(model, "grad_clip", 10)
                )
            elif model_name == "dtransformer":
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            elif model_name == "hcgkt":
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), getattr(model, "grad_clip", 10) or 10
                )
            optimizer.step()
            if model_name == "hcgkt":
                _update_hcgkt_target_network(model)
            train_losses.append(float(loss.detach().cpu()))

        _set_torch_mode(model, False)
        valid_metrics, _ = _evaluate_time_steps(
            model,
            valid_loader,
            valid_records,
            model_name,
            device=resolved_device,
            rel=rel,
            include_testcase_scores=include_testcase_scores,
        )
        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        current_auc = float(valid_metrics.get("auc", 0.0))
        improved = current_auc > best_auc + 1e-6
        if improved:
            best_auc = current_auc
            best_epoch = epoch
            best_state = _state_dict_to_cpu(model)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_metrics": valid_metrics,
                "elapsed_seconds": time.time() - epoch_started,
                "is_best": improved,
            }
        )
        logger.info(
            "%s epoch %d/%d train_loss=%.5f valid_auc=%.4f",
            model_name,
            epoch,
            epochs,
            train_loss,
            current_auc,
        )

        if patience > 0 and best_epoch and epoch - best_epoch >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    _set_torch_mode(model, False)
    valid_metrics, _ = _evaluate_time_steps(
        model,
        valid_loader,
        valid_records,
        model_name,
        device=resolved_device,
        rel=rel,
        include_testcase_scores=include_testcase_scores,
    )

    checkpoint = {
        "model_name": model_name,
        "emb_type": emb_type,
        "model_state_dict": _state_dict_to_cpu(model),
        "model_config": model_config,
        "data_config": data_config,
        "best_epoch": best_epoch,
        "seed": seed,
    }
    if rel is not None:
        checkpoint["rkt_relation"] = rel
    torch.save(checkpoint, output_dir / "model_state.pt")

    run_config: dict[str, Any] = {
        "model_name": model_name,
        "emb_type": emb_type,
        "model_config": model_config,
        "data_config": data_config,
        "learning_rate": learning_rate,
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "batch_size": batch_size,
        "patience": patience,
        "seed": seed,
        "device": str(resolved_device),
        "sequence_length": export.sequence_length,
        "output_dir": str(output_dir),
    }
    _write_json(output_dir / "config.json", run_config)
    _write_json(
        output_dir / "training_history.json",
        {
            "history": history,
            "best_epoch": best_epoch,
            "best_validation_auc": best_auc if best_auc != float("-inf") else 0.0,
            "elapsed_seconds": time.time() - started,
        },
    )
    _write_json(
        output_dir / "validation_metrics.json",
        {
            "validation_metrics": valid_metrics,
            "best_epoch": best_epoch,
        },
    )

    return model, run_config, valid_metrics


class PyKTTrainer(Trainer):
    """Trainer bridge for pykt models.

    pykt models do not optimize LIBKT's DBN likelihood, so this trainer owns
    the pykt BCE training loop and stores the fitted inner model back on the
    ``PyKTKnowledgeTracing`` adapter.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        model: PyKTKnowledgeTracing,
        output_dir: str | Path = "outputs",
    ) -> None:
        if not isinstance(model, PyKTKnowledgeTracing):
            raise TypeError("PyKTTrainer requires a PyKTKnowledgeTracing model.")
        super().__init__(config, model, output_dir=output_dir)
        self.model: PyKTKnowledgeTracing
        self._runtime_train_loader: torch.utils.data.DataLoader | None = None
        self._runtime_valid_loader: torch.utils.data.DataLoader | None = None
        self._runtime_mock_run = False

    def setup(self) -> None:
        """Move the adapter to the configured device."""
        super().setup()
        self.model._device_str = str(self.config.training.device)

    def set_runtime_context(self, **kwargs: Any) -> None:
        """Receive optional pipeline context from ``libkt.main``."""
        super().set_runtime_context(**kwargs)
        self._runtime_train_loader = kwargs.get("train_loader")
        self._runtime_valid_loader = kwargs.get("valid_loader")
        self._runtime_mock_run = bool(kwargs.get("mock_run", False))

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

    def _export_from_loaders(
        self,
        train_loader: torch.utils.data.DataLoader,
        valid_loader: torch.utils.data.DataLoader | None,
    ) -> PyKTExport:
        train_root, train_indices = self._unwrap_loader_dataset(train_loader)
        if not hasattr(train_root, "dataset"):
            raise TypeError(
                "PyKTTrainer expects loaders built from libkt.data.LIBKTDataset."
            )

        valid_indices: list[int] = []
        if valid_loader is not None:
            valid_root, valid_indices = self._unwrap_loader_dataset(valid_loader)
            if valid_root is not train_root:
                raise ValueError("Train and validation loaders use different datasets.")

        return _export_pykt_data(
            train_root.dataset,
            output_dir=self.output_dir,
            seed=int(self.config.training.seed),
            mock_run=self._runtime_mock_run,
            max_time_steps=int(
                getattr(
                    train_root,
                    "max_time_steps",
                    getattr(self.config.data, "max_time_steps", -1),
                )
            ),
            split_indices={"train": train_indices, "valid": valid_indices},
            split_source="dataloader_mock" if self._runtime_mock_run else "dataloader",
            libkt_dataset=train_root,
        )

    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        valid_loader: torch.utils.data.DataLoader | None = None,
        skills: list[Any] | None = None,
    ) -> list[dict]:
        """Run pykt training and cache the fitted inner model on the adapter."""
        del skills
        tc = self.config.training
        export = self._export_from_loaders(train_loader, valid_loader)
        self.model._export = export
        self.model._rkt_relation = (
            _build_rkt_relation(export) if self.model.model_name == "rkt" else None
        )

        inner_model, run_config, valid_metrics = _run_pykt_model(
            export,
            self.model.model_name,
            self.output_dir,
            qmatrix=self.model.qmatrix,
            skill_graph=self.model._skill_graph,
            epochs=int(getattr(tc, "num_epochs", 50)),
            batch_size=int(getattr(tc, "batch_size", 32)),
            patience=int(getattr(tc, "validation_patience", 10)),
            seed=int(getattr(tc, "seed", 42)),
            device=str(getattr(tc, "device", self.model._device_str)),
            shuffle=bool(getattr(tc, "shuffle_train", True)),
            include_testcase_scores=bool(getattr(tc, "include_testcase_scores", False)),
        )

        self.model._inner_model = inner_model
        self.model._run_config = run_config
        self.model._test_metrics = None
        self.model._predictions = None
        self.model._trained = True

        history_path = self.output_dir / "training_history.json"
        if history_path.exists():
            with open(history_path, encoding="utf-8") as f:
                payload = json.load(f)
            self.history = list(payload.get("history", []))
        else:
            self.history = []

        logger.info(
            "PyKT %s training complete - validation metrics: %s",
            self.model.model_name,
            valid_metrics,
        )
        return self.history

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Load a pykt checkpoint saved by ``_run_pykt_model``."""
        checkpoint_path = self.resolve_checkpoint_path(path)
        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        if "model_state_dict" not in payload:
            return super().load_checkpoint(checkpoint_path)

        model_name = str(payload.get("model_name", self.model.model_name))
        emb_type = str(payload["emb_type"])
        model_config = dict(payload["model_config"])
        data_config = dict(payload["data_config"])
        if model_name in {"lpkt", "hcgkt"}:
            data_config["num_c"] = int(self.model.qmatrix.shape[1])
        _prepare_sidecar_files(model_name, data_config)
        inner_model = _build_pykt_model(
            model_name,
            model_config,
            data_config,
            emb_type,
            qmatrix=self.model.qmatrix,
            skill_graph=self.model._skill_graph,
        )
        inner_model.load_state_dict(payload["model_state_dict"])
        inner_model.to(self.config.training.device)
        _set_torch_mode(inner_model, False)

        self.model._inner_model = inner_model
        relation = payload.get("rkt_relation")
        self.model._rkt_relation = (
            np.asarray(relation, dtype=np.float32) if relation is not None else None
        )
        self.model._run_config = {
            "model_name": model_name,
            "emb_type": emb_type,
            "model_config": model_config,
            "data_config": data_config,
            "best_epoch": payload.get("best_epoch", 0),
            "seed": payload.get("seed", self.config.training.seed),
        }
        self.model._trained = True
        self._resume_payload = payload
        self._resume_epoch = int(payload.get("best_epoch", 0)) + 1
        logger.info("Loaded PyKT checkpoint from %s.", checkpoint_path)
        return payload

    def save_history(self, filename: str = "training_history.json") -> None:
        """Keep the richer pykt training-history artifact written by pykt."""
        path = self.output_dir / filename
        if path.exists():
            logger.info("PyKT training history already saved to %s.", path)
            return
        super().save_history(filename=filename)
