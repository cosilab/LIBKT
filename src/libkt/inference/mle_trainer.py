"""Maximum-likelihood training engine for LIBKT."""

from __future__ import annotations

import logging
import time
from typing import Any

import torch
from tqdm import tqdm

from ..evaluation import build_evaluator
from .trainer import Trainer

logger = logging.getLogger(__name__)


class MLETrainer(Trainer):
    """Maximum-likelihood trainer for LIBKT."""

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        valid_loader: torch.utils.data.DataLoader | None = None,
        skills: list[Any] | None = None,
    ) -> list[dict]:
        """Run MLE training with validation-based early stopping."""
        tc = self.config.training

        self.history = []

        logger.info(
            "Starting training for %d epochs (method=%s).",
            tc.num_epochs,
            tc.method,
        )

        optimizer = self.build_optimizer(train_loader)
        scheduler = self.build_lr_scheduler(
            optimizer,
            float(getattr(tc, "learning_rate_decay_gamma", 1.0)),
        )
        start_epoch = self.restore_training_state(optimizer, scheduler)
        if start_epoch <= 1:
            self.history = []
        else:
            logger.info(
                "Resuming MLE training at epoch %d/%d.",
                start_epoch,
                tc.num_epochs,
            )

        best_nll = float("inf")
        best_valid_metric: float = float("-inf")
        best_train_state = self.clone_model_state()
        best_valid_state = self.clone_model_state()
        no_improvement_epochs = 0
        used_validation_monitor = False

        validation_epoch = int(getattr(tc, "validation_epoch", 5))
        validation_patience = int(getattr(tc, "validation_patience", 15))
        validation_metric = str(getattr(tc, "validation_metric", "auc"))

        completed_epoch = start_epoch - 1
        if start_epoch > tc.num_epochs:
            logger.info(
                "Checkpoint already reached epoch %d; skipping training.",
                completed_epoch,
            )

        for epoch in range(start_epoch, tc.num_epochs + 1):
            t0 = time.time()

            # ---- Train epoch ------------------------------------------
            train_nll = 0.0
            for batch in tqdm(train_loader, desc="Epoch %d" % epoch):
                optimizer.zero_grad()
                ll, *_ = self.model.forward(**batch)
                train_nll -= float(ll.item())

                if not ll.requires_grad:
                    continue

                (-ll).backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            t1 = time.time()

            epoch_entry = {
                "epoch": epoch,
                "train_nll": train_nll,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "time": t1 - t0,
            }
            self.history.append(epoch_entry)

            # ---- Logging ----------------------------------------------
            if epoch % tc.log_every == 0 or epoch == 1:
                logger.info(
                    "[Epoch %d/%d] train NLL: %.4f | time %.2fs",
                    epoch,
                    tc.num_epochs,
                    train_nll,
                    t1 - t0,
                )
            self.maybe_save_checkpoint(epoch, optimizer, scheduler)
            completed_epoch = epoch

            train_improved = train_nll < best_nll
            if train_improved:
                best_nll = train_nll
                best_train_state = self.clone_model_state()

            if valid_loader is not None and epoch % validation_epoch == 0:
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

                    logger.info(
                        "[Epoch %d/%d] valid %s: %.4f | best: %.4f | no-improve: %d/%d",
                        epoch,
                        tc.num_epochs,
                        validation_metric,
                        float(valid_value),
                        float(best_valid_metric),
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
                        break

            # ---- Check-pointing & early stopping ----------------------
            if valid_loader is None:
                if train_improved:
                    no_improvement_epochs = 0
                else:
                    no_improvement_epochs += 1

                if tc.patience > 0 and no_improvement_epochs >= tc.patience:
                    logger.info(
                        "Early stopping triggered at epoch %d "
                        "(no train NLL improvement for %d epochs).",
                        epoch,
                        tc.patience,
                    )
                    break

        if used_validation_monitor and best_valid_metric is not None:
            self.restore_model_state(best_valid_state)
            logger.info(
                "Training complete. Restored best checkpoint by validation %s=%.4f.",
                validation_metric,
                best_valid_metric,
            )
        else:
            self.restore_model_state(best_train_state)
            logger.info("Training complete. Restored best checkpoint by train NLL.")

        self.save_checkpoint(
            completed_epoch,
            optimizer,
            scheduler,
            filename="model_state.pt",
        )
        return self.history
