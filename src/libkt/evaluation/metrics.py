"""
Evaluation metrics
==================

Computes standard classification-style metrics for rubric score prediction:

* **Accuracy** — fraction of correctly predicted binary scores.
* **AUC** — Area Under the ROC Curve (per-rubric, then averaged).
* **Precision** — fraction of predicted positive scores that are correct.
* **Recall** — fraction of positive scores that are detected.
* **F1 Score** — harmonic mean of precision and recall.
* **Log-loss** — Binary cross-entropy loss.

Missing labels are encoded as ``-1`` and are excluded before metric
computation.
"""

from __future__ import annotations

import logging
from typing import Dict, Sequence

import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

TESTCASE_METRIC_NAMES = ("accuracy", "auc", "precision", "recall", "f1")


def compute_solution_balanced_accuracy(
    truth: Sequence[int], prediction: Sequence[int]
) -> float:
    """Return mean recall over solution classes present in the targets.

    Each solution class receives equal weight regardless of its frequency.
    Predictions of an unseen class (including solution 0 on a parse failure)
    count as mistakes without adding a class to the average. Empty targets
    return 0.0, matching the other evaluation metrics.
    """
    if len(truth) != len(prediction):
        raise ValueError("Solution targets and predictions must have equal lengths.")
    if len(truth) == 0:
        return 0.0
    return float(
        recall_score(
            truth,
            prediction,
            labels=sorted(set(truth)),
            average="macro",
            zero_division=0,
        )
    )


def compute_metrics(
    y_true: torch.Tensor,
    y_pred_prob: torch.Tensor,
    verbose: bool = True,
) -> Dict[str, float]:
    """Compute evaluation metrics for rubric score prediction.

    Parameters:
        y_true:       ``(N,)`` or ``(N, R)`` tensor of true binary scores (0/1).
        y_pred_prob:  ``(N,)`` or ``(N, R)`` tensor of predicted probabilities.

    Returns:
        Dictionary with keys ``"accuracy"``, ``"balanced_accuracy"``,
        ``"auc"``, ``"precision"``, ``"recall"``, ``"f1"``, and
        ``"log_loss"``.
    """
    y_true = y_true.float().flatten()
    y_pred_prob = y_pred_prob.float().flatten()

    assert (
        y_true.shape == y_pred_prob.shape
    ), f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred_prob.shape}"

    # Remove entries where true score is -1 (missing)
    valid = y_true >= 0
    y_true = y_true[valid]
    y_pred_prob = y_pred_prob[valid]
    y_pred = (y_pred_prob >= 0.5).float()

    if len(y_true) == 0:
        logger.warning("No valid samples for metric computation.")
        return {
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "auc": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "log_loss": 0.0,
        }

    # Accuracy
    accuracy = accuracy_score(y_true.cpu().numpy(), y_pred.cpu().numpy())

    # Balanced Accuracy
    balanced_accuracy = balanced_accuracy_score(
        y_true.cpu().numpy(), y_pred.cpu().numpy()
    )

    # Precision, recall, and F1 score for the positive rubric-score class.
    precision = precision_score(
        y_true.cpu().numpy(),
        y_pred.cpu().numpy(),
        zero_division=0,
    )
    recall = recall_score(
        y_true.cpu().numpy(),
        y_pred.cpu().numpy(),
        zero_division=0,
    )
    f1 = f1_score(
        y_true.cpu().numpy(),
        y_pred.cpu().numpy(),
        zero_division=0,
    )

    # Log-loss (binary cross-entropy)
    ll = log_loss(y_true.cpu().numpy(), y_pred_prob.cpu().numpy(), labels=[0, 1])

    # AUC is undefined when only one class is present; use 0.5 baseline.
    if torch.unique(y_true).numel() < 2:
        auc = 0.5
    else:
        auc = roc_auc_score(y_true.cpu().numpy(), y_pred_prob.cpu().numpy())

    metrics = {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "auc": auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "log_loss": ll,
    }

    if verbose:
        logger.info(
            "Metrics — Accuracy: %.4f | Balanced Accuracy: %.4f | AUC: %.4f | "
            "Precision: %.4f | Recall: %.4f | F1: %.4f | LogLoss: %.4f",
            accuracy,
            balanced_accuracy,
            auc,
            precision,
            recall,
            f1,
            ll,
        )
    return metrics


def compute_testcase_metrics(
    y_true: torch.Tensor,
    y_pred_prob: torch.Tensor,
) -> Dict[str, float]:
    """Compute the requested testcase metrics with ``testcase_`` prefixes."""
    metrics = compute_metrics(y_true, y_pred_prob, verbose=False)
    return {f"testcase_{name}": float(metrics[name]) for name in TESTCASE_METRIC_NAMES}
