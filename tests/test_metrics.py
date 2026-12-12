"""
Tests for evaluation metrics.
"""

import pytest
import torch

from libkt.evaluation.metrics import (
    compute_metrics,
    compute_solution_balanced_accuracy,
)


@pytest.mark.parametrize(
    ("truth", "prediction", "expected"),
    [
        ([1, 1, 1, 2, 3], [1, 1, 1, 1, 1], 1 / 3),
        ([1, 1, 1, 2], [1, 1, 1, 2], 1.0),
        ([1, 1, 1, 2], [1, 0, 1, 2], 5 / 6),
        ([1, 1, 2, 2], [0, 3, 0, 3], 0.0),
        ([2, 2, 2], [2, 0, 1], 1 / 3),
        ([2, 2], [2, 2], 1.0),
        ([], [], 0.0),
    ],
)
def test_solution_balanced_accuracy(truth, prediction, expected):
    assert compute_solution_balanced_accuracy(truth, prediction) == pytest.approx(
        expected
    )


def test_solution_balanced_accuracy_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        compute_solution_balanced_accuracy([1], [])


class TestMetrics:

    def test_perfect_prediction(self):
        y_true = torch.tensor([1, 0, 1, 0, 1]).float()
        y_pred = torch.tensor([0.9, 0.1, 0.9, 0.1, 0.9])
        m = compute_metrics(y_true, y_pred)
        assert m["accuracy"] == 1.0
        assert m["auc"] == 1.0
        assert m["f1"] == 1.0
        assert m["log_loss"] < 0.2

    def test_worst_prediction(self):
        y_true = torch.tensor([1, 0, 1, 0]).float()
        y_pred = torch.tensor([0.1, 0.9, 0.1, 0.9])
        m = compute_metrics(y_true, y_pred)
        assert m["accuracy"] == 0.0

    def test_missing_values_excluded(self):
        y_true = torch.tensor([1, -1, 0, 1, -1]).float()
        y_pred = torch.tensor([0.9, 0.5, 0.1, 0.9, 0.5])
        m = compute_metrics(y_true, y_pred)
        # Only 3 valid entries → should compute fine
        assert m["accuracy"] == 1.0

    def test_empty_after_filtering(self):
        y_true = torch.tensor([-1, -1]).float()
        y_pred = torch.tensor([0.5, 0.5])
        m = compute_metrics(y_true, y_pred)
        assert m["accuracy"] == 0.0

    def test_auc_all_positive(self):
        y_true = torch.tensor([1, 1, 1]).float()
        y_pred = torch.tensor([0.8, 0.9, 0.7])
        m = compute_metrics(y_true, y_pred)
        assert m["auc"] == 0.5  # undefined case → baseline

    def test_2d_input(self):
        y_true = torch.tensor([[1, 0], [0, 1]]).float()
        y_pred = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
        m = compute_metrics(y_true, y_pred)
        assert m["accuracy"] == 1.0
