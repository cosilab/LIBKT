"""Basic installed distribution and CPU model checks."""

from importlib import import_module
from importlib.metadata import metadata, version

import pytest
import torch

import libkt
from libkt.model.baselines.bkt import BayesianKnowledgeTracing


@pytest.mark.parametrize(
    "module",
    [
        "libkt.main",
        "libkt.main_eval",
        "libkt.analysis.find_wrong_rubric_prediction",
        "libkt.analysis.compute_skill_rubric_correlation",
    ],
)
def test_entrypoint_modules_import(module):
    import_module(module)


def test_installed_metadata():
    assert version("libkt") == libkt.__version__
    assert metadata("libkt")["License-Expression"] == "MIT"


def test_bkt_cpu_forward_and_backward():
    model = BayesianKnowledgeTracing(num_students=2, num_rubrics=1)
    observations = torch.tensor([[[1.0], [1.0]], [[0.0], [0.0]]])
    log_likelihood, predictions, belief = model(
        index=torch.tensor([0, 1]),
        observations=observations,
        mask=torch.zeros_like(observations, dtype=torch.bool),
        length=torch.tensor([2, 2]),
    )

    assert torch.isfinite(log_likelihood)
    assert len(predictions) == 2
    assert predictions[1][0, 0] > predictions[1][1, 0]
    assert belief[0] > belief[1]
    (-log_likelihood).backward()
    assert model.prior_logits.grad is not None
    assert torch.isfinite(model.prior_logits.grad).all()
