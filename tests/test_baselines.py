"""Current-package regression tests ported from the original baseline suite."""

import pytest


def test_libkt_style_metrics_for_binary_predictions() -> None:
    torch = pytest.importorskip("torch")
    from libkt.evaluation.metrics import compute_metrics

    metrics = compute_metrics(
        torch.tensor([0, 1, 1, 0]),
        torch.tensor([0.1, 0.9, 0.8, 0.2]),
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["auc"] == 1.0


def test_libkt_dbkt_transition_parameters_are_optimizer_leaves() -> None:
    torch = pytest.importorskip("torch")
    from libkt.model.baselines.dbkt import DynamicBayesianKnowledgeTracing

    model = DynamicBayesianKnowledgeTracing(
        num_students=3,
        num_skills=2,
        num_rubrics=2,
        qmatrix=[[1, 0], [0, 1]],
    )

    parameters = list(model.get_transition_parameters(torch.tensor([0, 2])))

    assert all(parameter.is_leaf for parameter in parameters)
    torch.optim.Adam(parameters, lr=0.01)


def test_libkt_dbkt_initializes_cuda_qmatrix_with_cpu_priors() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to exercise mixed-device initialization.")

    from libkt.model.baselines.dbkt import DynamicBayesianKnowledgeTracing

    qmatrix = torch.tensor(
        [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        device="cuda",
    )
    priors = {
        "guessing": torch.tensor([-2.0, -1.0, -0.5]),
        "slipping": torch.tensor([-2.5, -1.5, -0.25]),
    }

    model = DynamicBayesianKnowledgeTracing(
        num_students=2,
        num_skills=2,
        num_rubrics=3,
        qmatrix=qmatrix,
        priors=priors,
        device=torch.device("cuda"),
    )

    assert model.qmatrix.device.type == "cuda"
    assert model.guess_logits.device.type == "cuda"
    assert torch.isfinite(model.guess_logits).all()
