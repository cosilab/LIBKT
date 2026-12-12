from __future__ import annotations

import pytest


def test_irt_uses_qmatrix_as_optional_trainable_loading() -> None:
    torch = pytest.importorskip("torch")
    from libkt.model.baselines.irt import ItemResponseTheory

    qmatrix = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
        ]
    )
    prior = torch.tensor(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]
    )

    fixed_model = ItemResponseTheory(
        num_students=2,
        num_skills=3,
        num_rubrics=2,
        qmatrix=qmatrix,
        priors={"prior": prior},
        update_qmatrix=False,
    )

    assert fixed_model.num_skills == 3
    assert fixed_model.D == 3
    assert fixed_model.student_ability.shape == (2, 3)
    torch.testing.assert_close(fixed_model.student_ability.detach(), prior)
    torch.testing.assert_close(fixed_model.get_loading_factor(), qmatrix)
    torch.testing.assert_close(fixed_model.qmatrix, qmatrix)
    assert "loading_logits" not in dict(fixed_model.named_parameters())
    assert "loading_logits" in dict(fixed_model.named_buffers())

    trainable_model = ItemResponseTheory(
        num_students=2,
        num_rubrics=2,
        qmatrix=qmatrix,
        update_qmatrix=True,
    )

    assert trainable_model.num_skills == 3
    assert trainable_model.D == 3
    assert "loading_logits" in dict(trainable_model.named_parameters())
    assert "loading_logits" not in dict(trainable_model.named_buffers())
    torch.testing.assert_close(trainable_model.qmatrix.detach(), qmatrix)


def test_irt_d_resolves_to_skill_dimension() -> None:
    torch = pytest.importorskip("torch")
    from libkt.model.baselines.irt import ItemResponseTheory

    model = ItemResponseTheory(num_students=2, num_rubrics=4, D=3)

    assert model.num_skills == 3
    assert model.D == 3
    assert model.student_ability.shape == (2, 3)
    torch.testing.assert_close(
        model.get_loading_factor(),
        torch.full((4, 3), 1.0 / 3.0),
    )
