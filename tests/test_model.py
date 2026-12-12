"""
Tests for the transition and emission model components.
"""

import torch
import pytest

from libkt.model.dbn import LIBKTModel
from libkt.model.emission import EmissionModel
from libkt.model.transition import TransitionModel


def _build_libkt_model() -> LIBKTModel:
    qmatrix = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    priors = {
        "discrimination": torch.tensor([0.7, 1.1]),
        "difficulty": torch.tensor([-0.2, 0.3]),
        "guessing": torch.tensor([-2.2, -1.8]),
        "slipping": torch.tensor([-2.0, -1.7]),
        "prior": torch.tensor([-0.6, 0.2]),
        "beta": torch.tensor([-1.1, -0.4]),
        "eta": torch.tensor([-2.3, -2.0]),
        "gamma": {},
    }
    return LIBKTModel(
        num_students=1,
        num_skills=2,
        num_rubrics=2,
        qmatrix=qmatrix,
        skill_graph={},
        priors=priors,
        device=torch.device("cpu"),
    )


class TestTransitionModel:
    """Tests for the reparameterised transition model."""

    def test_state_dict_roundtrip(self):
        tm = TransitionModel(num_skills=2, skill_graph={1: [0]})
        with torch.no_grad():
            tm.prior.fill_(-0.4)
            tm.beta.fill_(0.7)
            tm.eta.fill_(0.2)
            tm.gamma["1"].fill_(-0.8)
            tm.solution_rationality.fill_(0.6)
        sd = tm.state_dict()
        tm2 = TransitionModel(num_skills=2, skill_graph={1: [0]})
        registered = dict(tm2.named_parameters())
        tm2.load_state_dict(sd)
        for name, parameter in tm.named_parameters():
            restored = dict(tm2.named_parameters())[name]
            torch.testing.assert_close(parameter, restored)
            assert restored is registered[name]
            assert restored.data_ptr() != parameter.data_ptr()


class TestEmissionModel:
    """Tests for the IRT-style emission model."""

    @pytest.mark.parametrize("trainable_loading", [False, True])
    def test_restoration_preserves_registered_storage(self, trainable_loading):
        source = EmissionModel(
            2, 2, qmatrix=torch.eye(2), update_qmatrix=trainable_loading
        )
        target = EmissionModel(2, 2, update_qmatrix=trainable_loading)
        registered = dict(target.named_parameters())
        target.load_state_dict(source.state_dict())
        for name, parameter in source.named_parameters():
            restored = dict(target.named_parameters())[name]
            torch.testing.assert_close(parameter, restored)
            assert restored is registered[name]
            assert restored.data_ptr() != parameter.data_ptr()
        target.to(dtype=torch.float64)
        assert target.loading.dtype == torch.float64
        assert target.prob_correct(torch.ones(2), 0).dtype == torch.float64

    def test_direct_scoring_matches_dbn_probabilities(self):
        model = _build_libkt_model()
        states = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8]])
        expected = model.mf_emission_probs(states, *model.get_emission_constrained())
        actual = torch.stack(
            [model.emission_model.prob_correct(states, index) for index in range(2)],
            dim=-1,
        )
        torch.testing.assert_close(actual, expected)

    def test_discrimination_is_initialized_in_inverse_softplus_space(self):
        initial = torch.tensor([0.5, 1.0, 2.0])
        em = EmissionModel(
            num_skills=2,
            num_rubrics=3,
            init_a=initial,
        )

        assert torch.allclose(torch.nn.functional.softplus(em.a), initial)

    def test_state_dict_roundtrip(self):
        em = EmissionModel(num_skills=2, num_rubrics=3)
        sd = em.state_dict()
        em2 = EmissionModel(num_skills=2, num_rubrics=3)
        em2.load_state_dict(sd)
        assert torch.allclose(em.a, em2.a)
        assert torch.allclose(em.loading, em2.loading)


class TestLIBKTModel:
    """Tests for DBN-level sequence handling."""

    @pytest.mark.parametrize("observation", [0.0, 1.0])
    def test_belief_update_matches_exact_single_skill_posterior(
        self,
        observation,
    ):
        model = LIBKTModel(
            num_students=1,
            num_skills=1,
            num_rubrics=1,
            qmatrix=torch.ones((1, 1)),
            skill_graph={},
            priors={
                "discrimination": torch.ones(1),
                "difficulty": torch.zeros(1),
                "guessing": torch.full((1,), torch.logit(torch.tensor(0.1))),
                "slipping": torch.full((1,), torch.logit(torch.tensor(0.1))),
                "prior": torch.zeros(1),
                "beta": torch.zeros(1),
                "eta": torch.zeros(1),
                "gamma": {},
            },
        )
        a, b, c, d, loading = model.get_emission_constrained()
        prior = torch.tensor([[0.25]])
        observed = torch.ones((1, 1), dtype=torch.bool)

        updated = model.mf_update_beliefs(
            prior,
            torch.tensor([[observation]]),
            observed,
            a,
            b,
            c,
            d,
            loading,
        )

        state_likelihoods = model.mf_emission_probs(
            torch.tensor([[0.0], [1.0]]),
            a,
            b,
            c,
            d,
            loading,
        ).flatten()
        if observation == 0.0:
            state_likelihoods = 1.0 - state_likelihoods
        expected = prior.item() * state_likelihoods[1]
        expected = expected / (expected + (1.0 - prior.item()) * state_likelihoods[0])
        assert updated.item() == pytest.approx(expected.item(), abs=1e-6)

    def test_belief_update_leaves_unconnected_skill_unchanged(self):
        model = _build_libkt_model()
        a, b, c, d, loading = model.get_emission_constrained()
        prior = torch.tensor([[0.25, 0.75]])

        updated = model.mf_update_beliefs(
            prior,
            torch.tensor([[1.0, -1.0]]),
            torch.tensor([[True, False]]),
            a,
            b,
            c,
            d,
            loading,
        )

        assert updated[0, 1].item() == prior[0, 1].item()

    def test_belief_update_marginalizes_coupled_skill_posterior_exactly(self):
        model = LIBKTModel(
            num_students=1,
            num_skills=2,
            num_rubrics=1,
            qmatrix=torch.tensor([[1.0, 1.0]]),
            skill_graph={},
            priors={
                "discrimination": torch.ones(1),
                "difficulty": torch.zeros(1),
                "guessing": torch.full((1,), torch.logit(torch.tensor(0.1))),
                "slipping": torch.full((1,), torch.logit(torch.tensor(0.1))),
                "prior": torch.zeros(2),
                "beta": torch.zeros(2),
                "eta": torch.zeros(2),
                "gamma": {},
            },
        )
        a, b, c, d, loading = model.get_emission_constrained()
        prior = torch.tensor([[0.25, 0.75]])

        updated = model.mf_update_beliefs(
            prior,
            torch.tensor([[1.0]]),
            torch.tensor([[True]]),
            a,
            b,
            c,
            d,
            loading,
        )

        states = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        state_prior = torch.prod(
            states * prior + (1.0 - states) * (1.0 - prior),
            dim=1,
        )
        likelihood = model.mf_emission_probs(
            states,
            a,
            b,
            c,
            d,
            loading,
        ).flatten()
        posterior = state_prior * likelihood
        posterior = posterior / posterior.sum()
        expected = posterior @ states

        assert torch.allclose(updated[0], expected, atol=1e-6)

    def test_emission_asymptotes_are_strictly_ordered(self):
        model = _build_libkt_model()
        with torch.no_grad():
            model.emission_model.c.fill_(5.0)
            model.emission_model.d.fill_(5.0)

        _, _, guessing, slipping, _ = model.get_emission_constrained()

        assert torch.all(guessing < 1.0 - slipping)

    def test_empty_response_timestep_does_not_update_beliefs(self):
        model = _build_libkt_model()
        a, b, c, d, loading = model.get_emission_constrained()
        q_skills = torch.tensor([[0.25, 0.75]], requires_grad=True)
        obs_t = torch.tensor([[-1.0, -1.0]])
        observed = torch.zeros((1, 2), dtype=torch.bool)

        updated = model.mf_update_beliefs(
            q_skills,
            obs_t,
            observed,
            a,
            b,
            c,
            d,
            loading,
        )

        assert torch.allclose(updated, q_skills.detach())
        assert not updated.requires_grad

    def test_forward_keeps_empty_response_timestep(self):
        model = _build_libkt_model()
        observations = torch.tensor([[[1, -1], [-1, -1], [-1, 0]]])
        mask = observations.eq(-1)

        ll, p_emit, _ = model.forward(
            index=torch.tensor([0], dtype=torch.long),
            observations=observations,
            mask=mask,
            length=torch.tensor([3], dtype=torch.long),
        )

        assert ll.requires_grad
        assert len(p_emit) == 3
        ll.backward()
