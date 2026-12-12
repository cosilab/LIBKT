import torch
from torch.utils.data import DataLoader, Dataset

from libkt.config import ExperimentConfig
from libkt.inference.em_trainer_exact import EMTrainerExact, _sanitize_probs
from libkt.model.dbn import LIBKTModel


class _IndexedDataset(Dataset):
    def __init__(self, indices):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return torch.tensor(self.indices[index], dtype=torch.long)


def _build_trainer(tmp_path):
    config = ExperimentConfig(exp_name="unit")
    config.training.device = "cpu"
    config.training.learning_rate = 0.01

    qmatrix = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ]
    )
    skill_graph = {1: [0], 2: [0, 1]}
    priors = {
        "discrimination": torch.tensor([0.7, 1.1, 1.5, 0.9]),
        "difficulty": torch.tensor([-0.2, 0.3, 0.6, -0.4]),
        "guessing": torch.tensor([-2.2, -1.8, -1.5, -2.0]),
        "slipping": torch.tensor([-2.0, -1.7, -2.3, -1.4]),
        "prior": torch.tensor([[-0.6, 0.2, 0.8], [-0.4, 0.1, 0.5]]),
        "beta": torch.tensor([[-1.1, -0.4, -0.8], [-0.9, -0.6, -0.7]]),
        "eta": torch.tensor([[-2.3, -2.0, -1.9], [-2.1, -1.8, -2.2]]),
        "gamma": {
            1: torch.tensor([[-0.3], [0.2]]),
            2: torch.tensor([[0.1, -0.2], [0.05, -0.1]]),
        },
    }
    model = LIBKTModel(
        num_students=2,
        num_skills=3,
        num_rubrics=4,
        qmatrix=qmatrix,
        skill_graph=skill_graph,
        priors=priors,
        device=torch.device("cpu"),
    )
    trainer = EMTrainerExact(config, model, output_dir=tmp_path)
    trainer.setup()
    return trainer


def _batch():
    observations = torch.tensor(
        [
            [[1, 0, -1, 1], [0, 1, 1, -1], [-1, -1, -1, -1]],
            [[0, -1, 1, 1], [1, 0, -1, 0], [-1, -1, -1, -1]],
        ],
        dtype=torch.long,
    )
    return {
        "index": torch.tensor([0, 1], dtype=torch.long),
        "observations": observations,
        "mask": observations.eq(-1),
        "length": torch.tensor([3, 2], dtype=torch.long),
    }


def _model_parameters(trainer):
    return list(trainer.model.get_emission_parameters()) + list(
        trainer.model.get_transition_parameters(torch.tensor([0, 1]))
    )


def _all_missing_batch():
    observations = torch.full((2, 2, 4), -1, dtype=torch.long)
    return {
        "index": torch.tensor([0, 1], dtype=torch.long),
        "observations": observations,
        "mask": torch.ones_like(observations, dtype=torch.bool),
        "length": torch.tensor([2, 2], dtype=torch.long),
        "metadata": [[[], []], [[], []]],
    }


def _slow_emission_log_likelihoods(trainer, batch, a, b, c, d, loading):
    observations = batch["observations"].to(trainer.device)
    mask = batch["mask"].to(trainer.device)
    length = batch["length"].to(trainer.device)
    B = observations.shape[0]
    N = trainer.model.num_skills
    T_max = int(length.max().item())
    emit_ll = torch.zeros((B, T_max, 2, N), device=trainer.device)

    for t in range(T_max):
        obs_t = observations[:, t, :]
        obs_mask_t = ~mask[:, t, :]
        if not bool(obs_mask_t.any()):
            continue

        for n in range(N):
            for v in (0, 1):
                probe = torch.full((B, 1, N), 0.5, device=trainer.device)
                probe[:, 0, n] = float(v)
                p_emit = trainer.model.mf_emission_probs(
                    probe,
                    a,
                    b,
                    c,
                    d,
                    loading,
                )
                p_emit = _sanitize_probs(p_emit.squeeze(1))
                obs_float = obs_t.float()
                log_p = obs_float * torch.log(p_emit) + (1.0 - obs_float) * torch.log(
                    1.0 - p_emit
                )
                emit_ll[:, t, v, n] = (log_p * obs_mask_t.float()).sum(dim=1)

    return emit_ll


def _slow_expected_emission_log_likelihood_related_states(
    trainer,
    batch,
    gamma_probs,
    a,
    b,
    c,
    d,
    loading,
):
    observations = batch["observations"].to(trainer.device)
    mask = batch["mask"].to(trainer.device)
    B, T_max, N = gamma_probs.shape
    rubric_skill_mask = trainer.model.qmatrix.to(trainer.device).abs() > 1e-6
    emit_log = torch.zeros((B, T_max), device=trainer.device, dtype=loading.dtype)

    for b_idx in range(B):
        for t in range(T_max):
            observed_t = ~mask[b_idx, t, :]
            if not bool(observed_t.any()):
                continue

            rubric_ids = torch.nonzero(observed_t, as_tuple=False).flatten()
            for rubric_idx in rubric_ids:
                skill_ids = torch.nonzero(
                    rubric_skill_mask[rubric_idx],
                    as_tuple=False,
                ).flatten()
                if skill_ids.numel() == 0:
                    skill_states = gamma_probs[b_idx, t].unsqueeze(0)
                    state_probs = torch.ones(
                        1,
                        device=trainer.device,
                        dtype=loading.dtype,
                    )
                else:
                    active_states = trainer._binary_skill_states(
                        int(skill_ids.numel()),
                        trainer.device,
                        loading.dtype,
                    )
                    skill_states = (
                        gamma_probs[b_idx, t]
                        .unsqueeze(0)
                        .expand(
                            active_states.shape[0],
                            N,
                        )
                        .clone()
                    )
                    skill_states[:, skill_ids] = active_states
                    state_probs = (
                        active_states * gamma_probs[b_idx, t, skill_ids]
                        + (1.0 - active_states)
                        * (1.0 - gamma_probs[b_idx, t, skill_ids])
                    ).prod(dim=1)

                for state, state_prob in zip(skill_states, state_probs):
                    emit_probs = trainer.model.mf_emission_probs(
                        state.unsqueeze(0),
                        a,
                        b,
                        c,
                        d,
                        loading,
                    ).squeeze(0)
                    emit_probs = _sanitize_probs(emit_probs)
                    p_r = emit_probs[rubric_idx]
                    obs_r = observations[b_idx, t, rubric_idx].to(dtype=loading.dtype)
                    log_likelihood = obs_r * torch.log(p_r) + (
                        1.0 - obs_r
                    ) * torch.log1p(-p_r)
                    emit_log[b_idx, t] += state_prob * log_likelihood

    return emit_log


def _build_wide_local_trainer(tmp_path, num_skills=8):
    config = ExperimentConfig(exp_name="wide-local")
    config.training.device = "cpu"
    config.training.learning_rate = 0.01
    config.training.em_emission_chunk_elements = 256

    qmatrix = torch.eye(num_skills)
    priors = {
        "discrimination": torch.full((num_skills,), 0.7),
        "difficulty": torch.linspace(-0.3, 0.3, num_skills),
        "guessing": torch.full((num_skills,), -2.0),
        "slipping": torch.full((num_skills,), -2.0),
        "prior": torch.full((1, num_skills), -0.2),
        "beta": torch.full((1, num_skills), -1.0),
        "eta": torch.full((1, num_skills), -2.0),
        "gamma": {},
    }
    model = LIBKTModel(
        num_students=1,
        num_skills=num_skills,
        num_rubrics=num_skills,
        qmatrix=qmatrix,
        skill_graph={},
        priors=priors,
        device=torch.device("cpu"),
    )
    trainer = EMTrainerExact(config, model, output_dir=tmp_path)
    trainer.setup()
    return trainer


def test_precompute_emission_log_likelihoods_matches_reference(tmp_path):
    trainer = _build_trainer(tmp_path)
    batch = _batch()
    a, b, c, d, loading = trainer.model.get_emission_constrained()

    actual = trainer._precompute_emission_log_likelihoods(
        batch["observations"],
        batch["mask"],
        batch["length"],
        a.detach(),
        b.detach(),
        c.detach(),
        d.detach(),
        loading.detach(),
    )
    expected = _slow_emission_log_likelihoods(
        trainer,
        batch,
        a.detach(),
        b.detach(),
        c.detach(),
        d.detach(),
        loading.detach(),
    )

    assert actual.shape == (2, 3, 2, 3)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(actual[:, 2], torch.zeros_like(actual[:, 2]))


def test_expected_emission_log_likelihood_related_states_matches_reference(tmp_path):
    trainer = _build_trainer(tmp_path)
    batch = _batch()
    a, b, c, d, loading = trainer.model.get_emission_constrained()
    gamma_probs = torch.tensor(
        [
            [[0.2, 0.4, 0.7], [0.6, 0.3, 0.5], [0.8, 0.1, 0.2]],
            [[0.5, 0.2, 0.4], [0.3, 0.7, 0.6], [0.9, 0.8, 0.1]],
        ],
        device=trainer.device,
        dtype=loading.dtype,
    )

    actual = trainer._expected_emission_log_likelihood_all_states(
        batch["observations"],
        batch["mask"],
        gamma_probs,
        a,
        b,
        c,
        d,
        loading,
    )
    expected = _slow_expected_emission_log_likelihood_related_states(
        trainer,
        batch,
        gamma_probs,
        a,
        b,
        c,
        d,
        loading,
    )

    assert actual.shape == (2, 3)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_expected_emission_enumerates_rubric_local_skill_sets(
    tmp_path,
    monkeypatch,
):
    trainer = _build_wide_local_trainer(tmp_path, num_skills=8)
    a, b, c, d, loading = trainer.model.get_emission_constrained()
    observations = torch.ones((1, 1, 8), dtype=torch.long)
    mask = torch.zeros_like(observations, dtype=torch.bool)
    gamma_probs = torch.full((1, 1, 8), 0.5, dtype=loading.dtype)

    def fail_full_state_table(*args, **kwargs):
        raise AssertionError("full timestep skill-union enumeration was used")

    seen_state_widths = []
    original_state_range = EMTrainerExact._binary_skill_state_range

    def recording_state_range(start, end, num_skills, device, dtype):
        seen_state_widths.append(num_skills)
        return original_state_range(start, end, num_skills, device, dtype)

    monkeypatch.setattr(trainer, "_binary_skill_states", fail_full_state_table)
    monkeypatch.setattr(trainer, "_binary_skill_state_range", recording_state_range)

    actual = trainer._expected_emission_log_likelihood_all_states(
        observations,
        mask,
        gamma_probs,
        a,
        b,
        c,
        d,
        loading,
    )

    assert actual.shape == (1, 1)
    assert torch.isfinite(actual).all()
    assert seen_state_widths
    assert max(seen_state_widths) == 1


def test_e_step_outputs_finite_posteriors_and_normalized_active_xi(tmp_path):
    trainer = _build_trainer(tmp_path)
    posteriors = trainer.e_step(_batch())

    gamma = posteriors["gamma"]
    xi = posteriors["xi"]

    assert gamma.shape == (2, 3, 3)
    assert xi.shape == (2, 3, 2, 2, 3)
    assert torch.isfinite(gamma).all()
    assert torch.isfinite(xi).all()
    assert ((gamma > 0.0) & (gamma < 1.0)).all()

    length = _batch()["length"].to(xi.device)
    for t in range(1, xi.shape[1]):
        active = length > t
        assert torch.allclose(
            xi[active, t].sum(dim=(1, 2)),
            torch.ones((int(active.sum().item()), 3), device=xi.device),
            atol=1e-5,
            rtol=1e-5,
        )


def test_e_step_handles_empty_sequences(tmp_path):
    trainer = _build_trainer(tmp_path)
    batch = {
        "index": torch.tensor([0, 1], dtype=torch.long),
        "observations": torch.empty((2, 0, 4), dtype=torch.long),
        "mask": torch.empty((2, 0, 4), dtype=torch.bool),
        "length": torch.tensor([0, 0], dtype=torch.long),
    }

    posteriors = trainer.e_step(batch)

    assert posteriors["gamma"].shape == (2, 0, 3)
    assert posteriors["xi"].shape == (2, 0, 2, 2, 3)


def test_m_step_skips_all_missing_timesteps(tmp_path):
    trainer = _build_trainer(tmp_path)
    batch = _all_missing_batch()
    posteriors = trainer.e_step(batch)
    parameters = _model_parameters(trainer)
    before = [param.detach().clone() for param in parameters]
    optimizer = torch.optim.Adam(parameters, lr=0.01)

    stats = trainer.m_step(batch, posteriors, optimizer)

    assert stats == {"nll": 0.0}
    for previous, current in zip(before, parameters):
        assert torch.equal(previous, current.detach())


def test_exact_trainer_optimizer_uses_foreach(tmp_path):
    trainer = _build_trainer(tmp_path)
    loader = DataLoader(_IndexedDataset([0, 1]), batch_size=2)

    optimizer = trainer.build_optimizer(loader)

    assert optimizer.param_groups[0]["foreach"] is True
