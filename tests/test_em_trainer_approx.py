import torch
from torch.utils.data import DataLoader, Dataset

from libkt.config import ExperimentConfig
from libkt.data.schema import Question, Rubric, Skill
from libkt.inference.em_trainer_approx import EMTrainerApprox, _sanitize_probs
from libkt.llm.likelihood import LLMLikelihood
from libkt.model.dbn import LIBKTModel


class _IndexedDataset(Dataset):
    def __init__(self, indices):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return torch.tensor(self.indices[index], dtype=torch.long)


def _build_trainer(tmp_path, num_particles=8):
    config = ExperimentConfig(exp_name="unit")
    config.training.device = "cpu"
    config.training.learning_rate = 0.01
    config.training.em_num_particles = num_particles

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
        "prior": torch.tensor([-0.6, 0.2, 0.8]),
        "beta": torch.tensor([-1.1, -0.4, -0.8]),
        "eta": torch.tensor([-2.3, -2.0, -1.9]),
        "gamma": {
            1: torch.tensor([-0.3]),
            2: torch.tensor([0.1, -0.2]),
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
    trainer = EMTrainerApprox(config, model, output_dir=tmp_path)
    trainer.setup()
    return trainer


def _batch():
    observations = torch.tensor(
        [
            [[1, 0, -1, 1], [0, 1, 1, -1], [1, -1, 0, 1]],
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


def _slow_transition_probabilities(trainer, s_prev, beta, eta, gamma):
    out = torch.zeros_like(s_prev)
    sample_dims = s_prev.shape[1:-1]

    for n in range(trainer.model.num_skills):
        prereqs = trainer.model.skill_graph.get(n, [])
        s_prev_n = s_prev[..., n]
        beta_n = beta[:, n].view(-1, *([1] * len(sample_dims)))
        eta_n = eta[:, n].view(-1, *([1] * len(sample_dims)))

        if len(prereqs) == 0:
            out[..., n] = beta_n * (1.0 - s_prev_n) + (1.0 - eta_n) * s_prev_n
            continue

        gamma_n = gamma[n].view(-1, *([1] * len(sample_dims)), len(prereqs))
        prereq_s = s_prev[..., prereqs]
        mf_prod_un = torch.prod(prereq_s + (1.0 - prereq_s) * gamma_n, dim=-1)
        p_learn = beta_n * mf_prod_un
        mf_prod_le = torch.prod(prereq_s * gamma_n + (1.0 - prereq_s), dim=-1)
        p_retain = 1.0 - eta_n * mf_prod_le

        out[..., n] = (1.0 - s_prev_n) * p_learn + s_prev_n * p_retain

    return _sanitize_probs(out)


def _slow_complete_log_joint(
    trainer,
    observations,
    mask,
    length,
    skill_samples,
    a,
    b,
    c,
    d,
    loading,
    prior,
    beta,
    eta,
    gamma,
):
    B, K, T_max, _ = skill_samples.shape
    length = torch.clamp(length.to(torch.long), min=0, max=T_max)
    valid_time = torch.arange(T_max, device=skill_samples.device).unsqueeze(
        0
    ) < length.unsqueeze(1)

    total = torch.zeros((B, K), device=skill_samples.device)
    s0 = skill_samples[:, :, 0, :]
    prior_log = trainer._bernoulli_log_prob(s0, prior.unsqueeze(1)).sum(dim=2)
    total = total + prior_log * valid_time[:, 0].unsqueeze(1).to(total.dtype)

    for t in range(T_max):
        s_t = skill_samples[:, :, t, :]
        obs_t = observations[:, t, :].float().unsqueeze(1)
        observed_t = (~mask[:, t, :]).unsqueeze(1)
        emit_probs = trainer.model.mf_emission_probs(
            s_t,
            a,
            b,
            c,
            d,
            loading,
        )
        emit_probs = _sanitize_probs(emit_probs)
        emit_log = obs_t * torch.log(emit_probs) + (1.0 - obs_t) * torch.log(
            1.0 - emit_probs
        )
        emit_log = (observed_t * emit_log).sum(dim=2)

        time_mask_t = valid_time[:, t].unsqueeze(1).to(total.dtype)
        total = total + emit_log * time_mask_t

        if t == 0:
            continue

        s_prev = skill_samples[:, :, t - 1, :]
        p_next = _slow_transition_probabilities(trainer, s_prev, beta, eta, gamma)
        trans_log = trainer._bernoulli_log_prob(s_t, p_next).sum(dim=2)
        total = total + trans_log * time_mask_t

    return total


def _constrained_student_params(trainer, indices):
    priors, betas, etas, gammas = trainer.model.get_students_constrained(indices)
    return (
        _sanitize_probs(priors),
        _sanitize_probs(betas),
        _sanitize_probs(etas),
        {n: _sanitize_probs(g) for n, g in gammas.items()},
    )


class _StateDependentAnswerScorer:
    def __init__(self):
        self.calls = []

    def likelihood(
        self,
        questions,
        answer_texts,
        skills,
        skill_states,
        observed_rubric_scores,
        *,
        batch_size=None,
        desc=None,
    ):
        self.calls.append(
            {
                "questions": questions,
                "answer_texts": answer_texts,
                "skills": skills,
                "skill_states": skill_states,
                "observed_rubric_scores": observed_rubric_scores,
                "batch_size": batch_size,
            }
        )
        return [
            LLMLikelihood(
                likelihood=1.0,
                log_likelihood=-float(sum(state)),
            )
            for state in skill_states
        ]


class _PromptContentScorer:
    def build_finetuning_pairs(
        self,
        *,
        question,
        answer_text,
        skills_by_id,
        skill_states,
        observed_rubric_scores,
    ):
        skill = skills_by_id.get(question.skill_ids[0])
        prompt = (
            f"{question.id}|"
            f"{skill.name}|"
            f"{','.join(str(value) for value in skill_states)}|"
            f"{','.join(str(value) for value in observed_rubric_scores)}"
        )
        return [(prompt, answer_text)]


class _ClosableScorer:
    def __init__(self):
        self.close_client_values = []

    def close(self, *, close_client=None):
        self.close_client_values.append(close_client)


class _ClosableClient:
    def __init__(self):
        self.close_calls = 0

    def close(self):
        self.close_calls += 1


def test_llm_sft_records_pass_id_keyed_skills_to_scorer(tmp_path, monkeypatch):
    trainer = _build_trainer(tmp_path, num_particles=3)
    trainer.answer_llh_scorer = _PromptContentScorer()
    trainer._answer_likelihood_skills = [
        Skill(id=0, name="skill_0"),
        Skill(id=1, name="skill_1"),
        Skill(id=2, name="skill_2"),
    ]
    question = Question(
        id="q1",
        content="Explain recursion.",
        skill_ids=[0],
        rubrics=[Rubric(id="r1", description="Mentions base case", skill_ids=[0])],
    )
    batch = {
        "index": torch.tensor([0], dtype=torch.long),
        "observations": torch.zeros((1, 1, 4), dtype=torch.long),
        "mask": torch.zeros((1, 1, 4), dtype=torch.bool),
        "length": torch.tensor([1], dtype=torch.long),
        "metadata": [
            [
                [
                    {
                        "t": 0,
                        "question_id": "q1",
                        "question": question,
                        "answer_text": "Use a base case.",
                        "rubric_scores": [1],
                    }
                ]
            ]
        ],
    }
    samples = torch.tensor(
        [
            [
                [[1.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0]],
                [[0.0, 1.0, 1.0]],
            ]
        ]
    )
    monkeypatch.setattr(
        trainer,
        "_e_step_packed",
        lambda _batch: (_ for _ in ()).throw(
            AssertionError("_iter_llm_sft_records must not run E-step")
        ),
    )

    records = list(trainer._iter_llm_sft_records([(batch, samples)], epoch=3))

    assert len(records) == 3
    assert records[0]["prompt"][0]["role"] == "user"
    assert records[0]["prompt"][0]["content"].startswith("q1|skill_0|")
    assert records[0]["completion"][0] == {
        "role": "assistant",
        "content": "Use a base case.",
    }
    assert [tuple(record["skill_state"]) for record in records] == [
        (1, 0, 0),
        (1, 0, 0),
        (0, 1, 1),
    ]


def test_llm_sft_trajectory_filter_keeps_top_e_step_scores_per_student(tmp_path):
    trainer = _build_trainer(tmp_path, num_particles=4)
    samples = torch.arange(2 * 4 * 1 * 3, dtype=torch.float32).reshape(2, 4, 1, 3)
    e_step_log_probs = torch.tensor(
        [
            [0.0, 3.0, 2.0, 1.0],
            [4.0, -1.0, 5.0, 0.0],
        ]
    )

    filtered = trainer._filter_top_probability_trajectories(
        samples,
        e_step_log_probs,
        num_trajectories_per_student=2,
    )

    assert torch.equal(filtered[0], samples[0, [1, 2]])
    assert torch.equal(filtered[1], samples[1, [2, 0]])


def test_approx_trainer_close_releases_likelihood_components(tmp_path):
    trainer = _build_trainer(tmp_path, num_particles=2)
    scorer = _ClosableScorer()
    client = _ClosableClient()
    trainer.answer_llh_scorer = scorer
    trainer.llm_client = client

    trainer.close()

    assert scorer.close_client_values == [False]
    assert client.close_calls == 1
    assert trainer.answer_llh_scorer is None
    assert trainer.llm_client is None


def test_llm_finetuning_frequency_schedule(tmp_path):
    trainer = _build_trainer(tmp_path, num_particles=2)

    trainer.config.likelihood_llm.finetune_frequency = 10
    assert not any(
        trainer._should_run_llm_finetuning_epoch(epoch, total_epochs=50)
        for epoch in range(1, 51)
    )

    trainer._llm_finetuning_enabled = True
    assert [
        epoch
        for epoch in range(1, 51)
        if trainer._should_run_llm_finetuning_epoch(epoch, total_epochs=50)
    ] == [10, 20, 30, 40]


def test_answer_log_likelihood_scores_batch_events_per_particle(tmp_path):
    trainer = _build_trainer(tmp_path, num_particles=2)
    scorer = _StateDependentAnswerScorer()
    trainer.answer_llh_scorer = scorer
    trainer._answer_likelihood_skills = [
        Skill(id=0, name="skill_0"),
        Skill(id=1, name="skill_1"),
        Skill(id=2, name="skill_2"),
    ]
    question = Question(
        id="q1",
        content="Explain recursion.",
        skill_ids=[0],
        rubrics=[Rubric(id="r1", description="Mentions base case", skill_ids=[0])],
    )
    batch = {
        **_batch(),
        "metadata": [
            {0: [(question, "answer a", [1]), (question, "answer b", [0])]},
            {0: []},
        ],
    }
    states = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]],
        ]
    )

    actual = trainer._answer_log_likelihood(batch, 0, 1, states)

    expected = torch.tensor([[0.0, -2.0], [0.0, 0.0]])
    assert torch.equal(actual, expected)
    assert len(scorer.calls) == 1
    assert len(scorer.calls[0]["questions"]) == 4
    assert scorer.calls[0]["answer_texts"] == [
        "answer a",
        "answer b",
        "answer a",
        "answer b",
    ]


def test_packed_e_step_calls_answer_likelihood_during_forward_pass(
    tmp_path,
    monkeypatch,
):
    trainer = _build_trainer(tmp_path, num_particles=4)
    batch = _batch()
    calls = []

    def fake_answer_log_likelihood(batch, t, T_max, states_t):
        calls.append((t, tuple(states_t.shape)))
        return torch.zeros(states_t.shape[:2], device=states_t.device)

    monkeypatch.setattr(
        trainer,
        "_answer_log_likelihood",
        fake_answer_log_likelihood,
    )

    trainer._e_step_packed(batch)

    assert calls == [
        (0, (2, 4, 3)),
        (1, (2, 4, 3)),
        (2, (2, 4, 3)),
    ]


def test_transition_probabilities_match_slow_reference_3d_and_4d(tmp_path):
    trainer = _build_trainer(tmp_path)
    indices = torch.tensor([0, 1], dtype=torch.long)
    _, betas, etas, gammas = _constrained_student_params(trainer, indices)

    s_prev_3d = torch.tensor(
        [
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
            [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        ]
    )
    actual_3d = trainer._transition_probabilities(s_prev_3d, betas, etas, gammas)
    expected_3d = _slow_transition_probabilities(
        trainer, s_prev_3d, betas, etas, gammas
    )
    assert torch.allclose(actual_3d, expected_3d, atol=1e-6, rtol=1e-6)

    s_prev_4d = torch.stack([s_prev_3d, 1.0 - s_prev_3d], dim=2)
    trainer.config.training.em_transition_chunk_elements = 1
    actual_4d = trainer._transition_probabilities(s_prev_4d, betas, etas, gammas)
    expected_4d = _slow_transition_probabilities(
        trainer, s_prev_4d, betas, etas, gammas
    )
    assert torch.allclose(actual_4d, expected_4d, atol=1e-6, rtol=1e-6)


def test_complete_log_joint_matches_loop_reference(tmp_path):
    trainer = _build_trainer(tmp_path)
    batch = _batch()
    indices = batch["index"]
    a, b, c, d, loading = trainer.model.get_emission_constrained()
    priors, betas, etas, gammas = _constrained_student_params(trainer, indices)

    skill_samples = torch.tensor(
        [
            [
                [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
                [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
                [[0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]],
            ],
            [
                [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
                [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
                [[1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]],
            ],
        ]
    )

    trainer.config.training.em_transition_chunk_elements = 1
    actual = trainer._complete_log_joint(
        batch["observations"],
        batch["mask"],
        batch["length"],
        skill_samples,
        a,
        b,
        c,
        d,
        loading,
        priors,
        betas,
        etas,
        gammas,
    )
    expected = _slow_complete_log_joint(
        trainer,
        batch["observations"],
        batch["mask"],
        batch["length"],
        skill_samples,
        a,
        b,
        c,
        d,
        loading,
        priors,
        betas,
        etas,
        gammas,
    )

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_ffbs_returns_backward_log_probability_for_sampled_paths(tmp_path):
    trainer = _build_trainer(tmp_path, num_particles=3)
    indices = torch.tensor([0], dtype=torch.long)
    _, betas, etas, gammas = _constrained_student_params(trainer, indices)

    state_history = [
        torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]]),
        torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]]),
    ]
    weight_history = [
        torch.tensor([[0.2, 0.3, 0.5]]),
        torch.tensor([[0.1, 0.6, 0.3]]),
    ]

    torch.manual_seed(17)
    samples, backward_log_prob = trainer._sample_smoothed_trajectories_ffbs(
        state_history=state_history,
        weight_history=weight_history,
        length=torch.tensor([2], dtype=torch.long),
        beta=betas,
        eta=etas,
        gamma=gammas,
        num_samples=12,
    )

    assert samples.shape == (1, 12, 2, 3)
    assert backward_log_prob.shape == (1, 12)
    assert torch.isfinite(backward_log_prob).all()

    p_next = trainer._transition_probabilities(
        state_history[0],
        betas,
        etas,
        gammas,
    )
    expected = []
    for sample_idx in range(samples.shape[1]):
        final_matches = torch.all(
            state_history[1][0] == samples[0, sample_idx, 1],
            dim=1,
        ).nonzero(as_tuple=False)
        prev_matches = torch.all(
            state_history[0][0] == samples[0, sample_idx, 0],
            dim=1,
        ).nonzero(as_tuple=False)
        assert final_matches.numel() == 1
        assert prev_matches.numel() == 1

        final_idx = int(final_matches.item())
        prev_idx = int(prev_matches.item())
        future = samples[0, sample_idx, 1]
        trans_log = trainer._bernoulli_log_prob(
            future.unsqueeze(0).expand(state_history[0].shape[1], -1),
            p_next[0],
        ).sum(dim=1)
        backward_logits = torch.log(weight_history[0][0]) + trans_log
        backward_weights = trainer._safe_probability_weights(
            backward_logits.unsqueeze(0),
            dim=1,
        )[0]

        expected.append(
            torch.log(weight_history[1][0, final_idx])
            + torch.log(backward_weights[prev_idx])
        )

    expected = torch.stack(expected).unsqueeze(0)
    assert torch.allclose(backward_log_prob, expected, atol=1e-6, rtol=1e-6)


def test_packed_e_step_returns_ffbs_backward_log_prob(tmp_path, monkeypatch):
    trainer = _build_trainer(tmp_path, num_particles=4)
    batch = _batch()
    seen = {}

    def fake_ffbs(**kwargs):
        batch_size = kwargs["length"].shape[0]
        num_samples = kwargs["num_samples"]
        time_steps = len(kwargs["state_history"])
        num_skills = trainer.model.num_skills
        trajectories = torch.zeros(
            (batch_size, num_samples, time_steps, num_skills),
            device=trainer.device,
        )
        backward_scores = torch.arange(
            batch_size * num_samples,
            device=trainer.device,
            dtype=torch.float32,
        ).reshape(batch_size, num_samples)
        seen["backward_scores"] = backward_scores
        return trajectories, backward_scores

    monkeypatch.setattr(trainer, "_sample_smoothed_trajectories_ffbs", fake_ffbs)

    packed, log_probs = trainer._e_step_packed(batch, return_log_probs=True)

    assert packed.shape == (2, 4, 3, 3)
    assert torch.equal(log_probs, seen["backward_scores"])

    packed_only = trainer._e_step_packed(batch)
    assert isinstance(packed_only, torch.Tensor)


def test_packed_e_step_shape_and_public_list_wrapper(tmp_path):
    trainer = _build_trainer(tmp_path, num_particles=8)
    batch = _batch()

    torch.manual_seed(123)
    packed = trainer._e_step_packed(batch)

    assert packed.shape == (2, 8, 3, 3)
    assert torch.isfinite(packed).all()
    assert torch.all((packed == 0.0) | (packed == 1.0))

    torch.manual_seed(123)
    listed = trainer.e_step(batch)

    assert len(listed) == 2
    assert listed[0].shape == (8, 3, 3)
    assert listed[1].shape == (8, 2, 3)
    assert torch.equal(listed[0], packed[0, :, :3, :])
    assert torch.equal(listed[1], packed[1, :, :2, :])


def test_m_step_skips_all_missing_timesteps(tmp_path):
    trainer = _build_trainer(tmp_path, num_particles=4)
    batch = _all_missing_batch()
    samples = trainer._e_step_packed(batch)
    parameters = _model_parameters(trainer)
    before = [param.detach().clone() for param in parameters]
    optimizer = torch.optim.Adam(parameters, lr=0.01)

    stats = trainer.m_step(batch, samples, optimizer)

    assert stats == {"nll": 0.0}
    for previous, current in zip(before, parameters):
        assert torch.equal(previous, current.detach())


def test_approx_trainer_optimizer_uses_foreach(tmp_path):
    trainer = _build_trainer(tmp_path)
    loader = DataLoader(_IndexedDataset([0, 1]), batch_size=2)

    optimizer = trainer.build_optimizer(loader)

    assert optimizer.param_groups[0]["foreach"] is True
