"""Fixed grader-noise likelihood, inference, configuration and export checks."""

import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Subset

from libkt.config import ExperimentConfig
from libkt.data.dataset import LIBKTDataset, libkt_collate
from libkt.data.schema import Dataset
from libkt.evaluation.evaluator import build_evaluator
from libkt.inference.trainer import build_trainer
from libkt.main import _configure_solution_aware_code_dataset, _output_model_names
from libkt.model import LIBKTNoisyModel, build_model, configured_model_names
from libkt.model.dbn import LIBKTModel
from libkt.utils.io import setup_output_dir


def config(epsilon=0.1, **training):
    return ExperimentConfig.from_dict(
        {
            "exp_name": "CodeWorkoutS19",
            "dbn": {"emission": {"epsilon": epsilon}},
            "likelihood_llm": {"mode": "nonllm"},
            "training": {
                "models": "LIBKT-noisy",
                "method": "EM-Approx-V2",
                "em_num_particles": 8,
                "test_num_epochs": 0,
                **training,
            },
        }
    )


def dataset():
    return Dataset.from_dict(
        "CodeWorkoutS19",
        {
            "skills": [{"id": 0, "name": "branching"}],
            "questions": [
                {
                    "id": "q1",
                    "content": "Return the requested value",
                    "skill_ids": [0],
                    "rubrics": [
                        {
                            "id": "a",
                            "description": "Strategy 1 criterion",
                            "skill_ids": [0],
                            "solution_index": 1,
                            "criterion": "Criterion 1",
                        },
                        {
                            "id": "b",
                            "description": "Strategy 2 criterion",
                            "skill_ids": [0],
                            "solution_index": 2,
                            "criterion": "Criterion 1",
                        },
                        {
                            "id": "tc",
                            "description": "Executed testcase",
                            "skill_ids": [0],
                            "rubric_type": "testcase",
                        },
                    ],
                }
            ],
            "students": [
                {
                    "student_id": "student",
                    "time_steps": [
                        {
                            "t": t,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": f"int f(){{return {t};}}",
                                    "solution_index": 1,
                                    "rubric_scores": [value, -1, 1],
                                    "testcase_rubric_scores": [1],
                                    "testcase_score": 1.0,
                                }
                            ],
                        }
                        for t, value in enumerate([1, 0, 1])
                    ],
                }
            ],
        },
    )


def model(cfg=None, noisy=True):
    cfg = cfg or config()
    return build_model(
        "LIBKT-noisy" if noisy else "LIBKT",
        cfg,
        dataset(),
        torch.ones(3, 1),
        {},
        {
            "discrimination": torch.ones(3),
            "difficulty": torch.tensor([0.0, 0.5, 0.0]),
            "guessing": torch.full((3,), torch.logit(torch.tensor(0.2))),
            "slipping": torch.full((3,), torch.logit(torch.tensor(0.1))),
            "prior": torch.zeros(1),
            "beta": torch.full((1,), -2.0),
            "eta": torch.full((1,), -3.0),
            "gamma": {},
        },
    )


def loader():
    return DataLoader(
        Subset(LIBKTDataset(dataset(), max_time_steps=-1), [0]),
        batch_size=1,
        shuffle=False,
        collate_fn=libkt_collate,
    )


@pytest.mark.parametrize(
    "epsilon", [None, -0.01, 0.51, float("nan"), float("inf"), True, "0.1"]
)
def test_noisy_config_requires_valid_explicit_numeric_epsilon(epsilon):
    with pytest.raises((ValueError, TypeError), match="epsilon"):
        config(epsilon)


def test_missing_config_epsilon_and_manual_mutation_are_rejected():
    with pytest.raises(ValueError, match="explicit"):
        ExperimentConfig.from_dict(
            {"exp_name": "demo", "training": {"models": "LIBKT-noisy"}}
        )
    cfg = ExperimentConfig(exp_name="demo")
    with pytest.raises(ValueError, match="epsilon"):
        model(cfg)


def test_incompatible_likelihood_and_llmkt_fail_when_loading_config():
    with pytest.raises(ValueError, match="LLMKT"):
        config(method="LLMKT")
    values = config().to_dict()
    values["likelihood_llm"]["mode"] = "verbose"
    with pytest.raises(ValueError, match="nonllm"):
        ExperimentConfig.from_dict(values)


def test_noisy_trainer_requires_solution_aware_em_and_matching_epsilon(tmp_path):
    cfg = config(method="EM-Approx")
    with pytest.raises(ValueError, match="EM-Approx-V2"):
        build_trainer(cfg, model(cfg), tmp_path)
    with pytest.raises(ValueError, match="epsilon"):
        build_trainer(config(0.2), model(config(0.1)), tmp_path)


def test_method_shorthand_registry_and_config_roundtrip(tmp_path):
    cfg = ExperimentConfig.from_dict(
        {
            "exp_name": "demo",
            "training": {"method": "LIBKT-noisy"},
            "dbn": {"emission": {"epsilon": 0.1}},
        }
    )
    assert cfg.training.method == "EM-Approx-V2"
    assert _output_model_names(cfg) == ["LIBKT-noisy"]
    assert configured_model_names("LIBKT,libkt_noisy,LIBKT-noisy") == [
        "LIBKT",
        "LIBKT-noisy",
    ]
    path = tmp_path / "config.json"
    cfg.to_json(path)
    assert ExperimentConfig.from_json(path).dbn.emission.epsilon == 0.1
    original = ExperimentConfig(exp_name="demo")
    assert original.dbn.emission.epsilon is None
    assert original.training.models is None


@pytest.mark.parametrize("epsilon", [0.0, 0.1, 0.5])
def test_noise_channel_matches_explicit_sum_over_true_outcome(epsilon):
    noisy = model(config(epsilon))
    p = torch.tensor([[0.0, 0.2, 0.9], [0.5, 1.0, 0.1]], requires_grad=True)
    actual = noisy.observation_probabilities(p)
    expected = p.detach().clone()
    expected[:, :2] = (1 - p.detach()[:, :2]) * epsilon + p.detach()[:, :2] * (
        1 - epsilon
    )
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    torch.testing.assert_close(
        p.grad, torch.tensor([[1 - 2 * epsilon, 1 - 2 * epsilon, 1.0]]).expand_as(p)
    )
    assert list(noisy.semantic_rubric_mask.cpu().numpy()) == [True, True, False]
    assert not any("epsilon" in name for name, _ in noisy.named_parameters())
    if epsilon == 0:
        assert noisy.observation_probabilities(p) is p


def test_single_skill_posterior_matches_noise_aware_bayes_rule():
    noisy = model(config(0.1))
    prior = torch.tensor([[0.5]])
    observed = torch.tensor([[True, False, False]])
    outcomes = torch.tensor([[1.0, -1.0, -1.0]])
    params = noisy.get_emission_constrained()
    updated = noisy.mf_update_beliefs(prior, outcomes, observed, *params)
    p = noisy.mf_emission_probs(torch.tensor([[0.0], [1.0]]), *params)[:, 0]
    q = 0.1 + 0.8 * p
    torch.testing.assert_close(updated[0, 0], q[1] / (q[0] + q[1]))
    assert updated[0, 0].item() == pytest.approx(0.759259, abs=2e-5)
    pure_noise = model(config(0.5))
    unchanged = pure_noise.mf_update_beliefs(
        prior, outcomes, observed, *pure_noise.get_emission_constrained()
    )
    torch.testing.assert_close(unchanged, prior)


def test_noise_used_in_particle_likelihood_and_em_objective_but_not_choice(tmp_path):
    cfg = config(0.1)
    noisy, original = model(cfg), model(cfg, noisy=False)
    engine = build_trainer(cfg, noisy, tmp_path / "noisy")
    normal_engine = build_trainer(cfg, original, tmp_path / "normal")
    batch = next(iter(loader()))
    states = torch.tensor([[[0.0], [1.0]]])
    params = noisy.get_emission_constrained()
    args = (
        batch["observations"][:, 0],
        ~batch["mask"][:, 0],
        batch["solution_indices"][:, 0],
        batch["rubric_solution_indices"],
        states,
        *params,
    )
    ll = engine._solution_emission_log_likelihood(*args)
    p = noisy.mf_emission_probs(states, *params)
    q = noisy.observation_probabilities(p)
    expected = torch.log(q[..., 0]) + torch.log(q[..., 2])
    torch.testing.assert_close(ll, expected)
    choice_args = (
        states,
        batch["observations"][:, 0],
        ~batch["mask"][:, 0],
        batch["solution_indices"][:, 0],
        batch["rubric_question_indices"],
        batch["rubric_solution_indices"],
        noisy.get_solution_rationality(batch["index"]),
    )
    torch.testing.assert_close(
        engine._solution_choice_log_likelihood(*choice_args),
        normal_engine._solution_choice_log_likelihood(*choice_args),
    )
    # The M-step's time-chunked likelihood must use the same channel.
    trajectories = states.unsqueeze(2).expand(-1, -1, 3, -1)
    selected = engine.scored_rubric_mask(
        ~batch["mask"], batch["solution_indices"], batch["rubric_solution_indices"]
    )
    cfg.training.em_emission_chunk_elements = 1
    all_ll = engine._emission_log_likelihood_all_times(
        batch["observations"], ~selected, batch["length"], trajectories, *params
    )
    for t in range(3):
        expected_t = engine._solution_emission_log_likelihood(
            batch["observations"][:, t],
            ~batch["mask"][:, t],
            batch["solution_indices"][:, t],
            batch["rubric_solution_indices"],
            states,
            *params,
        )
        torch.testing.assert_close(all_ll[:, :, t], expected_t)


def test_zero_noise_recovers_original_smc_and_mstep_objective(tmp_path):
    cfg = config(0.0)
    plain, noisy = model(cfg, False), model(cfg)
    a = build_trainer(cfg, plain, tmp_path / "a")
    b = build_trainer(cfg, noisy, tmp_path / "b")
    batch = next(iter(loader()))
    torch.manual_seed(11)
    sa = a.e_step(batch)
    torch.manual_seed(11)
    sb = b.e_step(batch)
    for left, right in zip(sa, sb):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    oa = a.build_optimizer(loader())
    ob = b.build_optimizer(loader())
    losses_a = a.m_step(batch, sa, oa)
    losses_b = b.m_step(batch, sb, ob)
    assert losses_a["nll"] == losses_b["nll"]


def test_checkpoint_preserves_fixed_epsilon_and_rejects_mismatches(tmp_path):
    cfg = config(0.1)
    noisy = model(cfg)
    engine = build_trainer(cfg, noisy, tmp_path / "run")
    optimizer = engine.build_optimizer(loader())
    batch = next(iter(loader()))
    samples = engine.e_step(batch)
    stats = engine.m_step(batch, samples, optimizer)
    assert torch.isfinite(torch.tensor(stats["nll"]))
    assert noisy.epsilon == 0.1
    path = engine.save_checkpoint(1, optimizer)
    restored = model(cfg)
    build_trainer(cfg, restored, tmp_path / "restored").load_checkpoint(path)
    torch.testing.assert_close(restored.emission_model.a, noisy.emission_model.a)
    wrong_cfg = config(0.2)
    with pytest.raises(ValueError, match="epsilon"):
        build_trainer(wrong_cfg, model(wrong_cfg), tmp_path / "wrong").load_checkpoint(
            path
        )
    with pytest.raises(ValueError, match="LIBKT-noisy"):
        build_trainer(cfg, model(cfg, False), tmp_path / "plain").load_checkpoint(path)
    noisy.save_parameters(str(tmp_path / "parameters"))
    saved = json.loads((tmp_path / "parameters/emission_parameters.json").read_text())
    assert saved["observation_noise"]["epsilon"] == 0.1
    assert saved["observation_noise"]["semantic_rubric_mask"] == [True, True, False]


def test_evaluation_exports_reported_and_latent_probabilities_separately(
    tmp_path, monkeypatch
):
    cfg = config(0.1, include_testcase_scores=True)
    noisy = model(cfg)
    evaluator = build_evaluator(cfg, noisy, str(tmp_path))
    monkeypatch.setattr(
        noisy,
        "mf_emission_probs",
        lambda states, *params: torch.tensor([0.9, 0.2, 0.8]).expand(
            *states.shape[:-1], 3
        ),
    )
    evaluator.evaluate(loader())
    evaluator.save_predictions()
    assert evaluator.predictions
    for row in evaluator.predictions:
        latent = row["latent_pred_prob"]
        expected = latent if row["rubric_type"] == "testcase" else 0.1 + 0.8 * latent
        assert row["pred_prob"] == pytest.approx(expected)
        assert row["observation_noise_epsilon"] == 0.1
    inputs = json.loads((tmp_path / "code_generation_inputs.json").read_text())[
        "submissions"
    ]
    assert inputs
    assert inputs[0]["rubric_probability_target"] == "latent_outcome"
    assert inputs[0]["predicted_rubric_scores"][0][
        "predicted_probability"
    ] == pytest.approx(0.9)
    assert (
        "latent_pred_prob" in (tmp_path / "predictions.csv").read_text().splitlines()[0]
    )
    grouped = json.loads((tmp_path / "student_predictions.json").read_text())
    assert "latent_pred_prob" in json.dumps(grouped)


def test_dispatch_output_layout_and_examples(tmp_path):
    for name in ("CodeWorkoutS19", "FalconCode62"):
        cfg = config(0.1)
        cfg.exp_name = name
        cfg.training.method = "MLE"
        _configure_solution_aware_code_dataset(cfg)
        assert cfg.training.method == "em-approx-v2"
    cfg = config(0.1)
    first = setup_output_dir(["LIBKT-noisy"], 123, cfg, str(tmp_path))[0]
    cfg.dbn.emission.epsilon = 0.2
    second = setup_output_dir(["LIBKT-noisy"], 123, cfg, str(tmp_path))[0]
    assert first != second
    assert "libkt-noisy_eps-0.1" in str(first)
    root = Path(__file__).resolve().parents[1] / "configs"
    examples = sorted(root.glob("*/libkt_noisy/static/*/epsilon*.json"))
    assert examples
    for path in examples:
        example = ExperimentConfig.from_json(path)
        assert example.dbn.emission.epsilon in (0.05, 0.1)
        assert _output_model_names(example) == ["LIBKT-noisy"]
