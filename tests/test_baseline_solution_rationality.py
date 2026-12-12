"""Trainable solution rationality through the local baseline MLE pipeline."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, Subset

import libkt.main_eval as code_gen_module
from libkt.config import ExperimentConfig
from libkt.data.dataset import LIBKTDataset, libkt_collate
from libkt.data.schema import Dataset
from libkt.evaluation import build_evaluator
from libkt.evaluation import em_evaluator_code as code_evaluator
from libkt.evaluation.mle_evaluator import MLEEvaluator
from libkt.inference import build_trainer
from libkt.model import build_model, configured_model_names
from libkt.model.baselines._solution import (
    solution_choice_log_likelihood,
)

TAU_MODELS = ["DBKT_tau", "IRT_tau"]


def _build(model_name, config=None, dataset=None):
    return build_model(
        model_name,
        config or ExperimentConfig(exp_name="tau_test"),
        dataset or SimpleNamespace(num_students=3, num_skills=2, num_rubrics=3),
        qmatrix=torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        skill_graph={},
        priors={
            "prior": torch.tensor([[-1.0, 1.5], [0.5, -0.5], [1.0, -1.0]]),
            "guessing": torch.tensor([-2.0, -1.0, 0.4]),
            "slipping": torch.tensor([-1.5, -1.0, -2.0]),
            "difficulty": torch.tensor([-2.0, -1.0, 0.6]),
        },
    )


def _batch():
    return {
        "index": torch.tensor([2, 0]),
        "observations": torch.tensor([[[0, 0, 1]], [[1, 0, 0]]]),
        "mask": torch.zeros((2, 1, 3), dtype=torch.bool),
        "length": torch.ones(2, dtype=torch.long),
        "solution_indices": torch.tensor([[[2, 2, 2]], [[1, 1, 1]]]),
        "rubric_question_indices": torch.tensor([0, 0, 0]),
        "rubric_solution_indices": torch.tensor([1, 1, 2]),
    }


def test_tau_names_and_original_names_are_distinct():
    assert configured_model_names("BKT,DBKT,dbkt_tau,IRT,irt_tau,DBKT_tau") == [
        "BKT",
        "DBKT",
        "DBKT_tau",
        "IRT",
        "IRT_tau",
    ]
    for name in ["BKT", "DBKT", "IRT"]:
        model = _build(name)
        assert not getattr(model, "train_solution_rationality", False)
        assert "solution_rationality" not in model.state_dict()
    with pytest.raises(ValueError, match="Unsupported model"):
        configured_model_names("BKT_tau")
    with pytest.raises(ValueError, match="Unsupported model"):
        _build("BKT_tau")


@pytest.mark.parametrize("model_name", TAU_MODELS)
def test_tau_is_positive_and_updates_only_selected_students(model_name):
    config = ExperimentConfig(exp_name="tau_test")
    config.training.solution_rationality_init = 2.5
    model = _build(model_name, config)
    assert model.solution_rationality.shape == (3,)
    torch.testing.assert_close(model.get_solution_rationality(), torch.full((3,), 2.5))
    assert any(
        parameter is model.solution_rationality
        for parameter in model.get_transition_parameters([0, 2])
    )

    before = model.get_solution_rationality().detach().clone()
    optimizer = torch.optim.SGD([model.solution_rationality], lr=0.2)
    ll, _, _ = model(**_batch())
    (-ll).backward()
    gradient = model.solution_rationality.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert gradient[0].abs() > 1e-6
    assert gradient[1] == 0
    assert gradient[2].abs() > 1e-6
    optimizer.step()
    after = model.get_solution_rationality().detach()
    assert after[0] != before[0] and after[2] != before[2]
    assert after[1] == before[1]
    assert (after > 0).all()
    torch.testing.assert_close(model.get_solution_rationality([2, 0]), after[[2, 0]])


@pytest.mark.parametrize("model_name", TAU_MODELS)
def test_forward_adds_exactly_one_solution_choice_term_per_question(model_name):
    model = _build(model_name)
    batch = _batch()
    full_ll, predictions, _ = model(**batch)
    rubric_batch = {
        key: value for key, value in batch.items() if key != "rubric_question_indices"
    }
    rubric_ll, _, _ = model(**rubric_batch)
    utilities = torch.stack(
        [predictions[0][:, :2].mean(dim=1), predictions[0][:, 2]], dim=1
    )
    expected_choice = torch.log_softmax(
        model.get_solution_rationality(batch["index"]).unsqueeze(1) * utilities,
        dim=1,
    )[[0, 1], [1, 0]].sum()
    torch.testing.assert_close(full_ll - rubric_ll, expected_choice)

    # Missing solution metadata and fully masked steps add no choice loss.
    masked = dict(batch, mask=torch.ones_like(batch["mask"]))
    ll, _, _ = model(**masked)
    assert ll == 0
    plain = {key: value for key, value in batch.items() if "solution" not in key}
    model(**plain)


def test_solution_likelihood_groups_questions_and_ignores_unobserved_choices():
    scores = torch.tensor([[0.8, 0.6, 0.9, 0.2, 0.7, 0.5, 0.95]], requires_grad=True)
    questions = torch.tensor([0, 0, 0, 1, 1, 2, 2])
    solutions = torch.tensor([1, 1, 2, 1, 2, 1, 2])
    chosen = torch.tensor([[1, 1, 1, 2, 2, 0, 0]])
    observed = torch.tensor([[True, True, False, False, True, True, True]])
    tau = torch.tensor([2.0], requires_grad=True)
    ll = solution_choice_log_likelihood(
        scores, observed, chosen, questions, solutions, tau
    )
    expected = torch.log_softmax(torch.tensor([1.4, 1.8]), dim=0)[0]
    expected += torch.log_softmax(torch.tensor([0.4, 1.4]), dim=0)[1]
    torch.testing.assert_close(ll, expected)
    ll.backward()
    # Unchosen candidates still contribute to the denominator.
    assert scores.grad[0, 2] != 0
    assert scores.grad[0, 3] != 0
    torch.testing.assert_close(scores.grad[0, 5:], torch.zeros(2))


def test_solution_likelihood_rejects_inconsistent_or_unknown_choices():
    batch = _batch()
    for chosen in (torch.tensor([[1, 2, 1], [1, 1, 1]]), torch.full((2, 3), 3)):
        with pytest.raises(ValueError, match="exactly one|not defined"):
            solution_choice_log_likelihood(
                torch.full((2, 3), 0.5),
                ~batch["mask"][:, 0],
                chosen,
                batch["rubric_question_indices"],
                batch["rubric_solution_indices"],
                torch.ones(2),
            )


@pytest.mark.parametrize("model_name", TAU_MODELS)
def test_tau_respects_prefix_limit_and_individual_lengths(model_name):
    model = _build(model_name)
    batch = _batch()
    for key in ("observations", "mask", "solution_indices"):
        batch[key] = batch[key].expand(-1, 2, -1).clone()
    batch["length"] = torch.tensor([2, 1])
    batch["mask"][1, 1] = True
    prefix_ll, _, _ = model(**batch, max_t=1)
    first_ll, _, _ = model(**_batch())
    torch.testing.assert_close(prefix_ll, first_ll)
    batch["solution_indices"][1, 1] = 999
    # Invalid padded labels must never be included in the choice objective.
    model(**batch)


def test_solution_predictions_use_each_students_tau():
    scores = torch.tensor([[0.9, 0.7, 0.95], [0.9, 0.7, 0.95]])
    records = MLEEvaluator._predict_solution_records(
        scores,
        torch.ones_like(scores, dtype=torch.bool),
        torch.ones_like(scores, dtype=torch.long),
        torch.zeros(3, dtype=torch.long),
        torch.tensor([1, 1, 2]),
        rationality=torch.tensor([0.5, 4.0]),
    )
    for record, tau in zip(records, [0.5, 4.0]):
        expected = torch.softmax(tau * torch.tensor([0.8, 0.95]), dim=0)[1]
        assert record["predicted_probability"] == pytest.approx(expected.item())
        assert record["solution_rationality"] == tau
    assert records[1]["predicted_probability"] > records[0]["predicted_probability"]


def _dataset():
    return Dataset.from_dict(
        "tau_test",
        {
            "skills": [{"id": 0, "name": "A"}, {"id": 1, "name": "B"}],
            "questions": [
                {
                    "id": "q1",
                    "content": "q1",
                    "skill_ids": [0, 1],
                    "rubrics": [
                        {
                            "id": "r1",
                            "description": "r1",
                            "skill_ids": [0],
                            "solution_index": 1,
                        },
                        {
                            "id": "r2",
                            "description": "r2",
                            "skill_ids": [0],
                            "solution_index": 1,
                        },
                        {
                            "id": "r3",
                            "description": "r3",
                            "skill_ids": [1],
                            "solution_index": 2,
                        },
                    ],
                }
            ],
            "students": [
                {
                    "student_id": f"s{index}",
                    "time_steps": [
                        {
                            "t": time,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "answer",
                                    "rubric_scores": (
                                        [1, 0, 0] if choice == 1 else [0, 0, 1]
                                    ),
                                    "solution_index": choice,
                                }
                            ],
                        }
                        for time in range(3)
                    ],
                }
                for index, choice in enumerate([1, 2, 1])
            ],
        },
    )


@pytest.mark.parametrize("model_name", TAU_MODELS)
def test_mle_training_evaluation_and_serialization(tmp_path, model_name):
    config = ExperimentConfig(exp_name="tau_test")
    config.training.num_epochs = 2
    config.training.learning_rate_decay_gamma = 1.0
    config.training.test_num_epochs = 1
    config.training.test_learning_rate_decay_gamma = 1.0
    schema = _dataset()
    dataset = LIBKTDataset(schema, max_time_steps=-1)
    train = DataLoader(Subset(dataset, [0, 1]), batch_size=2, collate_fn=libkt_collate)
    test = DataLoader(Subset(dataset, [2]), batch_size=1, collate_fn=libkt_collate)
    model = _build(model_name, config, schema)
    trainer = build_trainer(config, model, output_dir=tmp_path)
    trainer.set_runtime_context(train_loader=train)
    trainer.setup()
    trainer.train(train)
    trained_tau = model.get_solution_rationality().detach().clone()
    assert not torch.allclose(trained_tau[:2], torch.ones(2))
    assert trained_tau[2] == 1

    restored = _build(model_name, config, schema)
    build_trainer(config, restored, output_dir=tmp_path).load_checkpoint(
        tmp_path / "model_state.pt"
    )
    torch.testing.assert_close(restored.get_solution_rationality(), trained_tau)

    evaluator = build_evaluator(config, model, output_dir=str(tmp_path))
    evaluator.setup(em_engine=trainer)
    evaluator.initialize_eval_student_transition_parameters(test)
    torch.testing.assert_close(
        model.get_solution_rationality([2]), trained_tau[:2].mean().reshape(1)
    )
    evaluator.evaluate(test)
    torch.testing.assert_close(model.get_solution_rationality()[:2], trained_tau[:2])
    assert not torch.isclose(
        model.get_solution_rationality()[2], trained_tau[:2].mean()
    )
    assert "solution_accuracy" in evaluator.metrics
    assert evaluator.predictions
    assert all("solution_rationality" in row for row in evaluator.predictions)
    evaluator.save_predictions()
    model.save_parameters(tmp_path)
    payload = json.loads(
        (tmp_path / f"{model_name.split('_')[0].lower()}_parameters.json").read_text()
    )
    assert payload["solution_rationality"] == pytest.approx(
        model.get_solution_rationality().detach().tolist()
    )
    student_payload = json.loads((tmp_path / "student_predictions.json").read_text())
    assert (
        "solution_rationality"
        in student_payload["students"][0]["time_steps"][0]["student_parameters"]
    )


def _irt_code_evaluator(tmp_path, *, model_name="IRT_tau", schema=None, indices=(2,)):
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.training.device = "cpu"
    config.training.models = model_name
    config.training.method = "MLE"
    config.training.test_num_epochs = 1
    config.training.test_learning_rate = 0.1
    config.training.test_learning_rate_decay_gamma = 1.0
    schema = schema or _dataset()
    dataset = LIBKTDataset(schema, max_time_steps=-1)
    train = DataLoader(Subset(dataset, [1]), collate_fn=libkt_collate)
    loader = DataLoader(
        Subset(dataset, list(indices)),
        batch_size=len(indices),
        collate_fn=libkt_collate,
    )
    model = _build(model_name, config, schema)
    evaluator = build_evaluator(config, model, output_dir=str(tmp_path))
    evaluator.setup(runtime_context={"train_loader": train})
    return evaluator, loader


@pytest.mark.parametrize("model_name", ["IRT", "IRT_tau"])
def test_irt_exports_sigmoid_abilities_at_each_prediction(
    tmp_path, monkeypatch, model_name
):
    schema = _dataset()
    schema.students[0].time_steps.pop()
    evaluator, loader = _irt_code_evaluator(
        tmp_path, model_name=model_name, schema=schema, indices=(2, 0)
    )
    model = evaluator.model
    initial_abilities = model.student_ability.detach().clone()
    predictions = {}
    forward = model.forward

    def capture_prediction(**kwargs):
        output = forward(**kwargs)
        if torch.is_grad_enabled():
            return output
        time_step = kwargs["max_t"] - 1
        _, scores, ability = output
        tau = (
            model.get_solution_rationality(kwargs["index"])
            if model.train_solution_rationality
            else torch.ones(len(kwargs["index"]))
        )
        for row, index in enumerate(kwargs["index"].tolist()):
            predictions[(index, time_step)] = (
                ability[row].clone(),
                scores[time_step][row].clone(),
                tau[row].clone(),
            )
        return output

    monkeypatch.setattr(model, "forward", capture_prediction)
    evaluator.evaluate(loader)
    evaluator.save_predictions()

    records = code_evaluator.load_evaluation_inputs(tmp_path)
    assert [(r["student_index"], r["time_step"]) for r in records] == [
        (2, 1),
        (0, 1),
        (2, 2),
    ]
    assert not torch.allclose(predictions[(2, 1)][0], initial_abilities[2])
    assert not torch.allclose(predictions[(2, 1)][0], predictions[(2, 2)][0])
    for record in records:
        index, time_step = record["student_index"], record["time_step"]
        ability, probabilities, tau = predictions[(index, time_step)]
        expected_mastery = torch.sigmoid(ability).tolist()
        assert record["uid"] == f"s{index}"
        assert record["source_question_id"] == "q1"
        assert [s["skill_id"] for s in record["student_skill_state"]] == [0, 1]
        assert [s["mastery_probability"] for s in record["student_skill_state"]] == (
            pytest.approx(expected_mastery)
        )
        solution_probabilities = torch.softmax(
            tau * torch.stack([probabilities[:2].mean(), probabilities[2]]), dim=0
        )
        predicted_solution = int(solution_probabilities.argmax()) + 1
        assert record["predicted_solution_index"] == predicted_solution
        assert record["predicted_solution_probability"] == pytest.approx(
            solution_probabilities.max().item()
        )
        rubric_indices = [0, 1] if predicted_solution == 1 else [2]
        assert [
            r["predicted_probability"] for r in record["predicted_rubric_scores"]
        ] == (pytest.approx(probabilities[rubric_indices].tolist()))
        assert [r["predicted_score"] for r in record["predicted_rubric_scores"]] == (
            (probabilities[rubric_indices] >= 0.5).int().tolist()
        )
        assert [r["score"] for r in record["ground_truth_rubric_scores"]] == [1, 0]
        assert record["ground_truth_code"] == "answer"
        step = next(
            s
            for s in evaluator.student_predictions[f"s{index}"]["time_steps"]
            if s["time_step"] == time_step
        )
        assert step["skill_posterior_probability"] == pytest.approx(expected_mastery)
    assert not (tmp_path / "generated_codes.json").exists()


def test_irt_generation_state_uses_only_the_observed_prefix(tmp_path):
    inputs = []
    for score in [0, 1]:
        schema = _dataset()
        schema.students[2].time_steps[1].responses[0].rubric_scores = [score, score, 0]
        output_dir = tmp_path / str(score)
        evaluator, loader = _irt_code_evaluator(output_dir, schema=schema)
        evaluator.evaluate(loader)
        inputs.append(code_evaluator.load_evaluation_inputs(output_dir))

    # The target response can affect the following prediction, never its own.
    assert inputs[0][0]["student_skill_state"] == inputs[1][0]["student_skill_state"]
    assert (
        inputs[0][0]["predicted_rubric_scores"]
        == inputs[1][0]["predicted_rubric_scores"]
    )
    assert inputs[0][1]["student_skill_state"] != inputs[1][1]["student_skill_state"]


def test_irt_saved_inputs_use_the_shared_code_generation_process(tmp_path, monkeypatch):
    output_dir = tmp_path / "result"
    evaluator, loader = _irt_code_evaluator(output_dir)
    evaluator.evaluate(loader)
    evaluator.save_metrics()
    records = code_evaluator.load_evaluation_inputs(output_dir)
    config = evaluator.config
    dataset_dir = tmp_path / "CodeWorkoutS19"
    (dataset_dir / "question_template").mkdir(parents=True)
    (dataset_dir / "answer_template").mkdir()
    answer_template = "public int answer() { /* implement */ }"
    (dataset_dir / "answer_template/q1.java").write_text(answer_template)
    config.data.data_path = str(dataset_dir / "dataset.json")
    config.generation_llm.model_name = "test/generator"
    config.generation_llm.batch_size = 8
    prompts = []
    events = []

    class FakeGenerationClient:
        def chat_template(self, batch, **kwargs):
            prompts.extend(batch)
            events.append("generate")
            return ["```java\npublic int answer() { return 1; }\n```"] * len(batch)

        def close(self):
            events.append("close")

    def build_client(llm_config, *, purpose):
        assert purpose == "code-generation"
        assert llm_config is config.generation_llm
        return FakeGenerationClient()

    def grade_and_score(submissions, **kwargs):
        assert events == ["generate", "close"]
        assert [s["generated_code"] for s in submissions] == [
            "public int answer() { return 1; }"
        ] * len(records)
        assert [s["student_skill_state"] for s in submissions] == [
            r["student_skill_state"] for r in records
        ]
        assert kwargs["test_grading_llm_config"] is config.test_grading_llm
        assert kwargs["template_dir"] == dataset_dir / "question_template"
        return {"codebleu": 0.42}

    monkeypatch.setattr(
        code_gen_module, "setup_output_dir", lambda *a, **k: [output_dir]
    )
    monkeypatch.setattr(code_evaluator, "_build_llm_client", build_client)
    monkeypatch.setattr(
        code_evaluator, "_grade_and_score_generated_code", grade_and_score
    )

    code_gen_module.run_code_generation_evaluation(config)

    assert prompts == [
        code_evaluator.build_generation_prompt(r, answer_template, language="java")
        for r in records
    ]
    assert "mastery probability" in prompts[0]
    assert "Rubric scores:" in prompts[0]
    assert json.loads((output_dir / "metrics.json").read_text())["codebleu"] == 0.42


@pytest.mark.parametrize("model_name", TAU_MODELS)
@pytest.mark.parametrize("initial", [1e-8, 1.0, 1000.0])
def test_rationality_initialization_is_stable(model_name, initial):
    config = ExperimentConfig(exp_name="tau_test")
    config.training.solution_rationality_init = initial
    model = _build(model_name, config)
    torch.testing.assert_close(
        model.get_solution_rationality(), torch.full((3,), initial)
    )


@pytest.mark.parametrize("initial", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_rationality_initialization_is_rejected(initial):
    config = ExperimentConfig(exp_name="tau_test")
    config.training.solution_rationality_init = initial
    with pytest.raises(ValueError, match="finite and > 0"):
        _build("IRT_tau", config)
