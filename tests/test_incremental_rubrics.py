"""Causal data, prediction, and discovery contracts for _incorub runs."""

import json

import pytest
import torch

import libkt.main as pipeline
from libkt.config import ExperimentConfig
from libkt.data.dataset import build_dataloaders
from libkt.data.incremental import prepare_incremental_dataset
from libkt.data.schema import (
    Dataset,
    Question,
    Response,
    Rubric,
    Skill,
    StudentRecord,
    TimeStep,
)
from libkt.evaluation.incremental_evaluator import (
    IncrementalEvaluator,
    IncrementalRubrics,
)
from libkt.evaluation.llm_evaluator import LLMKTEvaluator
from libkt.main import step1_construct_prerequisites, step3_train, step4_evaluate
from libkt.model import build_model
from libkt.prerequisites.qmatrix import QMatrixConstructor


def experiment(tmp_path, model_name="IRT", *, prepare=True):
    config = ExperimentConfig(exp_name="CodeWorkoutS19_incorub")
    config.data.data_path = str(tmp_path / "dataset.json")
    config.data.max_time_steps = -1
    config.training.device = "cpu"
    config.training.models = model_name
    config.training.method = "em-approx-v2" if model_name.startswith("LIBKT") else "MLE"
    config.training.em_num_particles = 3
    config.training.num_epochs = 1
    config.training.test_num_epochs = 1
    config.training.batch_size = 2
    config.likelihood_llm.mode = "nonllm"
    config.dbn.emission.epsilon = 0.1
    config.dbn.emission.init_difficulty = 0.0
    config.dbn.transition.init_prior = 0.0
    config.dbn.transition.init_beta = -2.0
    config.dbn.transition.init_eta = -2.0
    skills = [Skill(0, "skill 0"), Skill(1, "skill 1")]
    questions = [
        Question(
            "q",
            "question",
            [0, 1],
            [
                Rubric(
                    f"s{solution}c{criterion}",
                    f"solution {solution} criterion {criterion}",
                    [solution % 2],
                    solution,
                    f"Criterion {criterion}",
                )
                for solution in range(1, 5)
                for criterion in range(1, 3)
            ],
        )
    ]

    def student(uid, solutions):
        return StudentRecord(
            uid,
            [
                TimeStep(
                    t,
                    [
                        Response(
                            "q",
                            f"answer {t}",
                            [int(i % 2 == 0) for i in range(8)],
                            solution,
                        )
                    ],
                )
                for t, solution in enumerate(solutions)
            ],
        )

    dataset = Dataset(
        "CodeWorkoutS19",
        skills,
        questions,
        [
            student("train", [1, 3]),
            student("valid", [4, 1]),
            student("test1", [1, 2, 2]),
            student("test2", [1, 2, 2]),
        ],
    )
    for split, ids in (
        ("train", ["train"]),
        ("valid", ["valid"]),
        ("test", ["test1", "test2"]),
    ):
        (tmp_path / f"{split}set.json").write_text(json.dumps(ids))
    if not prepare:
        return config, dataset
    dataset = prepare_incremental_dataset(dataset, config, data_dir=tmp_path)
    loaders = build_dataloaders(
        dataset, data_dir=tmp_path, max_time_steps=-1, batch_size=2
    )
    return config, dataset, loaders


def test_data_reindexes_solutions_scores_and_qmatrix_without_test_rows(tmp_path):
    config, dataset, (train, valid, test) = experiment(tmp_path)
    full = dataset.incorub_full_dataset
    assert full.incorub_manifest["solution_index_mapping"]["q"] == {
        "1": 1,
        "3": 2,
        "4": 3,
        "2": 4,
    }
    assert [r.id for r in full.questions[0].rubrics] == [
        "s1c1",
        "s1c2",
        "s3c1",
        "s3c2",
        "s4c1",
        "s4c2",
        "s2c1",
        "s2c2",
    ]
    assert [r.solution_index for r in dataset.questions[0].rubrics] == [
        1,
        1,
        2,
        2,
        3,
        3,
    ]
    assert next(iter(train))["observations"].shape[-1] == 6
    assert next(iter(valid))["observations"].shape[-1] == 6
    test_batch = next(iter(test))
    assert test_batch["observations"].shape[-1] == 8
    assert test_batch["solution_indices"][0, 1].tolist() == [4] * 8
    original = torch.arange(16).reshape(8, 2).float()
    matrix_path = tmp_path / "qmatrix.json"
    matrix_path.write_text(json.dumps(original.tolist()))
    constructor = QMatrixConstructor(
        config.qmatrix, config.construction_llm, dataset, dataset_dir=tmp_path
    )
    assert torch.equal(
        constructor.load_predefined(matrix_path), original[[0, 1, 4, 5, 6, 7]]
    )
    constructor.save_cached(original[:6], constructor.cache_path)
    assert torch.equal(constructor.load_cached(constructor.cache_path), original[:6])


@pytest.mark.parametrize(
    "name", ["BKT", "DBKT", "DBKT_tau", "IRT", "IRT_tau", "LIBKT", "LIBKT-noisy"]
)
def test_predicts_before_discovery_resets_students_and_uses_normal_joint_scoring(
    tmp_path, name, monkeypatch
):
    config, dataset, (train, valid, test) = experiment(tmp_path, name)
    qmatrix, graph, priors = step1_construct_prerequisites(
        config, dataset, dataset_dir=tmp_path
    )
    model = build_model(name, config, dataset, qmatrix, graph, priors)
    evaluator = IncrementalEvaluator(config, model, output_dir=tmp_path / "out")
    evaluator.setup(runtime_context={"train_loader": train})
    events = []
    predict = evaluator._predict
    reveal = IncrementalRubrics.reveal

    def record_predict(batch, t, *args):
        events.append(
            ("predict", int(batch["index"][0]), t, batch["observations"].shape[-1])
        )
        return predict(batch, t, *args)

    def record_reveal(self, responses):
        rows = reveal(self, responses)
        if rows:
            events.append(("add", rows))
        return rows

    monkeypatch.setattr(evaluator, "_predict", record_predict)
    monkeypatch.setattr(IncrementalRubrics, "reveal", record_reveal)
    evaluator.evaluate(test)
    assert [event[:1] for event in events] == [("predict",), ("add",), ("predict",)] * 2
    assert [event[-1] for event in events if event[0] == "predict"] == [6, 8, 6, 8]
    assert evaluator.metrics["incremental_first_encounter_count"] == 2
    assert evaluator.metrics["rubric_count"] == 4
    assert evaluator.metrics["joint_count"] == 8
    assert getattr(model, "num_rubrics", getattr(model, "num_items", None)) == 6
    evaluator.save_predictions()
    saved = json.loads((tmp_path / "out/student_predictions.json").read_text())
    for student in saved["students"]:
        first = student["time_steps"][0]
        assert first["time_step"] == 1
        assert first["solution_available"] is False
        assert first["rubric_scores"] == []


def test_llmkt_prompts_reveal_only_after_the_encounter_per_student(tmp_path):
    config, dataset, (_, _, test) = experiment(tmp_path)
    evaluator = LLMKTEvaluator(config, output_dir=tmp_path / "out")
    source = evaluator._source_dataset(test)
    batch = next(iter(test))
    tasks = evaluator._build_tasks(
        source, batch, evaluator.evaluation_observed_mask(batch)
    )
    assert len(tasks) == 4
    for task in tasks:
        if task["time_step"] == 1:
            assert "s2c1" not in task["prompt"]
            assert len(task["question"].rubrics) == 6
        else:
            assert "s2c1" in task["prompt"]
            assert len(task["question"].rubrics) == 8


def test_llmkt_first_encounter_metrics_and_invalid_hidden_solution(
    tmp_path, monkeypatch
):
    config, dataset, (_, _, test) = experiment(tmp_path)
    evaluator = LLMKTEvaluator(config, output_dir=tmp_path / "out")

    def responses(tasks, cache, client):
        return [
            json.dumps(
                {
                    "skills": [{"skill_id": i, "mastered": 1} for i in range(2)],
                    "solution_index": 4,
                    "student_response": "code",
                    "rubric_scores": [
                        {"rubric_id": r.id, "score": int(r.id.endswith("1"))}
                        for r in task["question"].rubrics
                    ],
                }
            )
            for task in tasks
        ], None

    monkeypatch.setattr(evaluator, "_responses_for_tasks", responses)
    evaluator.evaluate(test)
    assert evaluator.metrics["accuracy"] == 1.0
    assert evaluator.metrics["solution_accuracy"] == 0.5
    assert evaluator.metrics["joint_accuracy"] == 0.75
    submissions = json.loads((tmp_path / "out/code_generation_inputs.json").read_text())
    assert submissions


def test_normal_validation_and_training_use_only_initial_rubrics(tmp_path):
    config, dataset, (train, valid, test) = experiment(tmp_path)
    qmatrix, graph, priors = step1_construct_prerequisites(
        config, dataset, dataset_dir=tmp_path
    )
    model = build_model("IRT", config, dataset, qmatrix, graph, priors)
    trainer = step3_train(
        config, train, model, valid_loader=valid, output_dir=tmp_path / "out"
    )
    assert model.num_items == 6
    evaluator = step4_evaluate(
        config, test, model, trainer, output_dir=tmp_path / "out"
    )
    assert isinstance(evaluator, IncrementalEvaluator)
    assert model.num_items == 6


@pytest.mark.parametrize("name", ["IRT_tau", "LIBKT", "LIBKT-noisy"])
def test_testcase_targets_remain_available_and_gradient_loadings_reset(tmp_path, name):
    config, raw = experiment(tmp_path, name, prepare=False)
    config.training.include_testcase_scores = True
    config.training.update_qmatrix = "gradient"
    raw.questions[0].rubrics.append(
        Rubric("tc", "testcase", [0], rubric_type="testcase")
    )
    for student in raw.students:
        for step in student.time_steps:
            step.responses[0].rubric_scores.append(1)
    prepared = prepare_incremental_dataset(raw, config, data_dir=tmp_path)
    train, _, test = build_dataloaders(
        prepared, data_dir=tmp_path, max_time_steps=-1, batch_size=2
    )
    matrix, graph, priors = step1_construct_prerequisites(
        config, prepared, dataset_dir=tmp_path
    )
    model = build_model(name, config, prepared, matrix, graph, priors)
    old_loading = (
        model.loading_logits if name == "IRT_tau" else model.emission_model.loading
    )
    evaluator = step4_evaluate(config, test, model, output_dir=tmp_path / "out")
    assert evaluator.metrics["testcase_count"] == 4
    assert evaluator.metrics["rubric_count"] == 4
    assert (
        model.loading_logits if name == "IRT_tau" else model.emission_model.loading
    ) is old_loading
    if name == "LIBKT-noisy":
        assert model.semantic_rubric_mask.tolist() == [True] * 6 + [False]


@pytest.mark.parametrize("pl", [1, 2, 3, 4])
def test_all_irt_parameterizations_expand_only_their_item_parameters(tmp_path, pl):
    config, prepared, (_, _, test) = experiment(tmp_path)
    from libkt.model.baselines.irt import ItemResponseTheory

    _, _, priors = step1_construct_prerequisites(config, prepared, dataset_dir=tmp_path)
    model = ItemResponseTheory(4, 6, num_skills=2, PL=pl, priors=priors)
    evaluator = step4_evaluate(config, test, model, output_dir=tmp_path / "out")
    assert evaluator.metrics["incremental_first_encounter_count"] == 2
    assert model.num_items == 6


def test_no_known_candidates_and_simultaneous_discoveries_are_scored_before_addition(
    tmp_path,
):
    config, raw = experiment(tmp_path, prepare=False)
    for qid in ("new1", "new2"):
        raw.questions.append(Question(qid, qid, [0], [Rubric(qid + "r", qid, [0], 1)]))
        for student in raw.students[2:]:
            for step in student.time_steps[1:]:
                step.responses.append(Response(qid, "answer", [0], 1))
    prepared = prepare_incremental_dataset(raw, config, data_dir=tmp_path)
    _, _, test = build_dataloaders(
        prepared, data_dir=tmp_path, max_time_steps=-1, batch_size=2
    )
    matrix, graph, priors = step1_construct_prerequisites(
        config, prepared, dataset_dir=tmp_path
    )
    model = build_model("IRT", config, prepared, matrix, graph, priors)
    evaluator = step4_evaluate(config, test, model, output_dir=tmp_path / "out")
    assert evaluator.metrics["incremental_first_encounter_count"] == 6
    assert evaluator.metrics["joint_count"] == 16
    # Four first-encounter true-zero rubrics are correct under zero predictions.
    assert evaluator.metrics["joint_accuracy"] >= 0.25
    first = evaluator.student_predictions["test1"]["time_steps"][0]
    assert [r["predicted_solution_index"] for r in first["solution_predictions"]][
        1:
    ] == [0, 0]


@pytest.mark.parametrize("history", [0, -1])
@pytest.mark.parametrize("include_rubrics", [False, True])
def test_llmkt_discoveries_persist_independently_of_history_window(
    tmp_path, history, include_rubrics
):
    config, prepared, (_, _, test) = experiment(tmp_path)
    config.generation_llm.num_previous_timesteps = history
    config.training.include_rubrics = include_rubrics
    evaluator = LLMKTEvaluator(config, output_dir=tmp_path / "out")
    batch = next(iter(test))
    tasks = evaluator._build_tasks(
        evaluator._source_dataset(test),
        batch,
        evaluator.evaluation_observed_mask(batch),
    )
    if not include_rubrics:
        assert len(tasks) == 4
        for task in tasks:
            assert not task["incremental"]
            assert "rubric" not in task["prompt"]
            assert "solution_index" not in task["prompt"]
            assert "skill" not in task["prompt"]
        return
    assert [[r.solution_index for r in task["question"].rubrics] for task in tasks] == [
        [1, 1, 2, 2, 3, 3],
        [1, 1, 2, 2, 3, 3, 4, 4],
        [1, 1, 2, 2, 3, 3],
        [1, 1, 2, 2, 3, 3, 4, 4],
    ]


@pytest.mark.parametrize("name", ["IRT", "LIBKT"])
def test_pipeline_trains_tests_exports_and_reloads_the_incremental_base_layout(
    tmp_path, name, monkeypatch
):
    import copy

    config, raw = experiment(tmp_path, name, prepare=False)
    directory = tmp_path / "results"
    directory.mkdir()
    monkeypatch.setattr(
        pipeline, "load_dataset", lambda *args, **kwargs: copy.deepcopy(raw)
    )
    monkeypatch.setattr(pipeline, "setup_output_dir", lambda *args: [directory])
    pipeline.run_pipeline(config)
    manifest = json.loads((directory / "incremental_rubrics.json").read_text())
    assert len(manifest["initial_rubric_rows"]) == 6
    assert (
        json.loads((directory / "metrics.json").read_text())[
            "incremental_first_encounter_count"
        ]
        == 2
    )
    config.training.test_only = True
    pipeline.run_pipeline(config)
    assert (
        json.loads((directory / "metrics.json").read_text())[
            "incremental_first_encounter_count"
        ]
        == 2
    )
