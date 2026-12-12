import json
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

import libkt.evaluation.em_evaluator_v2 as codeworkout_evaluator_module
from libkt.config import ExperimentConfig
from libkt.data.dataset import LIBKTDataset, load_dataset, libkt_collate
from libkt.evaluation.em_evaluator_v2 import LIBKTEMEvaluator
from libkt.evaluation.evaluator import build_evaluator
from libkt.evaluation.llm_evaluator import LLMKTEvaluator
from libkt.evaluation.mle_evaluator import MLEEvaluator
from libkt.inference.em_trainer_approx_v2 import LIBKTEMTrainerApprox
from libkt.inference.trainer import build_trainer
from libkt.llm.grading import _normalise_grade
from libkt.llm.usage import LLMResponse
from libkt.main import _configure_codeworkout_s19
from libkt.model.baselines.bkt import BayesianKnowledgeTracing
from libkt.model.baselines.pykt import (
    BaselineSequenceDataset,
    _evaluate_dense_concept_time_steps,
    _evaluate_time_steps,
    _export_pykt_data,
    _make_loader,
)
from libkt.model.dbn import LIBKTModel
from libkt.model.emission import EmissionModel
from libkt.prerequisites import QMatrixConstructor


def _raw_codeworkout_dataset():
    return {
        "skills": [
            {"id": 0, "name": "s0", "prerequisites": []},
            {"id": 1, "name": "s1", "prerequisites": []},
            {"id": 2, "name": "s2", "prerequisites": []},
        ],
        "questions": [
            {
                "id": "q1",
                "content": "question",
                "skill_ids": [0, 1, 2],
                "rubrics": [
                    {
                        "id": "testcase",
                        "description": "test case result",
                        "input": "(1)",
                        "expected": "1",
                        "skill_ids": [0, 1, 2],
                    }
                ],
                "semantic_rurbrics": [
                    {
                        "id": "s1c1",
                        "description": "solution 1 criterion 1",
                        "skill_ids": [0],
                        "solution": 1,
                        "criterion": "Criterion 1",
                        "max_score": 1,
                    },
                    {
                        "id": "s1c2",
                        "description": "solution 1 criterion 2",
                        "skill_ids": [1],
                        "solution": 1,
                        "criterion": "Criterion 2",
                        "max_score": 1,
                    },
                    {
                        "id": "s2c1",
                        "description": "solution 2 criterion 1",
                        "skill_ids": [2],
                        "solution": 2,
                        "criterion": "Criterion 1",
                        "max_score": 1,
                    },
                ],
            }
        ],
        "students": [
            {
                "student_id": "student",
                "time_steps": [
                    {
                        "t": 0,
                        "responses": [
                            {
                                "question_id": "q1",
                                "answer_text": "answer",
                                "score": 1.0,
                                "testcase_rubric_scores": [1],
                                "semantic_rubric_solution": 1,
                                "semantic_rubric_scores": {
                                    "Criterion 1": 1,
                                    "Criterion 2": 0,
                                },
                            }
                        ],
                    }
                ],
            }
        ],
    }


def _trainer(tmp_path, *, include_testcase_scores=False):
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.training.device = "cpu"
    config.training.method = "em-approx-v2"
    config.training.em_num_particles = 2
    config.training.include_testcase_scores = include_testcase_scores

    qmatrix = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    if include_testcase_scores:
        qmatrix = torch.cat(
            [qmatrix, torch.full((1, 3), 1.0 / 3.0)],
            dim=0,
        )
    num_rubrics = int(qmatrix.shape[0])
    priors = {
        "discrimination": torch.ones(num_rubrics),
        "difficulty": torch.zeros(num_rubrics),
        "guessing": torch.full((num_rubrics,), -2.0),
        "slipping": torch.full((num_rubrics,), -2.0),
        "prior": torch.zeros((1, 3)),
        "beta": torch.zeros((1, 3)),
        "eta": torch.zeros((1, 3)),
        "gamma": {},
    }
    model = LIBKTModel(
        num_students=1,
        num_skills=3,
        num_rubrics=num_rubrics,
        qmatrix=qmatrix,
        skill_graph={},
        priors=priors,
        device=torch.device("cpu"),
    )
    return LIBKTEMTrainerApprox(config, model, output_dir=tmp_path)


def test_loader_uses_semantic_rubrics_and_derives_testcase_score(tmp_path):
    raw = _raw_codeworkout_dataset()
    # Deliberately contradict the per-test result: the loader must never use
    # this overall score.
    raw["students"][0]["time_steps"][0]["responses"][0]["score"] = 0.0
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    dataset = load_dataset("CodeWorkoutS19", path)
    assert [rubric.id for rubric in dataset.questions[0].rubrics] == [
        "s1c1",
        "s1c2",
        "s2c1",
    ]
    response = dataset.students[0].time_steps[0].responses[0]
    assert response.rubric_scores == [1, 0, 0]
    assert response.solution_index == 1
    assert response.testcase_rubric_scores == [1]
    assert response.testcase_score == pytest.approx(1.0)
    assert response.score == 0.0

    sample = LIBKTDataset(dataset, max_time_steps=1)[0]
    assert sample["observations"][0].tolist() == [1, 0, 0]
    assert sample["mask"][0].tolist() == [False, False, False]
    assert sample["metadata"][0][0]["testcase_rubric_scores"] == [1]
    assert sample["metadata"][0][0]["testcase_score"] == pytest.approx(1.0)
    assert sample["metadata"][0][0]["score"] == 0.0
    selected = LIBKTEMTrainerApprox.selected_rubric_mask(
        ~sample["mask"][0].unsqueeze(0),
        sample["solution_indices"][0].unsqueeze(0),
        sample["rubric_solution_indices"],
    )
    assert selected[0].tolist() == [True, True, False]


@pytest.mark.parametrize("include_rubrics", [False, True])
@pytest.mark.parametrize("score", [0.0, 0.75, 1.0, None])
def test_llmkt_history_feedback_uses_config_and_original_score(
    tmp_path, include_rubrics, score
):
    raw = _raw_codeworkout_dataset()
    student = raw["students"][0]
    response = student["time_steps"][0]["responses"][0]
    response["score"] = score
    student["time_steps"].append(
        {"t": 1, "responses": [{**response, "answer_text": "next answer"}]}
    )
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    dataset = LIBKTDataset(load_dataset("CodeWorkoutS19", path))
    batch = libkt_collate([dataset[0]])
    config = ExperimentConfig.from_dict(
        {
            "exp_name": "CodeWorkoutS19",
            "training": {"method": "LLMKT", "include_rubrics": include_rubrics},
        }
    )
    evaluator = LLMKTEvaluator(config, output_dir=str(tmp_path))
    tasks = evaluator._build_tasks(
        dataset, batch, evaluator.evaluation_observed_mask(batch)
    )

    assert len(tasks) == 1
    history = tasks[0]["prompt"].split("Previous interactions (chronological):\n")[1]
    history = history.split("\n\nTarget question:")[0]
    assert "Time step 0" in history
    assert "Real student response:\nanswer\n" in history
    assert "next answer" not in history
    if include_rubrics:
        assert "Observed rubric scores:" in history
        assert "rubric_id=s1c1; criterion=Criterion 1; score=1" in history
        assert "rubric_id=s1c2; criterion=Criterion 2; score=0" in history
        assert "rubric_id=s2c1" not in history
        assert "Observed overall correctness" not in history
    else:
        expected_score = str(score) if score is not None else "(unavailable)"
        assert f"Observed overall correctness (score): {expected_score}" in history
        assert "rubric" not in history
        assert "Criterion" not in history


def test_loader_option_adds_testcase_target_to_shared_model_tensors(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(_raw_codeworkout_dataset()), encoding="utf-8")

    dataset = load_dataset(
        "CodeWorkoutS19",
        path,
        include_testcase_scores=True,
    )
    assert [rubric.id for rubric in dataset.questions[0].rubrics] == [
        "s1c1",
        "s1c2",
        "s2c1",
        "testcase",
    ]
    assert dataset.questions[0].rubrics[-1].rubric_type == "testcase"
    assert dataset.questions[0].rubrics[-1].input == "(1)"
    assert dataset.questions[0].rubrics[-1].expected == "1"
    assert dataset.students[0].time_steps[0].responses[0].rubric_scores == [
        1,
        0,
        0,
        1,
    ]

    sample = LIBKTDataset(dataset, max_time_steps=1)[0]
    assert sample["observations"][0].tolist() == [1, 0, 0, 1]
    assert sample["rubric_is_testcase"].tolist() == [False, False, False, True]
    assert sample["solution_indices"][0].tolist() == [1, 1, 1, -1]

    selected = LIBKTEMTrainerApprox.selected_rubric_mask(
        ~sample["mask"][0].unsqueeze(0),
        sample["solution_indices"][0].unsqueeze(0),
        sample["rubric_solution_indices"],
    )
    scored = LIBKTEMTrainerApprox.scored_rubric_mask(
        ~sample["mask"][0].unsqueeze(0),
        sample["solution_indices"][0].unsqueeze(0),
        sample["rubric_solution_indices"],
    )
    assert selected[0].tolist() == [True, True, False, False]
    assert scored[0].tolist() == [True, True, False, True]

    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    constructor = QMatrixConstructor(
        config.qmatrix,
        config.construction_llm,
        dataset,
        dataset_dir=tmp_path,
    )
    assert "with_testcases" in constructor.cache_path.name
    expanded = constructor._align_predefined_to_dataset(torch.eye(3))
    assert expanded.shape == (4, 3)
    assert expanded[-1].tolist() == [1.0, 1.0, 1.0]


def test_loader_does_not_fall_back_to_overall_score_for_testcases(tmp_path):
    raw = _raw_codeworkout_dataset()
    response = raw["students"][0]["time_steps"][0]["responses"][0]
    response.pop("testcase_rubric_scores")
    response["score"] = 1.0
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    dataset = load_dataset(
        "CodeWorkoutS19",
        path,
        include_testcase_scores=True,
    )
    response = dataset.students[0].time_steps[0].responses[0]
    assert response.rubric_scores == [1, 0, 0]
    assert response.testcase_rubric_scores is None
    assert response.testcase_score is None

    sample = LIBKTDataset(dataset, max_time_steps=1)[0]
    assert sample["observations"][0].tolist() == [1, 0, 0, -1]
    assert sample["mask"][0].tolist() == [False, False, False, True]


def test_loader_uses_earliest_submission_for_repeated_question(tmp_path):
    raw = _raw_codeworkout_dataset()
    raw["students"][0]["time_steps"][0]["responses"].append(
        {
            "question_id": "q1",
            "answer_text": "later answer",
            "score": 1.0,
            "semantic_rubric_solution": 2,
            "semantic_rubric_scores": {"Criterion 1": 1},
        }
    )
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    dataset = load_dataset("CodeWorkoutS19", path)
    sample = LIBKTDataset(dataset, max_time_steps=1)[0]

    assert sample["observations"][0].tolist() == [1, 0, 0]
    assert sample["solution_indices"][0].tolist() == [1, 1, 1]
    assert [event["answer_text"] for event in sample["metadata"][0]] == ["answer"]


def test_loader_uses_embedded_train_valid_grades_without_grading_llm(tmp_path):
    raw = _raw_codeworkout_dataset()
    raw["students"][0]["time_steps"] = [
        {
            "t": 4,
            "responses": [
                {
                    "question_id": "q1",
                    "answer_text": "no matching solution",
                    "score": 0.0,
                    "semantic_rubric_solution": 0,
                    "semantic_rubric_scores": {},
                }
            ],
        },
        {
            "t": 7,
            "responses": [
                {
                    "question_id": "q1",
                    "answer_text": "first embedded solution",
                    "score": 0.5,
                    "semantic_rubric_solution": 1,
                    "semantic_rubric_scores": {
                        "Criterion 1": 1,
                        "Criterion 2": 0,
                    },
                }
            ],
        },
        {
            "t": 9,
            "responses": [
                {
                    "question_id": "q1",
                    "answer_text": "later embedded solution",
                    "score": 1.0,
                    "semantic_rubric_solution": 2,
                    "semantic_rubric_scores": {"Criterion 1": 1},
                }
            ],
        },
    ]
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "trainset.json").write_text(
        json.dumps(["student"]),
        encoding="utf-8",
    )
    (tmp_path / "validset.json").write_text("[]", encoding="utf-8")

    dataset = load_dataset("CodeWorkoutS19", dataset_path)

    steps = dataset.students[0].time_steps
    assert [step.t for step in steps] == [0]
    assert [response.answer_text for response in steps[0].responses] == [
        "first embedded solution"
    ]
    assert steps[0].responses[0].solution_index == 1
    assert steps[0].responses[0].rubric_scores == [1, 0, 0]


def test_loader_uses_cached_train_valid_grades_and_compacts_first_submission(
    tmp_path,
):
    raw = _raw_codeworkout_dataset()
    raw["students"][0]["time_steps"] = [
        {
            "t": 4,
            "responses": [
                {
                    "question_id": "q1",
                    "answer_text": "no matching solution",
                    "score": 0.0,
                }
            ],
        },
        {
            "t": 7,
            "responses": [
                {
                    "question_id": "q1",
                    "answer_text": "first graded solution",
                    "score": 0.5,
                }
            ],
        },
        {
            "t": 9,
            "responses": [
                {
                    "question_id": "q1",
                    "answer_text": "later graded solution",
                    "score": 1.0,
                }
            ],
        },
    ]
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "trainset.json").write_text(
        json.dumps(["student"]),
        encoding="utf-8",
    )
    (tmp_path / "validset.json").write_text("[]", encoding="utf-8")

    cached = json.loads(json.dumps(raw["students"]))
    cached_responses = [
        response for step in cached[0]["time_steps"] for response in step["responses"]
    ]
    cached_responses[0]["llm_grading"] = {"solution": 0, "scores": {}}
    cached_responses[1]["llm_grading"] = {
        "solution": 1,
        "scores": {
            "Criterion 1_Solution 1": 1,
            "Criterion 2_Solution 1": 0,
            "Criterion 1_Solution 2": 0,
        },
    }
    cached_responses[2]["llm_grading"] = {
        "solution": 2,
        "scores": {
            "Criterion 1 (Solution 1)": 0,
            "Criterion 2 (Solution 1)": 0,
            "Criterion 1 (Solution 2)": 1,
        },
    }
    grading_path = tmp_path / "llm_grading_org_grader.json"
    grading_path.write_text(json.dumps(cached), encoding="utf-8")

    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("A complete grading cache must not initialize an LLM.")

    dataset = load_dataset(
        "CodeWorkoutS19",
        dataset_path,
        grading_llm_config=SimpleNamespace(model_name="org/grader"),
        grading_llm_client_factory=fail_if_loaded,
    )

    steps = dataset.students[0].time_steps
    assert [step.t for step in steps] == [0]
    assert [response.answer_text for response in steps[0].responses] == [
        "first graded solution"
    ]
    assert steps[0].responses[0].solution_index == 1
    assert steps[0].responses[0].rubric_scores == [1, 0, 0]


def test_loader_grades_and_saves_train_valid_when_cache_is_missing(tmp_path):
    raw = _raw_codeworkout_dataset()
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "trainset.json").write_text(
        json.dumps(["student"]),
        encoding="utf-8",
    )
    (tmp_path / "validset.json").write_text("[]", encoding="utf-8")

    events = []

    class FakeGrader:
        def generate(self, prompts, **kwargs):
            events.append(("generate", prompts, kwargs))
            return [
                LLMResponse(
                    '{"solution": 2, "scores": {"Criterion 1": 1}}',
                    {"input_tokens": 40, "output_tokens": 60, "reasoning_tokens": 50},
                )
            ]

        def close(self):
            events.append(("close",))

    grading_config = SimpleNamespace(
        model_name="org/new-grader",
        batch_size=1,
        max_tokens=64,
        temperature=0.0,
    )

    def client_factory(config, *, purpose):
        assert config is grading_config
        assert purpose == "grading"
        events.append(("load",))
        return FakeGrader()

    dataset = load_dataset(
        "CodeWorkoutS19",
        dataset_path,
        grading_llm_config=grading_config,
        grading_llm_client_factory=client_factory,
    )

    response = dataset.students[0].time_steps[0].responses[0]
    assert response.solution_index == 2
    assert response.rubric_scores == [0, 0, 1]
    assert events[0] == ("load",)
    assert events[-1] == ("close",)
    assert "Question:\nquestion" in events[1][1][0]
    assert "Compiler Response:\nNo compiler errors." in events[1][1][0]
    assert events[1][2] == {"max_tokens": 64, "temperature": 0.0}

    grading_path = tmp_path / "llm_grading_org_new-grader.json"
    saved = json.loads(grading_path.read_text(encoding="utf-8"))
    saved_response = saved[0]["time_steps"][0]["responses"][0]
    assert saved_response["llm_grading"] == {
        "solution": 2,
        "scores": {"Criterion 1": 1},
    }
    assert saved_response["llm_parse_error"] is None
    assert saved_response["llm_grading_token_usage"]["input_tokens"] == 40
    assert saved_response["llm_grading_token_usage"]["output_tokens"] == 60
    assert saved_response["score"] == pytest.approx(1.0)
    assert "semantic_rubric_solution" not in saved_response
    assert "semantic_rubric_scores" not in saved_response


def test_grade_normalization_accepts_full_rubric_descriptions():
    semantic_rubrics = _raw_codeworkout_dataset()["questions"][0]["semantic_rurbrics"]
    solution_one_rubrics = [
        rubric for rubric in semantic_rubrics if rubric["solution"] == 1
    ]
    grade = {
        "solution": 1,
        "scores": {
            solution_one_rubrics[0]["description"]: 1,
            solution_one_rubrics[1]["description"]: 0,
        },
    }

    assert _normalise_grade(grade, semantic_rubrics, context="test") == (
        1,
        {"Criterion 1": 1, "Criterion 2": 0},
    )


def test_loader_reparses_cached_rubric_key_variants(tmp_path):
    raw = _raw_codeworkout_dataset()
    semantic_rubrics = raw["questions"][0]["semantic_rurbrics"]
    semantic_rubrics[0]["description"] = "Read input. Preserve the converted value."
    semantic_rubrics[1]["description"] = "Print the final value exactly once."
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "trainset.json").write_text(
        json.dumps(["student"]),
        encoding="utf-8",
    )
    (tmp_path / "validset.json").write_text("[]", encoding="utf-8")

    cached = json.loads(json.dumps(raw["students"]))
    cached_response = cached[0]["time_steps"][0]["responses"][0]
    cached_response["llm_raw_response"] = json.dumps(
        {
            "solution": 1,
            "scores": {
                "Read input.": 1,
                "print the final value exactly once": 0,
            },
        }
    )
    cached_response["llm_grading"] = None
    cached_response["llm_parse_error"] = "old parser rejected verbose keys"
    grading_path = tmp_path / "llm_grading_org_grader.json"
    grading_path.write_text(json.dumps(cached), encoding="utf-8")

    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("Reparsable cached grades must not initialize an LLM.")

    dataset = load_dataset(
        "CodeWorkoutS19",
        dataset_path,
        grading_llm_config=SimpleNamespace(model_name="org/grader"),
        grading_llm_client_factory=fail_if_loaded,
    )

    response = dataset.students[0].time_steps[0].responses[0]
    assert response.solution_index == 1
    assert response.rubric_scores == [1, 0, 0]
    saved_response = json.loads(grading_path.read_text(encoding="utf-8"))[0][
        "time_steps"
    ][0]["responses"][0]
    assert saved_response["llm_grading"] == {
        "solution": 1,
        "scores": {"Criterion 1": 1, "Criterion 2": 0},
    }
    assert saved_response["llm_parse_error"] is None


def test_pykt_export_uses_earliest_submission_for_repeated_question(tmp_path):
    raw = _raw_codeworkout_dataset()
    raw["students"][0]["time_steps"][0]["responses"].append(
        {
            "question_id": "q1",
            "answer_text": "later answer",
            "score": 1.0,
            "semantic_rubric_solution": 2,
            "semantic_rubric_scores": {"Criterion 1": 1},
        }
    )
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    dataset = load_dataset("CodeWorkoutS19", path)
    export = _export_pykt_data(
        dataset,
        output_dir=tmp_path / "pykt",
        split_indices={"train": [0]},
    )
    interactions = export.train_records[0].interactions

    assert [item.response for item in interactions] == [1, 0, 0]
    assert [item.response_solution_index for item in interactions] == [1, 1, 1]
    assert [item.selected_rubric for item in interactions] == [True, True, False]


def test_pykt_training_uses_ground_truth_solution_rubrics(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(_raw_codeworkout_dataset()), encoding="utf-8")
    dataset = load_dataset("CodeWorkoutS19", path)
    export = _export_pykt_data(
        dataset,
        output_dir=tmp_path / "pykt",
        split_indices={"train": [0]},
    )

    batch = BaselineSequenceDataset(
        export.train_records,
        export,
        quelevel=False,
    )[
        0
    ]["dcur"]

    # Two solution-1 rubrics are selected; the solution-2 rubric must not
    # appear as model history or as a supervised next-rubric target.
    assert batch["ground_seq"].item() == 2
    assert batch["masks"].sum().item() == 1
    assert batch["smasks"].sum().item() == 1


def test_pykt_evaluation_targets_only_selected_solution_rubrics(tmp_path):
    raw = _raw_codeworkout_dataset()
    raw["students"][0]["time_steps"].append(
        {
            "t": 1,
            "responses": [
                {
                    "question_id": "q1",
                    "answer_text": "solution two",
                    "score": 1.0,
                    "semantic_rubric_solution": 2,
                    "semantic_rubric_scores": {"Criterion 1": 1},
                }
            ],
        }
    )
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    dataset = load_dataset("CodeWorkoutS19", path)
    export = _export_pykt_data(
        dataset,
        output_dir=tmp_path / "pykt",
        split_indices={"test": [0]},
    )

    class ConstantDKT(torch.nn.Module):
        def forward(self, concepts, responses):
            del responses
            return torch.full(
                (*concepts.shape, export.classic_num_concepts),
                0.75,
                dtype=torch.float32,
            )

    _, rows = _evaluate_dense_concept_time_steps(
        ConstantDKT(),
        export.test_records,
        device=torch.device("cpu"),
    )

    assert len(rows) == 1
    assert rows[0]["time_step"] == 1
    assert rows[0]["rubric_index"] == 2
    assert rows[0]["solution_index"] == 2
    assert rows[0]["response_solution_index"] == 2

    class ConstantGKT(torch.nn.Module):
        def forward(self, concepts, responses):
            del responses
            return torch.full(concepts.shape, 0.75, dtype=torch.float32)

    loader = _make_loader(
        export.test_records,
        export,
        "gkt",
        batch_size=1,
        shuffle=False,
    )
    _, gkt_rows = _evaluate_time_steps(
        ConstantGKT(),
        loader,
        export.test_records,
        "gkt",
        device=torch.device("cpu"),
        rel=None,
    )

    assert len(gkt_rows) == 1
    assert gkt_rows[0]["rubric_index"] == 2
    assert gkt_rows[0]["solution_index"] == 2


def test_local_baseline_evaluation_targets_only_selected_solution_rubrics(tmp_path):
    raw = _raw_codeworkout_dataset()
    raw["students"][0]["time_steps"].append(
        {
            "t": 1,
            "responses": [
                {
                    "question_id": "q1",
                    "answer_text": "solution two",
                    "score": 1.0,
                    "semantic_rubric_solution": 2,
                    "semantic_rubric_scores": {"Criterion 1": 1},
                }
            ],
        }
    )
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    dataset = LIBKTDataset(
        load_dataset("CodeWorkoutS19", path),
        max_time_steps=-1,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=libkt_collate,
    )
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.training.device = "cpu"
    config.training.method = "MLE"
    config.training.test_num_epochs = 0
    model = BayesianKnowledgeTracing(
        num_students=1,
        num_skills=3,
        num_rubrics=3,
        device=torch.device("cpu"),
    )
    evaluator = MLEEvaluator(config, model, output_dir=tmp_path / "local")

    evaluator.evaluate(loader)

    assert len(evaluator.predictions) == 1
    assert evaluator.predictions[0]["time_step"] == 1
    assert evaluator.predictions[0]["rubric_index"] == 2
    assert evaluator.predictions[0]["solution_index"] == 2


def test_local_baseline_reports_separate_testcase_metrics(tmp_path):
    raw = _raw_codeworkout_dataset()
    raw["students"][0]["time_steps"].append(
        {
            "t": 1,
            "responses": [
                {
                    "question_id": "q1",
                    "answer_text": "solution two",
                    "score": 0.25,
                    "testcase_rubric_scores": [0],
                    "semantic_rubric_solution": 2,
                    "semantic_rubric_scores": {"Criterion 1": 1},
                }
            ],
        }
    )
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    dataset = LIBKTDataset(
        load_dataset(
            "CodeWorkoutS19",
            path,
            include_testcase_scores=True,
        ),
        max_time_steps=-1,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=libkt_collate,
    )
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.training.device = "cpu"
    config.training.method = "MLE"
    config.training.test_num_epochs = 0
    config.training.include_testcase_scores = True
    model = BayesianKnowledgeTracing(
        num_students=1,
        num_skills=3,
        num_rubrics=4,
        device=torch.device("cpu"),
    )
    evaluator = MLEEvaluator(config, model, output_dir=tmp_path / "local_wtc")

    evaluator.evaluate(loader)

    assert {
        "testcase_accuracy",
        "testcase_auc",
        "testcase_precision",
        "testcase_recall",
        "testcase_f1",
    } <= evaluator.metrics.keys()
    assert [row["rubric_type"] for row in evaluator.predictions] == [
        "semantic",
        "testcase",
    ]


def test_em_rubric_and_joint_metrics_share_ground_truth(tmp_path, monkeypatch):
    raw = _raw_codeworkout_dataset()
    raw["students"][0]["time_steps"].append(
        {
            "t": 1,
            "responses": [
                {
                    "question_id": "q1",
                    "answer_text": "another solution one answer",
                    "score": 1.0,
                    "testcase_rubric_scores": [1],
                    "semantic_rubric_solution": 1,
                    "semantic_rubric_scores": {
                        "Criterion 1": 0,
                        "Criterion 2": 1,
                    },
                }
            ],
        }
    )
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    dataset = LIBKTDataset(
        load_dataset("CodeWorkoutS19", path),
        max_time_steps=-1,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=libkt_collate,
    )
    trainer = _trainer(tmp_path)
    trainer.config.training.test_num_epochs = 0
    evaluator = LIBKTEMEvaluator(
        trainer.config,
        trainer.model,
        output_dir=tmp_path,
        em_engine=trainer,
    )

    monkeypatch.setattr(
        evaluator,
        "initialize_eval_student_transition_parameters",
        lambda loader: None,
    )
    monkeypatch.setattr(
        trainer,
        "e_step",
        lambda batch: [
            torch.zeros(
                (
                    trainer.num_particles,
                    int(batch["length"][0].item()),
                    trainer.model.num_skills,
                )
            )
        ],
    )
    monkeypatch.setattr(
        evaluator,
        "_predict_solution_records",
        lambda *args, **kwargs: [
            {
                "batch_index": 0,
                "question_index": 0,
                "true_solution": 1,
                "predicted_solution": 2,
                "predicted_probability": 1.0,
                "true_rubric_mask": torch.tensor([True, True, False]),
                "predicted_rubric_mask": torch.tensor([False, False, True]),
            }
        ],
    )

    metric_inputs = []

    def capture_metrics(y_true, y_pred, verbose=False):
        metric_inputs.append((y_true, y_pred))
        return {
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "auc": 0.0,
            "f1": 0.0,
            "log_loss": 0.0,
        }

    monkeypatch.setattr(
        codeworkout_evaluator_module,
        "compute_metrics",
        capture_metrics,
    )

    evaluator.evaluate(loader)

    assert len(metric_inputs) == 2
    assert evaluator.metrics["solution_balanced_accuracy"] == 0.0
    assert metric_inputs[0][0] is metric_inputs[1][0]
    assert metric_inputs[0][0].tolist() == [0.0, 1.0]
    assert metric_inputs[0][1].numel() == metric_inputs[1][1].numel() == 2
    assert {row["predicted_solution_index"] for row in evaluator.predictions} == {2}
    student_step = evaluator.student_predictions["student"]["time_steps"][0]
    assert student_step["true_solution_index"] == 1
    assert student_step["predicted_solution_index"] == 2
    assert student_step["solution_predictions"] == [
        {
            "source_question_id": "q1",
            "true_solution_index": 1,
            "predicted_solution_index": 2,
            "predicted_solution_probability": 1.0,
        }
    ]
    code_inputs = json.loads((tmp_path / "code_generation_inputs.json").read_text())
    assert code_inputs["status"] == "ready"
    assert len(code_inputs["submissions"]) == 1
    assert code_inputs["submissions"][0]["predicted_solution_index"] == 2
    assert code_inputs["submissions"][0]["ground_truth_testcase_scores"] == [1]
    assert code_inputs["submissions"][0]["ground_truth_testcase_score"] == 1.0
    assert not (tmp_path / "generated_codes.json").exists()
    assert "codebleu" not in evaluator.metrics


def test_codeworkout_em_reports_separate_testcase_metrics(tmp_path, monkeypatch):
    raw = _raw_codeworkout_dataset()
    raw["students"][0]["time_steps"].append(
        {
            "t": 1,
            "responses": [
                {
                    "question_id": "q1",
                    "answer_text": "another solution one answer",
                    "score": 0.25,
                    "testcase_rubric_scores": [0],
                    "semantic_rubric_solution": 1,
                    "semantic_rubric_scores": {
                        "Criterion 1": 0,
                        "Criterion 2": 1,
                    },
                }
            ],
        }
    )
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    dataset = LIBKTDataset(
        load_dataset(
            "CodeWorkoutS19",
            path,
            include_testcase_scores=True,
        ),
        max_time_steps=-1,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=libkt_collate,
    )
    trainer = _trainer(tmp_path, include_testcase_scores=True)
    trainer.config.training.test_num_epochs = 0
    evaluator = LIBKTEMEvaluator(
        trainer.config,
        trainer.model,
        output_dir=tmp_path,
        em_engine=trainer,
    )

    monkeypatch.setattr(
        evaluator,
        "initialize_eval_student_transition_parameters",
        lambda loader: None,
    )
    monkeypatch.setattr(
        trainer,
        "e_step",
        lambda batch: [
            torch.zeros(
                (
                    trainer.num_particles,
                    int(batch["length"][0].item()),
                    trainer.model.num_skills,
                )
            )
        ],
    )

    evaluator.evaluate(loader)

    assert {
        "testcase_accuracy",
        "testcase_auc",
        "testcase_precision",
        "testcase_recall",
        "testcase_f1",
    } <= evaluator.metrics.keys()
    assert evaluator.metrics["testcase_count"] == 1
    assert [row["rubric_type"] for row in evaluator.predictions] == [
        "semantic",
        "semantic",
        "testcase",
    ]


def test_codeworkout_em_rejects_missing_autoregressive_testcase_targets(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(_raw_codeworkout_dataset()), encoding="utf-8")
    dataset = LIBKTDataset(
        load_dataset(
            "CodeWorkoutS19",
            path,
            include_testcase_scores=True,
        ),
        max_time_steps=1,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=libkt_collate,
    )
    trainer = _trainer(tmp_path, include_testcase_scores=True)
    evaluator = LIBKTEMEvaluator(
        trainer.config,
        trainer.model,
        output_dir=tmp_path,
        em_engine=trainer,
    )
    monkeypatch.setattr(
        evaluator,
        "initialize_eval_student_transition_parameters",
        lambda loader: None,
    )

    with pytest.raises(ValueError, match="no autoregressive testcase targets"):
        evaluator.evaluate(loader)


@pytest.mark.parametrize(
    ("observed", "expected_utilities"),
    [
        ([True, True, True], [[0.5, 0.2], [0.5, 0.8]]),
        ([True, False, True], [[0.85, 0.2], [0.65, 0.8]]),
    ],
)
def test_solution_choice_uses_observed_scores_and_predicts_unobserved_rubrics(
    tmp_path,
    observed,
    expected_utilities,
):
    trainer = _trainer(tmp_path)
    states = torch.tensor(
        [
            [
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ]
    )
    observations = torch.tensor([[1, 0, 0]])
    observed = torch.tensor([observed], dtype=torch.bool)
    selected_solution = torch.ones((1, 3), dtype=torch.long)
    question_indices = torch.zeros((1, 3), dtype=torch.long)
    rubric_solutions = torch.tensor([[1, 1, 2]], dtype=torch.long)
    rationality = trainer.model.get_solution_rationality(torch.tensor([0]))
    predicted_rubric_scores = torch.tensor(
        [[[0.9, 0.7, 0.2], [0.1, 0.3, 0.8]]],
        requires_grad=True,
    )

    actual = trainer._solution_choice_log_likelihood(
        states,
        observations,
        observed,
        selected_solution,
        question_indices,
        rubric_solutions,
        rationality,
        predicted_rubric_scores,
    )
    expected = torch.log_softmax(
        rationality[0] * torch.tensor(expected_utilities),
        dim=-1,
    )[:, 0]
    assert torch.allclose(actual[0], expected)

    (-actual.mean()).backward()
    gradient = trainer.model.transition_models[0].solution_rationality.grad
    assert gradient is not None
    assert torch.isfinite(gradient)
    assert gradient.abs().item() > 0
    assert predicted_rubric_scores.grad is not None
    selected = (
        trainer.selected_rubric_mask(observed, selected_solution, rubric_solutions)
        .unsqueeze(1)
        .expand_as(predicted_rubric_scores)
    )
    assert predicted_rubric_scores.grad[selected].eq(0).all()
    assert predicted_rubric_scores.grad[~selected].abs().gt(0).all()

    optimizer = trainer.build_optimizer(
        SimpleNamespace(dataset=SimpleNamespace(indices=[0]))
    )
    optimized_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    assert id(trainer.model.transition_models[0].solution_rationality) in optimized_ids


def test_solution_prediction_uses_only_predicted_average_rubric_scores(tmp_path):
    trainer = _trainer(tmp_path)
    evaluator = LIBKTEMEvaluator(
        trainer.config,
        trainer.model,
        output_dir=tmp_path,
        em_engine=trainer,
    )
    states = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]])
    observed = torch.ones((1, 3), dtype=torch.bool)
    selected_solution = torch.ones((1, 3), dtype=torch.long)
    question_indices = torch.zeros((1, 3), dtype=torch.long)
    rubric_solutions = torch.tensor([[1, 1, 2]], dtype=torch.long)
    rationality = trainer.model.get_solution_rationality(torch.tensor([0]))
    predicted_rubric_scores = torch.tensor([[[0.9, 0.7, 0.2], [0.7, 0.5, 0.4]]])

    records = evaluator._predict_solution_records(
        states,
        observed,
        selected_solution,
        question_indices,
        rubric_solutions,
        rationality,
        predicted_rubric_scores,
    )

    expected_probability = torch.softmax(
        rationality[0] * torch.tensor([[0.8, 0.2], [0.6, 0.4]]),
        dim=-1,
    ).mean(dim=0)[0]
    assert len(records) == 1
    assert records[0]["predicted_solution"] == 1
    assert records[0]["predicted_probability"] == pytest.approx(
        expected_probability.item()
    )


@pytest.mark.parametrize("num_steps", [1, 3])
def test_solution_choice_conditions_e_step_and_complete_log_joint(tmp_path, num_steps):
    trainer = _trainer(tmp_path)
    trainer.forward_only = True
    trainer.resample_threshold = 0.0
    observations = torch.tensor([[[1, 0, 0], [0, -1, 0], [0, 0, 1]]])[:, :num_steps]
    batch = {
        "index": torch.tensor([0]),
        "observations": observations,
        "mask": observations.eq(-1),
        "length": torch.tensor([num_steps]),
        "solution_indices": torch.tensor([[[1, 1, 1], [1, -1, 1], [2, 2, 2]]])[
            :, :num_steps
        ],
        "rubric_question_indices": torch.tensor([[0, 0, 0]]),
        "rubric_solution_indices": torch.tensor([[1, 1, 2]]),
    }
    samples, log_weights = trainer._e_step_packed(batch, return_log_probs=True)
    a, b, c, d, loading = trainer.model.get_emission_constrained()
    predicted = trainer.model.mf_emission_probs(samples, a, b, c, d, loading)
    rationality = trainer.model.get_solution_rationality(batch["index"])

    # The selected solution's known scores are fixed; only missing criteria
    # and alternative solutions contribute model predictions to the utilities.
    utilities = [
        torch.stack(
            [torch.full_like(predicted[:, :, 0, 0], 0.5), predicted[:, :, 0, 2]],
            dim=-1,
        )
    ]
    emissions = [predicted[:, :, 0, 0].log() + torch.log1p(-predicted[:, :, 0, 1])]
    targets = [0]
    if num_steps == 3:
        utilities.extend(
            [
                torch.stack([predicted[:, :, 1, 1] / 2, predicted[:, :, 1, 2]], dim=-1),
                torch.stack(
                    [
                        predicted[:, :, 2, :2].mean(-1),
                        torch.ones_like(predicted[:, :, 2, 2]),
                    ],
                    dim=-1,
                ),
            ]
        )
        emissions.extend(
            [torch.log1p(-predicted[:, :, 1, 0]), predicted[:, :, 2, 2].log()]
        )
        targets.extend([0, 1])
    observation_log = sum(
        emission
        + torch.log_softmax(rationality[:, None, None] * utility, dim=-1)[..., target]
        for emission, utility, target in zip(emissions, utilities, targets)
    )
    torch.testing.assert_close(log_weights, torch.log_softmax(observation_log, dim=1))

    prior, beta, eta, gamma = trainer.model.get_students_constrained(batch["index"])
    actual = trainer._complete_log_joint_codeworkout(
        observations=observations,
        mask=batch["mask"],
        length=batch["length"],
        solution_indices=batch["solution_indices"],
        question_indices=batch["rubric_question_indices"],
        rubric_solutions=batch["rubric_solution_indices"],
        skill_samples=samples,
        a=a,
        b=b,
        c=c,
        d=d,
        loading=loading,
        prior=prior,
        beta=beta,
        eta=eta,
        gamma=gamma,
        rationality=rationality,
    )
    # This fixture starts every skill with prior, learning and forgetting
    # probabilities of 1/2, so each state contributes log(1/2).
    expected = observation_log + num_steps * 3 * torch.log(torch.tensor(0.5))
    torch.testing.assert_close(actual, expected)


def test_nonselected_solution_scores_do_not_affect_emission_likelihood(tmp_path):
    trainer = _trainer(tmp_path)
    states = torch.tensor([[[1.0, 1.0, 0.0]]])
    observed = torch.ones((1, 3), dtype=torch.bool)
    solution_indices = torch.ones((1, 3), dtype=torch.long)
    rubric_solutions = torch.tensor([[1, 1, 2]], dtype=torch.long)
    a, b, c, d, loading = trainer.model.get_emission_constrained()

    first = trainer._solution_emission_log_likelihood(
        torch.tensor([[1, 0, 0]]),
        observed,
        solution_indices,
        rubric_solutions,
        states,
        a,
        b,
        c,
        d,
        loading,
    )
    second = trainer._solution_emission_log_likelihood(
        torch.tensor([[1, 0, 1]]),
        observed,
        solution_indices,
        rubric_solutions,
        states,
        a,
        b,
        c,
        d,
        loading,
    )
    assert torch.allclose(first, second)


def test_missing_response_disables_learning_but_keeps_forgetting(tmp_path):
    trainer = _trainer(tmp_path)
    indices = torch.tensor([0])
    _, beta, eta, gamma = trainer.model.get_students_constrained(indices)
    previous_state = torch.tensor([[[0.0, 1.0, 0.0]]])

    ordinary = trainer._transition_probabilities(
        previous_state,
        beta,
        eta,
        gamma,
    )
    missing_response = trainer._apply_learning_time_mask(
        ordinary,
        previous_state,
        torch.tensor([False]),
    )

    assert missing_response[previous_state.eq(0)].eq(0).all()
    assert torch.allclose(
        missing_response[previous_state.eq(1)],
        ordinary[previous_state.eq(1)],
    )
    assert missing_response[0, 0, 1] < 1.0


def test_missing_response_transition_trains_forgetting_not_learning(tmp_path):
    trainer = _trainer(tmp_path)
    indices = torch.tensor([0])
    a, b, c, d, loading = trainer.model.get_emission_constrained()
    prior, beta, eta, gamma = trainer.model.get_students_constrained(indices)
    rationality = trainer.model.get_solution_rationality(indices)

    observations = torch.full((1, 2, 3), -1, dtype=torch.long)
    mask = torch.ones_like(observations, dtype=torch.bool)
    solution_indices = torch.full_like(observations, -1)
    skill_samples = torch.tensor([[[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]]])
    log_joint = trainer._complete_log_joint_codeworkout(
        observations=observations,
        mask=mask,
        length=torch.tensor([2]),
        solution_indices=solution_indices,
        question_indices=torch.tensor([[0, 0, 0]]),
        rubric_solutions=torch.tensor([[1, 1, 2]]),
        skill_samples=skill_samples,
        a=a,
        b=b,
        c=c,
        d=d,
        loading=loading,
        prior=prior,
        beta=beta,
        eta=eta,
        gamma=gamma,
        rationality=rationality,
    ).sum()

    beta_gradient, eta_gradient = torch.autograd.grad(
        log_joint,
        (
            trainer.model.transition_models[0].beta,
            trainer.model.transition_models[0].eta,
        ),
        allow_unused=True,
    )
    assert beta_gradient is None or beta_gradient.eq(0).all()
    assert eta_gradient is not None
    assert eta_gradient.abs().sum() > 0


def test_backward_smoothing_cannot_restore_learning_at_missing_response(tmp_path):
    trainer = _trainer(tmp_path)
    state_history = [
        torch.tensor([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]]),
        torch.ones((1, 2, 3)),
    ]
    weight_history = [
        torch.full((1, 2), 0.5),
        torch.full((1, 2), 0.5),
    ]
    _, beta, eta, gamma = trainer.model.get_students_constrained(torch.tensor([0]))

    smoothed, _ = trainer._sample_smoothed_trajectories_ffbs(
        state_history=state_history,
        weight_history=weight_history,
        length=torch.tensor([2]),
        beta=beta,
        eta=eta,
        gamma=gamma,
        num_samples=8,
        learning_time_mask=torch.tensor([[True, False]]),
    )

    # The known state at t=1 can only descend from the already-known particle.
    assert smoothed[:, :, 0, :].eq(1).all()


def test_semantic_rubric_without_skills_keeps_finite_zero_loading():
    emission = EmissionModel(
        num_skills=3,
        num_rubrics=2,
        qmatrix=torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ),
    )
    assert torch.isfinite(emission.loading).all()
    assert emission.loading[1].eq(0).all()


def test_main_and_factories_dispatch_codeworkout_engine(tmp_path):
    trainer = _trainer(tmp_path)
    config = trainer.config
    config.training.method = "MLE"
    config.data.data_path = str(tmp_path / "CodeWorkoutS19" / "dataset.json")

    _configure_codeworkout_s19(config)

    assert config.training.method == "em-approx-v2"
    assert config.likelihood_llm.mode == "nonllm"
    assert isinstance(
        build_trainer(config, trainer.model, output_dir=tmp_path),
        LIBKTEMTrainerApprox,
    )
    assert isinstance(
        build_evaluator(config, trainer.model, output_dir=str(tmp_path)),
        LIBKTEMEvaluator,
    )


def test_main_preserves_explicit_codeworkout_baseline_method(tmp_path):
    config = ExperimentConfig.from_dict(
        {
            "exp_name": "CodeWorkoutS19",
            "data": {"data_path": str(tmp_path / "CodeWorkoutS19" / "dataset.json")},
            "training": {
                "models": "DBKT,GKT,HCGKT",
                "method": "MLE",
            },
        }
    )

    _configure_codeworkout_s19(config)

    assert config.training.method == "MLE"
    assert config.likelihood_llm.mode == "nonllm"
