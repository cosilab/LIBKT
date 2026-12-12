import json
import sys
from pathlib import Path

import pytest

import libkt.main_eval as eval_code_gen
import libkt.evaluation.em_evaluator_code as code_evaluator
import libkt.main as main_module
from libkt.config import ExperimentConfig
from libkt.llm.usage import LLMResponse
from libkt.utils.io import setup_output_dir


@pytest.mark.parametrize(
    ("qmatrix_method", "skill_graph_method", "update_mode", "expected_level2"),
    [
        ("prompts", "prompts", "llm", "auto"),
        ("predefined", "predefined", "none", "predefined"),
        ("prompts", "prompts", "none", "static"),
        ("predefined", "predefined", "gradient", "auto"),
        ("predefined", "prompts", "none", "predefined_qmatrix"),
        ("prompts", "predefined", "none", "predefined_skillgraph"),
    ],
)
def test_output_layout_uses_matrix_strategy_and_generation_llm(
    tmp_path,
    qmatrix_method,
    skill_graph_method,
    update_mode,
    expected_level2,
) -> None:
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.training.method = "EM-Approx-V2"
    config.training.update_qmatrix = update_mode
    config.qmatrix.construction_method = qmatrix_method
    config.skill_graph.construction_method = skill_graph_method
    config.generation_llm.model_name = "org/Generation Model"

    [output_dir] = setup_output_dir(
        ["LIBKT"],
        42,
        config,
        base_dir=str(tmp_path),
    )

    assert output_dir == (
        tmp_path
        / "CodeWorkoutS19_em-approx-v2_s42"
        / expected_level2
        / "generation model"
    )
    assert output_dir.is_dir()


@pytest.mark.parametrize("setting", ["predefined_qmatrix", "predefined_skillgraph"])
def test_mixed_predefined_configs_create_matching_result_subfolders(tmp_path, setting):
    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs/codeworkouts19/libkt"
        / setting
        / "em-approx_gemma4-31b.json"
    )
    config = ExperimentConfig.from_json(config_path)
    [output_dir] = setup_output_dir(["LIBKT"], 123, config, base_dir=str(tmp_path))

    assert output_dir == (
        tmp_path / "CodeWorkoutS19_em-approx-v2_s123" / setting / "gemma-4-31b-it"
    )
    assert output_dir.is_dir()


def test_default_code_generation_artifacts_share_result_directory(tmp_path) -> None:
    generation_config = type("GenerationConfig", (), {"model_name": "org/generator"})

    assert (
        code_evaluator.code_generation_output_dir(tmp_path, generation_config)
        == tmp_path
    )
    assert code_evaluator.code_generation_output_dir(
        tmp_path,
        generation_config,
        suffix="_gt-scores",
    ) == (tmp_path / "generator_gt-scores")


def test_same_folder_generation_metrics_preserve_model_metrics(tmp_path) -> None:
    (tmp_path / "metrics.json").write_text(
        json.dumps({"accuracy": 0.75}),
        encoding="utf-8",
    )
    llm_config = type("LLMConfig", (), {"model_name": "org/generator"})

    code_metrics = code_evaluator.evaluate(
        [],
        generation_llm_config=llm_config,
        grading_llm_config=llm_config,
        output_dir=tmp_path,
        template_dir=tmp_path,
    )

    saved_metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert saved_metrics["accuracy"] == 0.75
    assert saved_metrics["codebleu"] == code_metrics["codebleu"]


def test_eval_code_gen_keeps_ground_truth_results_in_subfolder(
    tmp_path,
    monkeypatch,
) -> None:
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    code_evaluator.save_evaluation_inputs(
        [
            {
                "uid": "student",
                "source_question_id": "q1",
                "true_solution_index": 1,
                "ground_truth_rubric_scores": [
                    {"description": "Criterion", "score": 1}
                ],
            }
        ],
        result_dir,
    )
    (result_dir / "metrics.json").write_text(
        json.dumps({"accuracy": 0.75}),
        encoding="utf-8",
    )

    dataset_dir = tmp_path / "CodeWorkoutS19"
    (dataset_dir / "question_template").mkdir(parents=True)
    (dataset_dir / "answer_template").mkdir()
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.data.data_path = str(dataset_dir / "dataset.json")
    config.training.method = "em-approx-v2"
    config.generation_llm.model_name = "org/generator"
    config.test_grading_llm.model_name = "org/test-grader"

    captured = {}

    def fake_evaluate(records, **kwargs):
        captured["records"] = records
        captured.update(kwargs)
        return {"codebleu": 0.5}

    monkeypatch.setattr(
        eval_code_gen,
        "setup_output_dir",
        lambda *args, **kwargs: [result_dir],
    )
    monkeypatch.setattr(code_evaluator, "evaluate", fake_evaluate)

    eval_code_gen.run_code_generation_evaluation(config, use_gt_condition=True)

    assert captured["output_dir"] == result_dir
    assert captured["output_dir_suffix"] == "_gt-scores"
    assert captured["test_grading_llm_config"] is config.test_grading_llm
    assert captured["records"][0]["generation_condition"] == "ground_truth"
    assert json.loads((result_dir / "metrics.json").read_text()) == {"accuracy": 0.75}
    assert json.loads(
        (result_dir / "generator_gt-scores" / "metrics.json").read_text()
    ) == {"accuracy": 0.75, "codebleu": 0.5}


def test_eval_code_gen_reuses_generated_codes_without_generation(
    tmp_path,
    monkeypatch,
) -> None:
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    saved_submission = {
        "uid": "student",
        "source_question_id": "q1",
        "generated_code": "class Answer {}",
    }
    (result_dir / "generated_codes.json").write_text(
        json.dumps({"submissions": [saved_submission], "metrics": {}}),
        encoding="utf-8",
    )
    (result_dir / "metrics.json").write_text(
        json.dumps({"accuracy": 0.75}),
        encoding="utf-8",
    )

    dataset_dir = tmp_path / "CodeWorkoutS19"
    (dataset_dir / "question_template").mkdir(parents=True)
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.data.data_path = str(dataset_dir / "dataset.json")
    config.training.method = "LLMKT"
    config.generation_llm.model_name = "org/generator"
    config.test_grading_llm.model_name = "org/test-grader"
    captured = {}

    def fake_evaluate_generated(records, **kwargs):
        captured["records"] = records
        captured.update(kwargs)
        return {"generated_code_rubric_accuracy": 0.5}

    monkeypatch.setattr(
        eval_code_gen,
        "setup_output_dir",
        lambda *args, **kwargs: [result_dir],
    )
    monkeypatch.setattr(
        code_evaluator,
        "evaluate_generated_code",
        fake_evaluate_generated,
    )
    monkeypatch.setattr(
        code_evaluator,
        "evaluate",
        lambda *args, **kwargs: pytest.fail("code generation should not run"),
    )

    eval_code_gen.run_code_generation_evaluation(config)

    assert captured["records"] == [saved_submission]
    assert captured["output_dir"] == result_dir
    assert captured["generation_llm_model"] == "org/generator"
    assert not (dataset_dir / "answer_template").exists()
    assert json.loads((result_dir / "metrics.json").read_text()) == {
        "accuracy": 0.75,
        "generated_code_rubric_accuracy": 0.5,
    }


@pytest.mark.parametrize(
    ("dataset", "language", "use_gt", "entrypoint"),
    [
        ("CodeWorkoutS19", "java", False, "standalone"),
        ("FalconCode62", "python", False, "standalone"),
        ("CodeWorkoutS19", "java", True, "standalone"),
        ("CodeWorkoutS19", "java", False, "main"),
    ],
)
def test_generate_only_cli_saves_code_without_evaluation(
    tmp_path, monkeypatch, dataset, language, use_gt, entrypoint
):
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    record = {
        "uid": "student",
        "source_question_id": "q1",
        "question": "Write a function.",
        "true_solution_index": 1,
        "predicted_solution_index": 2,
        "predicted_rubric_scores": [
            {"description": "Uses a loop", "predicted_score": 0}
        ],
        "ground_truth_rubric_scores": [{"description": "Uses a loop", "score": 1}],
    }
    inputs_path = code_evaluator.save_evaluation_inputs([record], result_dir)
    original_inputs = inputs_path.read_bytes()
    metrics_path = result_dir / "metrics.json"
    metrics_path.write_text('{"accuracy": 0.75}\n', encoding="utf-8")
    original_metrics = metrics_path.read_bytes()

    # Generation needs the student-visible starter only, with no test harness.
    dataset_dir = tmp_path / dataset
    answer_dir = dataset_dir / "answer_template"
    answer_dir.mkdir(parents=True)
    extension = "py" if language == "python" else "java"
    starter = "def answer():\n    pass" if language == "python" else "int answer() {}"
    generated = (
        "def answer():\n    return 1"
        if language == "python"
        else "int answer() { return 1; }"
    )
    (answer_dir / f"q1.{extension}").write_text(starter, encoding="utf-8")
    config = ExperimentConfig(exp_name=dataset)
    config.data.data_path = str(dataset_dir / "dataset.json")
    config.training.device = "cpu"
    config.training.method = "em-approx-v2"
    config.generation_llm.model_name = "org/generator"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    prompts = []
    events = []

    class GenerationClient:
        def chat_template(self, batch, **kwargs):
            prompts.extend(batch)
            events.append("generate")
            return [
                LLMResponse(
                    f"```{language}\n{generated}\n```",
                    {"input_tokens": 10, "output_tokens": 20, "reasoning_tokens": 0},
                )
            ]

        def close(self):
            events.append("close")

    def client_factory(config, *, purpose):
        assert purpose == "code-generation"
        events.append("load")
        return GenerationClient()

    def fail_evaluation(*args, **kwargs):
        pytest.fail("generation-only must not invoke evaluation or resolve a grader")

    monkeypatch.setattr(eval_code_gen, "setup_output_dir", lambda *a, **k: [result_dir])
    monkeypatch.setattr(
        eval_code_gen, "configure_experiment_devices", lambda *a, **k: None
    )
    monkeypatch.setattr(
        main_module, "configure_experiment_devices", lambda *a, **k: None
    )
    monkeypatch.setattr(code_evaluator, "_build_llm_client", client_factory)
    monkeypatch.setattr(
        code_evaluator, "_resolve_test_grading_llm_config", fail_evaluation
    )
    monkeypatch.setattr(
        code_evaluator, "_grade_and_score_generated_code", fail_evaluation
    )
    monkeypatch.setattr(
        eval_code_gen, "_merge_code_generation_metrics", fail_evaluation
    )

    arguments = ["--config", str(config_path), "--generate-only"]
    if use_gt:
        arguments.append("--use-gt-condition")
    if entrypoint == "main":
        monkeypatch.setattr(sys, "argv", ["libkt", "--eval-code-gen", *arguments])
        main_module.main()
    else:
        eval_code_gen.main(arguments)

    output_dir = result_dir / "generator_gt-scores" if use_gt else result_dir
    payload = json.loads((output_dir / "generated_codes.json").read_text())
    assert payload["status"] == "generated"
    assert payload["generation_llm_model"] == "org/generator"
    assert payload["test_grading_llm_model"] is None
    assert payload["metrics"] == {}
    assert payload["submissions"][0]["generated_code"] == generated
    assert payload["submissions"][0]["answer_template"] == starter
    assert payload["llm_token_usage"]["generation"]["output_tokens"] == 20
    assert payload["llm_token_usage"]["grading"]["output_tokens"] == 0
    assert starter in prompts[0]
    assert f"Uses a loop: {'PASS' if use_gt else 'FAIL'}" in prompts[0]
    assert events == ["load", "generate", "close"]
    assert metrics_path.read_bytes() == original_metrics
    assert inputs_path.read_bytes() == original_inputs
    if use_gt:
        assert not (output_dir / "metrics.json").exists()

    # Repeating generation-only reuses the artifact, even without starter files.
    saved_codes = (output_dir / "generated_codes.json").read_bytes()
    (answer_dir / f"q1.{extension}").unlink()
    answer_dir.rmdir()
    eval_code_gen.run_code_generation_evaluation(
        config, generate_only=True, use_gt_condition=use_gt
    )
    assert (output_dir / "generated_codes.json").read_bytes() == saved_codes
    assert events == ["load", "generate", "close"]
    assert metrics_path.read_bytes() == original_metrics


@pytest.mark.parametrize("mode", ["recompute_tc", "recompute_codesim", "recompute_smt"])
def test_generate_only_rejects_recomputation(mode):
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    with pytest.raises(ValueError, match="--generate-only cannot be combined"):
        eval_code_gen.run_code_generation_evaluation(
            config, generate_only=True, **{mode: True}
        )


def test_eval_code_gen_recomputes_only_testcases_from_saved_code(
    tmp_path,
    monkeypatch,
) -> None:
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    (result_dir / "generated_codes.json").write_text("{}", encoding="utf-8")

    dataset_dir = tmp_path / "CodeWorkoutS19"
    question_template_dir = dataset_dir / "question_template"
    question_template_dir.mkdir(parents=True)
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.data.data_path = str(dataset_dir / "dataset.json")
    config.training.method = "em-approx-v2"
    config.generation_llm.model_name = "org/generator"

    captured = {}

    def fake_recompute_testcase_metrics(**kwargs):
        captured.update(kwargs)
        return {"generated_code_testcase_accuracy": 1.0}

    monkeypatch.setattr(
        eval_code_gen,
        "setup_output_dir",
        lambda *args, **kwargs: [result_dir],
    )
    monkeypatch.setattr(
        code_evaluator,
        "recompute_testcase_metrics",
        fake_recompute_testcase_metrics,
    )
    monkeypatch.setattr(
        code_evaluator,
        "evaluate",
        lambda *args, **kwargs: pytest.fail("code generation should not run"),
    )

    eval_code_gen.run_code_generation_evaluation(config, recompute_tc=True)

    assert captured == {
        "output_dir": result_dir,
        "template_dir": question_template_dir,
    }
    assert not (dataset_dir / "answer_template").exists()


def test_eval_code_gen_parser_accepts_recompute_tc() -> None:
    args = eval_code_gen._build_argument_parser().parse_args(["--recompute-tc"])

    assert args.recompute_tc is True


@pytest.mark.parametrize(
    ("argument", "attribute"),
    [
        ("--recompute_codesim", "recompute_codesim"),
        ("--recompute_smt", "recompute_smt"),
    ],
)
def test_eval_code_gen_parser_accepts_selective_recomputation(
    argument,
    attribute,
) -> None:
    args = eval_code_gen._build_argument_parser().parse_args([argument])

    assert getattr(args, attribute) is True


def test_eval_code_gen_recomputes_only_code_similarity(tmp_path, monkeypatch) -> None:
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    (result_dir / "generated_codes.json").write_text("{}", encoding="utf-8")

    dataset_dir = tmp_path / "CodeWorkoutS19"
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.data.data_path = str(dataset_dir / "dataset.json")
    config.training.method = "em-approx-v2"
    config.generation_llm.model_name = "org/generator"
    captured = {}

    monkeypatch.setattr(
        eval_code_gen,
        "setup_output_dir",
        lambda *args, **kwargs: [result_dir],
    )
    monkeypatch.setattr(
        code_evaluator,
        "recompute_code_similarity_metrics",
        lambda **kwargs: captured.update(kwargs),
    )

    eval_code_gen.run_code_generation_evaluation(config, recompute_codesim=True)

    assert captured == {"output_dir": result_dir, "language": "java"}
    assert not (dataset_dir / "question_template").exists()


def test_eval_code_gen_recomputes_only_semantic_metrics(
    tmp_path,
    monkeypatch,
) -> None:
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    (result_dir / "generated_codes.json").write_text("{}", encoding="utf-8")

    dataset_dir = tmp_path / "CodeWorkoutS19"
    config = ExperimentConfig(exp_name="CodeWorkoutS19")
    config.data.data_path = str(dataset_dir / "dataset.json")
    config.training.method = "em-approx-v2"
    config.generation_llm.model_name = "org/generator"
    config.test_grading_llm.model_name = "org/grader"
    captured = {}

    def fake_recompute_semantic_metrics(**kwargs):
        captured.update(kwargs)
        return {"generated_code_failed_rubric_count": 0}

    monkeypatch.setattr(
        eval_code_gen,
        "setup_output_dir",
        lambda *args, **kwargs: [result_dir],
    )
    monkeypatch.setattr(
        code_evaluator,
        "recompute_semantic_metrics",
        fake_recompute_semantic_metrics,
    )

    eval_code_gen.run_code_generation_evaluation(config, recompute_smt=True)

    assert captured == {
        "output_dir": result_dir,
        "test_grading_llm_config": config.test_grading_llm,
        "language": "java",
    }
    assert not (dataset_dir / "question_template").exists()
