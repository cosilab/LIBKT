"""Analysis must discover artifacts produced by the current experiment runner."""

import json

import pytest

from libkt.analysis.compute_skill_rubric_correlation import (
    find_student_prediction_files,
)
from libkt.analysis.find_wrong_rubric_prediction import analyze_config
from libkt.config import ExperimentConfig
from libkt.main import _configure_solution_aware_code_dataset
from libkt.utils.io import setup_output_dir
from libkt.utils.paths import experiment_output_dir


@pytest.mark.parametrize(
    "experiment,model,method,update,testcases,include_rubrics",
    [
        ("CodeWorkoutS19", "LIBKT", "EM-Approx", "none", False, True),
        ("FalconCode", "LIBKT", "EM-Approx", "llm", False, True),
        ("FalconCode62_incorub", "LIBKT-noisy", "EM-Approx", "none", True, True),
        ("CodeWorkoutS19", "IRT_tau", "MLE", "none", False, True),
        ("FalconCode", "BKT", "MLE", "none", True, True),
        ("CodeWorkoutS19", "LIBKT", "LLMKT", "none", False, False),
    ],
)
def test_config_analysis_discovers_current_outputs(
    tmp_path, experiment, model, method, update, testcases, include_rubrics
):
    config = ExperimentConfig.from_dict(
        {
            "exp_name": experiment,
            "dbn": {"emission": {"epsilon": 0.1}},
            "generation_llm": {"model_name": "org/Generator"},
            "training": {
                "models": model,
                "method": method,
                "update_qmatrix": update,
                "include_testcase_scores": testcases,
                "include_rubrics": include_rubrics,
            },
        }
    )
    config_path = tmp_path / "configs" / "experiment.json"
    config.to_json(config_path)
    _configure_solution_aware_code_dataset(config)
    results = tmp_path / "results"
    expected = experiment_output_dir(model, 123, config, results)
    assert not expected.exists()
    [directory] = setup_output_dir([model], 123, config, str(results))
    (directory / "predictions.json").write_text(
        json.dumps(
            {
                "predictions": [
                    {
                        "source_question_id": "q1",
                        "rubric_index": 0,
                        "split": "test",
                        "true": 1,
                        "pred_prob": 0.2,
                    }
                ]
            }
        )
    )
    student_path = directory / "student_predictions.json"
    student_path.write_text('{"students": []}')

    [(_, json_path, csv_path)] = analyze_config(
        config_path, seed=123, results_dir=results
    )
    assert directory == expected
    assert json_path.parent == directory
    assert json_path.is_file() and csv_path.is_file()
    assert find_student_prediction_files(
        config, config_path, 123, results_dir=results
    ) == [(model, student_path)]
