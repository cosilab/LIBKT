"""The bundled synthetic workflow must run without external experiment assets."""

import json
from pathlib import Path

import torch

from libkt.config import ExperimentConfig
from libkt.data.schema import Dataset
from libkt.data.synthesis import build_scenario, generate_students
from libkt.main import run_pipeline
from libkt.utils.io import save_generated_data
from libkt.utils.paths import experiment_output_dir


def test_synthetic_example_runs_end_to_end(tmp_path, monkeypatch):
    example = Path(__file__).resolve().parents[1] / "configs" / "synthesis.json"
    config = ExperimentConfig.from_json(example)
    config.data.data_path = str(tmp_path / "data" / "dataset.json")
    monkeypatch.chdir(tmp_path)

    run_pipeline(config)

    path = Path(config.data.data_path)
    dataset = Dataset.from_dict("synthesis", json.loads(path.read_text()))
    assert dataset.num_students == 50
    assert dataset.num_skills == 3
    assert dataset.num_rubrics > 0
    assert config.qmatrix.construction_method == "predefined"
    matrix = json.loads(path.with_name("qmatrix.json").read_text())
    assert len(matrix) == dataset.num_rubrics
    output = experiment_output_dir("BKT", config.training.seed, config)
    metrics = json.loads((output / "metrics.json").read_text())
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert (output / "predictions.json").is_file()


def test_synthetic_ground_truth_exports_current_transition_graph(tmp_path):
    skills, questions, graph, matrix, emission, _ = build_scenario(seed=7)
    students, trajectories, transitions = generate_students(
        emission, questions, graph, num_students=2, T=2, seed=7
    )
    dataset = Dataset("synthetic", skills, questions, students)
    save_generated_data(
        tmp_path, dataset, matrix, transitions[:1], emission, trajectories, transitions
    )
    payload = json.loads((tmp_path / "true_transition_base.json").read_text())
    assert payload["prerequisite_map"] == {
        str(key): value for key, value in graph.items()
    }
    assert all(torch.isfinite(value.float()).all() for value in trajectories)
