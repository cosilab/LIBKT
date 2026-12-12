"""
I/O utilities for saving model parameters, datasets, and predictions.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, List

import numpy as np
import torch

from .paths import experiment_output_dir

if TYPE_CHECKING:
    from libkt.config import ExperimentConfig
    from libkt.data.schema import Dataset
    from libkt.model.emission import EmissionModel
    from libkt.model.transition import TransitionModel

logger = logging.getLogger(__name__)


def setup_output_dir(
    model_names: List[str],
    seed: int,
    config: ExperimentConfig,
    base_dir: str = "results",
) -> List[Path]:
    """Create result directories using structure and generation-model tags."""
    paths = [
        experiment_output_dir(name, seed, config, base_dir) for name in model_names
    ]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
    return paths


def project_root_from_config(config_path: Path | None) -> Path:
    """Resolve the project root used for config-relative paths."""
    if config_path is None:
        return Path.cwd()
    if config_path.parent.name == "configs":
        return config_path.parent.parent
    return config_path.parent


def save_generated_data(
    output_dir: Path,
    dataset: Dataset,
    qmatrix: torch.Tensor,
    true_transitions: List[TransitionModel],
    true_emission: EmissionModel,
    true_skills: List[torch.Tensor],
    true_student_transitions: List[TransitionModel],
) -> None:
    """Save generated synthetic data and ground-truth parameters."""

    # Save Q-matrix
    np.savetxt(output_dir / "qmatrix.csv", qmatrix.numpy(), delimiter=",", fmt="%.4f")

    # Save base transition parameters
    trans_params = {
        "beta": [t.beta.tolist() for t in true_transitions],
        "eta": [t.eta.tolist() for t in true_transitions],
        "gamma": [
            {str(k): v.tolist() for k, v in t.gamma.items()} for t in true_transitions
        ],
        "prerequisite_map": {
            str(k): v for k, v in true_transitions[0].skill_graph.items()
        },
    }
    with open(output_dir / "true_transition_base.json", "w") as f:
        json.dump(trans_params, f, indent=2)

    # Save emission parameters
    emit_params = {
        "a": true_emission.a.tolist(),
        "b": true_emission.b.tolist(),
        "c": true_emission.c.tolist(),
        "d": true_emission.d.tolist(),
    }
    with open(output_dir / "true_emission.json", "w") as f:
        json.dump(emit_params, f, indent=2)

    # Save per-student transition parameters
    student_params = []
    for i, st in enumerate(true_student_transitions):
        student_params.append(
            {
                "student_id": f"stu_{i:03d}",
                "beta": st.beta.tolist(),
                "eta": st.eta.tolist(),
                "gamma": {str(k): v.tolist() for k, v in st.gamma.items()},
            }
        )
    with open(output_dir / "true_student_transitions.json", "w") as f:
        json.dump(student_params, f, indent=2)

    # Save true skill trajectories
    skills_data = []
    for i, skills in enumerate(true_skills):
        skills_data.append(
            {
                "student_id": f"stu_{i:03d}",
                "trajectory": skills.tolist(),
            }
        )
    with open(output_dir / "true_skill_trajectories.json", "w") as f:
        json.dump(skills_data, f, indent=2)

    # Save student responses
    responses_data = []
    for student in dataset.students:
        for ts in student.time_steps:
            for resp in ts.responses:
                responses_data.append(
                    {
                        "student_id": student.student_id,
                        "time_step": ts.t,
                        "question_id": resp.question_id,
                        "rubric_scores": resp.rubric_scores,
                    }
                )
    with open(output_dir / "student_responses.csv", "w", newline="") as f:
        if responses_data:
            writer = csv.DictWriter(f, fieldnames=responses_data[0].keys())
            writer.writeheader()
            writer.writerows(responses_data)

    logger.info(f"  Saved generated data to {output_dir}")


def save_predictions(
    output_dir: Path,
    predictions: List[float],
    truth: List[float],
    prefix: str = "test",
) -> None:
    """Save predictions and ground truth."""
    results = {
        "predictions": predictions,
        "truth": truth,
    }
    with open(output_dir / f"{prefix}_predictions.json", "w") as f:
        json.dump(results, f, indent=2)

    # Also save as CSV for easier analysis
    with open(output_dir / f"{prefix}_predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["prediction", "truth"])
        for p, t in zip(predictions, truth):
            writer.writerow([p, t])
