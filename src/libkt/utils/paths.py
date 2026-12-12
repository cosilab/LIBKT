"""Pure filesystem path conventions shared by runners and analysis tools."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from libkt.config import ExperimentConfig


def _qmatrix_layout_tag(config: ExperimentConfig) -> str:
    """Return the result tag for the Q-matrix and skill-graph strategy."""
    raw_update_mode = getattr(config.training, "update_qmatrix", "none")
    if raw_update_mode is True:
        update_mode = "gradient"
    elif raw_update_mode is False or raw_update_mode is None:
        update_mode = "none"
    else:
        update_mode = str(raw_update_mode).strip().lower()

    if update_mode in {"gradient", "llm"}:
        return "auto"
    predefined_qmatrix = (
        str(config.qmatrix.construction_method).strip().lower() == "predefined"
    )
    predefined_skillgraph = (
        str(config.skill_graph.construction_method).strip().lower() == "predefined"
    )
    if predefined_qmatrix and predefined_skillgraph:
        return "predefined"
    if predefined_qmatrix:
        return "predefined_qmatrix"
    if predefined_skillgraph:
        return "predefined_skillgraph"
    return "static"


def _model_name_tag(model_name: str, *, fallback: str = "nonllm") -> str:
    """Return a lowercase, filesystem-safe model-name leaf."""
    leaf = re.split(r"[/\\]+", str(model_name).strip().rstrip("/\\"))[-1]
    tag = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", leaf)
    tag = tag.strip(" .").lower()
    return tag or fallback


def experiment_output_dir(
    model_name: str,
    seed: int,
    config: ExperimentConfig,
    base_dir: str | Path = "results",
) -> Path:
    """Return an experiment result path without creating directories."""
    level2_tag = _qmatrix_layout_tag(config)
    level3_tag = _model_name_tag(config.generation_llm.model_name)
    wtc_tag = "_wtc" if config.training.include_testcase_scores else ""
    norubrics_tag = "-norubrics" if not config.training.include_rubrics else ""

    if model_name.lower() == "libkt-noisy":
        from ..config import validate_observation_epsilon

        epsilon = validate_observation_epsilon(config.dbn.emission.epsilon)
        output_dir = Path(
            f"{base_dir}/{config.exp_name}{wtc_tag}_libkt-noisy_eps-{epsilon!r}_{config.training.method.lower()}{norubrics_tag}_s{seed}"
            f"/{level2_tag}/{level3_tag}"
        )
    elif model_name.lower() == "libkt":
        output_dir = Path(
            f"{base_dir}/{config.exp_name}{wtc_tag}_{config.training.method.lower()}{norubrics_tag}_s{seed}"
            f"/{level2_tag}/{level3_tag}"
        )
    else:
        output_dir = Path(
            f"{base_dir}/baselines/{config.exp_name}{wtc_tag}_{model_name.lower()}_s{seed}"
            f"/{level2_tag}/{level3_tag}"
        )
    return output_dir
