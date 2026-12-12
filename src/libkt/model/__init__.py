"""Model sub-package — DBN construction, transition, emission, and parameters."""

import random
from typing import Dict, List

import numpy as np
import torch

from libkt.config import ExperimentConfig

from .baselines.pykt import (
    is_pykt_model_name,
    normalize_pykt_model_name,
)
from .dbn import LIBKTModel, normalize_qmatrix_update_mode
from .emission import EmissionModel
from .noisy import LIBKTNoisyModel
from .transition import TransitionModel

MODEL_ALIASES = {
    "libkt": "LIBKT",
    "libkt-noisy": "LIBKT-noisy",
    "libktnoisy": "LIBKT-noisy",
    "majority": "Majority",
    "bkt": "BKT",
    "dbkt": "DBKT",
    "irt": "IRT",
    "dbkttau": "DBKT_tau",
    "irttau": "IRT_tau",
}


def configured_model_names(raw_models: str | None) -> list[str]:
    if raw_models is None or not str(raw_models).strip():
        return ["LIBKT"]

    names: list[str] = []
    for raw_name in str(raw_models).split(","):
        token = raw_name.strip()
        if not token:
            continue
        key = token.lower().replace("_", "").replace(" ", "")
        normalized = MODEL_ALIASES.get(key) or MODEL_ALIASES.get(token.lower())
        if normalized is None and is_pykt_model_name(token):
            normalized = normalize_pykt_model_name(token)
        if normalized is None:
            raise ValueError(
                f"Unsupported model {token!r} for libkt.main. "
                "Supported local models are LIBKT, LIBKT-noisy, Majority, BKT, DBKT, IRT, "
                "DBKT_tau, IRT_tau, and "
                "the pyKT baseline model names."
            )
        if normalized not in names:
            names.append(normalized)

    return names or ["LIBKT"]


def _pykt_sequence_length(dataset, max_time_steps: int) -> int:
    """Compute sequence length from the same encoded tensors as the DBN."""
    from ..data.dataset import LIBKTDataset

    encoded = LIBKTDataset(dataset, max_time_steps=max_time_steps)
    max_len = max(
        (
            int((~mask[:length]).sum().item())
            for mask, length in zip(encoded.masks, encoded.lengths)
        ),
        default=0,
    )
    return max(2, max_len)


def build_model(
    model_name: str,
    config: ExperimentConfig,
    dataset,
    qmatrix: torch.Tensor | None,
    skill_graph: Dict[int, List[int]],
    priors: Dict[str, torch.Tensor],
):
    qmatrix_update_mode = normalize_qmatrix_update_mode(config.training.update_qmatrix)
    common_kwargs = {
        "num_students": dataset.num_students,
        "num_skills": dataset.num_skills,
        "num_rubrics": dataset.num_rubrics,
        "qmatrix": qmatrix,
        "skill_graph": skill_graph,
        "priors": priors,
        "update_qmatrix": qmatrix_update_mode == "gradient",
        "device": config.training.device,
    }

    if model_name in {"LIBKT", "LIBKT-noisy"}:
        libkt_kwargs = dict(common_kwargs)
        libkt_kwargs["update_qmatrix"] = qmatrix_update_mode
        model_class = LIBKTModel
        if model_name == "LIBKT-noisy":
            from ..config import validate_observation_epsilon

            libkt_kwargs["epsilon"] = validate_observation_epsilon(
                config.dbn.emission.epsilon
            )
            libkt_kwargs["semantic_rubric_mask"] = torch.tensor(
                [
                    str(getattr(rubric, "rubric_type", "semantic")).lower()
                    != "testcase"
                    for question in dataset.questions
                    for rubric in question.rubrics
                ],
                dtype=torch.bool,
            )
            model_class = LIBKTNoisyModel
        return model_class(
            **libkt_kwargs,
            solution_rationality_init=config.training.solution_rationality_init,
        )

    if model_name == "Majority":
        from .baselines.majority import MajorityBaseline

        return MajorityBaseline(
            num_rubrics=dataset.num_rubrics,
            device=config.training.device,
        )

    if qmatrix_update_mode == "llm":
        raise ValueError(
            "training.update_qmatrix='llm' is currently supported only by "
            "the LIBKT model."
        )

    if model_name in {"DBKT_tau", "IRT_tau"}:
        common_kwargs["train_solution_rationality"] = True
        common_kwargs["solution_rationality_init"] = (
            config.training.solution_rationality_init
        )

    if model_name == "BKT":
        from .baselines.bkt import BayesianKnowledgeTracing

        return BayesianKnowledgeTracing(**common_kwargs)

    if model_name in {"DBKT", "DBKT_tau"}:
        from .baselines.dbkt import DynamicBayesianKnowledgeTracing

        return DynamicBayesianKnowledgeTracing(**common_kwargs)

    if model_name in {"IRT", "IRT_tau"}:
        from .baselines.irt import ItemResponseTheory

        return ItemResponseTheory(**common_kwargs)

    if is_pykt_model_name(model_name):
        from .baselines.pykt import PyKTKnowledgeTracing

        seed = int(config.training.seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        sequence_length = _pykt_sequence_length(
            dataset,
            int(config.data.max_time_steps),
        )
        return PyKTKnowledgeTracing(
            model_name=normalize_pykt_model_name(model_name),
            sequence_length=sequence_length,
            **common_kwargs,
        )

    raise ValueError(f"Unsupported model: {model_name}")


__all__ = [
    "LIBKTModel",
    "LIBKTNoisyModel",
    "TransitionModel",
    "EmissionModel",
    "configured_model_names",
    "build_model",
]
