"""PyKT-library baseline adapter for the LIBKT DBN API.

This module integrates **all** pykt-library knowledge-tracing models into
LIBKT's ``model/__init__.py`` contract.  It consolidates the model registry,
data-export utilities, and evaluation protocol previously spread across
``src/baselines/{registry,data,runner}.py``. The training entry point lives in
``libkt.inference.pykt_trainer`` so it can follow the shared trainer factory.

Usage (via ``libkt.main``)::

    python -m libkt.main \\
        --config configs/csedm/baselines/predefined.json --seed 123

Set ``"models": "dkt,akt,sakt"`` (or any pykt model name) inside the JSON
config's ``training`` section.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import logging
import math
import random
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import grad
from torch.nn.functional import binary_cross_entropy, one_hot
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset

from ...data.dataset import LIBKTDataset, scored_rubric_mask
from ._qmatrix import resolve_qmatrix

logger = logging.getLogger(__name__)

# =====================================================================
# 1.  Model registry — names, defaults, helpers
# =====================================================================

ALL_PYKT_MODELS = [
    "dkt",
    "dkvmn",
    "atkt",
    "gkt",
    "sakt",
    "saint",
    "akt",
    "skvmn",
    "deep_irt",
    "iekt",
    "qikt",
    "ukt",
    "hcgkt",
    "robustkt",
    "dkt+",
    "dkt_forget",
    "kqn",
    "hawkes",
    "lpkt",
    "atdkt",
    "simplekt",
    "datakt",
    "qdkt",
    "dimkt",
    "sparsekt",
    "rkt",
    "folibikt",
    "dtransformer",
    "stablekt",
    "extrakt",
    "rekt",
    "cskt",
    "lefokt_akt",
    "mockt",
    "fa_kt",
]

UNSUPPORTED_MODELS = {"promptkt", "unikt", "saint++"}
QUE_TYPE_MODELS = {"iekt", "qikt", "qdkt"}
FORGET_MODELS = {"dkt_forget", "datakt", "fa_kt"}

MODEL_DEFAULTS: dict[str, dict[str, Any]] = {
    "dkt": {"learning_rate": 1e-3, "emb_size": 64, "dropout": 0.1},
    "dkt+": {
        "learning_rate": 1e-3,
        "emb_size": 64,
        "lambda_r": 0.2,
        "lambda_w1": 1.0,
        "lambda_w2": 10.0,
        "dropout": 0.1,
    },
    "dkvmn": {"learning_rate": 1e-3, "dim_s": 64, "size_m": 32, "dropout": 0.2},
    "deep_irt": {"learning_rate": 1e-3, "dim_s": 64, "size_m": 32, "dropout": 0.2},
    "skvmn": {"learning_rate": 1e-3, "dim_s": 64, "size_m": 32, "dropout": 0.2},
    "sakt": {
        "learning_rate": 1e-3,
        "seq_len": None,
        "emb_size": 64,
        "num_attn_heads": 4,
        "dropout": 0.2,
        "num_en": 1,
    },
    "saint": {
        "learning_rate": 1e-3,
        "seq_len": None,
        "emb_size": 64,
        "num_attn_heads": 4,
        "dropout": 0.2,
        "n_blocks": 1,
    },
    "akt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "n_blocks": 1,
        "dropout": 0.1,
        "d_ff": 64,
        "num_attn_heads": 4,
    },
    "robustkt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "n_blocks": 1,
        "dropout": 0.1,
        "d_ff": 64,
        "num_attn_heads": 4,
        "ks": 5,
    },
    "atkt": {
        "learning_rate": 1e-3,
        "skill_dim": 64,
        "answer_dim": 64,
        "hidden_dim": 64,
        "attention_dim": 64,
        "epsilon": 10,
        "beta": 0.2,
        "dropout": 0.2,
    },
    "gkt": {
        "learning_rate": 1e-3,
        "hidden_dim": 32,
        "emb_size": 32,
        "graph_type": "dense",
        "dropout": 0.5,
    },
    "iekt": {
        "learning_rate": 1e-3,
        "emb_size": 64,
        "lamb": 40,
        "n_layer": 1,
        "cog_levels": 10,
        "acq_levels": 10,
        "dropout": 0.1,
        "gamma": 0.93,
    },
    "qikt": {
        "learning_rate": 1e-3,
        "emb_size": 64,
        "dropout": 0.1,
        "mlp_layer_num": 1,
        "other_config": {
            "output_mode": "an",
            "loss_c_all_lambda": 0.0,
            "loss_q_all_lambda": 0.0,
            "loss_c_next_lambda": 0.0,
            "loss_q_next_lambda": 0.0,
        },
    },
    "qdkt": {"learning_rate": 1e-3, "emb_size": 64, "dropout": 0.1, "mlp_layer_num": 1},
    "ukt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "n_blocks": 1,
        "dropout": 0.1,
        "d_ff": 64,
        "num_attn_heads": 4,
        "final_fc_dim": 64,
        "final_fc_dim2": 64,
        "seq_len": None,
        "use_CL": 0,
        "use_uncertainty_aug": 1,
    },
    "hcgkt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "n_blocks": 1,
        "dropout": 0.1,
        "d_ff": 64,
        "num_attn_heads": 4,
        "final_fc_dim": 64,
        "final_fc_dim2": 64,
        "K": 1,
        "seq_len": None,
        "step_size": 1e-3,
        "step_m": 1,
        "grad_clip": 10,
        "mm": 0.999,
    },
    "kqn": {
        "learning_rate": 1e-3,
        "n_hidden": 64,
        "n_rnn_hidden": 64,
        "n_mlp_hidden": 64,
        "n_rnn_layers": 1,
        "dropout": 0.2,
    },
    "hawkes": {"learning_rate": 1e-4, "emb_size": 64, "time_log": 2},
    "lpkt": {
        "learning_rate": 3e-3,
        "d_a": 32,
        "d_e": 64,
        "d_k": 64,
        "dropout": 0.2,
        "gamma": 0.03,
    },
    "atdkt": {"learning_rate": 1e-3, "seq_len": None, "emb_size": 64, "dropout": 0.1},
    "simplekt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "d_ff": 64,
        "final_fc_dim": 64,
        "final_fc_dim2": 64,
        "num_attn_heads": 4,
        "n_blocks": 1,
        "dropout": 0.1,
        "seq_len": None,
    },
    "datakt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "d_ff": 64,
        "final_fc_dim": 64,
        "final_fc_dim2": 64,
        "num_attn_heads": 4,
        "n_blocks": 1,
        "dropout": 0.1,
        "seq_len": None,
    },
    "dimkt": {
        "learning_rate": 1e-3,
        "dropout": 0.2,
        "emb_size": 64,
        "batch_size": 32,
        "num_steps": None,
        "difficult_levels": 1,
    },
    "sparsekt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "d_ff": 64,
        "final_fc_dim": 64,
        "final_fc_dim2": 64,
        "num_attn_heads": 4,
        "n_blocks": 1,
        "dropout": 0.1,
        "seq_len": None,
    },
    "rkt": {
        "learning_rate": 1e-3,
        "embed_size": 64,
        "num_attn_layers": 1,
        "num_heads": 4,
        "batch_size": 32,
        "grad_clip": 10,
        "theta": 0,
        "seq_len": None,
        "drop_prob": 0.2,
        "time_span": 100000,
    },
    "folibikt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "d_ff": 64,
        "num_attn_heads": 4,
        "n_blocks": 1,
        "dropout": 0.1,
    },
    "dtransformer": {
        "learning_rate": 1e-3,
        "d_model": 64,
        "d_ff": 64,
        "num_attn_heads": 4,
        "n_blocks": 1,
        "n_know": 8,
        "lambda_cl": 0.1,
        "window": 1,
        "proj": True,
        "hard_neg": False,
        "dropout": 0.1,
    },
    "stablekt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "d_ff": 64,
        "num_attn_heads": 4,
        "n_blocks": 1,
        "dropout": 0.1,
        "seq_len": None,
    },
    "extrakt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "d_ff": 64,
        "num_attn_heads": 4,
        "n_blocks": 1,
        "dropout": 0.1,
    },
    "rekt": {"learning_rate": 1e-3, "d": 64, "dropout": 0.1},
    "cskt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "d_ff": 64,
        "final_fc_dim": 64,
        "final_fc_dim2": 64,
        "num_attn_heads": 4,
        "n_blocks": 1,
        "dropout": 0.1,
    },
    "lefokt_akt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "d_ff": 64,
        "num_attn_heads": 4,
        "n_blocks": 1,
        "dropout": 0.1,
    },
    "mockt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "d_ff": 64,
        "num_attn_heads": 4,
        "n_blocks": 1,
        "dropout": 0.1,
    },
    "fa_kt": {
        "learning_rate": 1e-4,
        "d_model": 64,
        "d_ff": 64,
        "final_fc_dim": 64,
        "final_fc_dim2": 64,
        "num_attn_heads": 4,
        "n_blocks": 1,
        "dropout": 0.1,
        "seq_len": None,
        "use_moe": False,
        "confidence_thresholds": "[0.8, 0.6, 0.4]",
    },
}

MODEL_EMB_TYPES = {
    "qikt": "iekt",
    "ukt": "stoc_qid",
    "fa_kt": "qidbandnomoe",
}

HCGKT_CONCEPT_FEATURE_DIM = 1024

_MODEL_NAME_ALIASES: dict[str, str] = {
    "deep-irt": "deep_irt",
    "deepirt": "deep_irt",
    "robust-kt": "robustkt",
    "dkt_plus": "dkt+",
    "lefokt-akt": "lefokt_akt",
    "lefokt": "lefokt_akt",
}


# ------------------------------------------------------------------
# Public helpers used by ``model/__init__.py``
# ------------------------------------------------------------------


def is_pykt_model_name(name: str) -> bool:
    """Return ``True`` when *name* resolves to a known pykt model."""
    key = name.strip().lower()
    if key in _MODEL_NAME_ALIASES:
        key = _MODEL_NAME_ALIASES[key]
    return key in MODEL_DEFAULTS


def normalize_pykt_model_name(name: str) -> str:
    """Return the canonical pykt model key used in :data:`MODEL_DEFAULTS`."""
    key = name.strip().lower()
    return _MODEL_NAME_ALIASES.get(key, key)


# =====================================================================
# 2.  Data export — LIBKT Dataset → flat interaction sequences
# =====================================================================


@dataclass(frozen=True)
class Interaction:
    question_idx: int
    concept_idx: int
    concept_indices: tuple[int, ...]
    response: int
    timestamp: int
    use_time: int
    rubric_key: str
    source_question_id: str
    rubric_index: int
    student_id: str
    time_step: int
    response_solution_index: int | None = None
    rubric_solution_index: int | None = None
    selected_rubric: bool = True
    is_testcase: bool = False


@dataclass
class SequenceRecord:
    split: str
    fold: int
    uid: str
    interactions: list[Interaction]
    time_step_length: int | None = None


@dataclass
class PyKTExport:
    output_dir: Path
    pykt_data_dir: Path
    dataset_name: str
    sequence_length: int
    train_records: list[SequenceRecord]
    valid_records: list[SequenceRecord]
    test_records: list[SequenceRecord]
    classic_num_concepts: int
    original_num_concepts: int
    num_questions: int
    max_concepts: int
    mappings: dict[str, Any]
    data_config: dict[str, Any]
    gap_stats: dict[str, int]

    @property
    def train_valid_records(self) -> list[SequenceRecord]:
        return [*self.train_records, *self.valid_records]


# ---- Split helpers ---------------------------------------------------

PREDEFINED_TRAIN_FILES = ("trainset.json", "train.json")
PREDEFINED_VALID_FILES = (
    "validset.json",
    "valset.json",
    "validation.json",
    "valid.json",
    "devset.json",
)
PREDEFINED_TEST_FILES = ("testset.json", "test.json")


def _load_split_ids(data_dir: Path, candidates: Iterable[str]) -> set[str] | None:
    for filename in candidates:
        path = data_dir / filename
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):
            return {str(sid) for sid in raw}
        if isinstance(raw, dict):
            for key in ("student_ids", "students", "ids"):
                values = raw.get(key)
                if isinstance(values, list):
                    return {str(sid) for sid in values}
        raise ValueError(f"Unsupported split file format: {path}")
    return None


def _split_student_indices(
    dataset,
    data_dir: Path | None,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    mock_run: bool = False,
    mock_fraction: float = 0.1,
) -> tuple[list[int], list[int], list[int], str]:
    train_ids = valid_ids = test_ids = None
    if data_dir is not None:
        train_ids = _load_split_ids(data_dir, PREDEFINED_TRAIN_FILES)
        valid_ids = _load_split_ids(data_dir, PREDEFINED_VALID_FILES)
        test_ids = _load_split_ids(data_dir, PREDEFINED_TEST_FILES)

    if train_ids is not None and valid_ids is not None and test_ids is not None:
        train_idx, valid_idx, test_idx = [], [], []
        for idx, student in enumerate(dataset.students):
            sid = str(student.student_id)
            if sid in train_ids:
                train_idx.append(idx)
            elif sid in valid_ids:
                valid_idx.append(idx)
            elif sid in test_ids:
                test_idx.append(idx)
        split_source = "predefined"
    else:
        if train_ratio < 0 or valid_ratio < 0 or test_ratio < 0:
            raise ValueError("Split ratios must be non-negative.")
        total = train_ratio + valid_ratio + test_ratio
        if total <= 0:
            raise ValueError("At least one split ratio must be positive.")
        indices = list(range(dataset.num_students))
        rng = random.Random(seed)
        rng.shuffle(indices)
        n = len(indices)
        train_end = int(n * train_ratio / total)
        valid_end = train_end + int(n * valid_ratio / total)
        train_idx = indices[:train_end]
        valid_idx = indices[train_end:valid_end]
        test_idx = indices[valid_end:]
        split_source = "random"

    if mock_run:
        train_idx = _subsample(train_idx, mock_fraction, seed)
        valid_idx = _subsample(valid_idx, mock_fraction, seed + 1)
        test_idx = _subsample(test_idx, mock_fraction, seed + 2)
        split_source += "_mock"

    return train_idx, valid_idx, test_idx, split_source


def _subsample(indices: list[int], fraction: float, seed: int) -> list[int]:
    if fraction <= 0 or fraction > 1:
        raise ValueError("mock_fraction must be in (0, 1].")
    if fraction == 1 or not indices:
        return list(indices)
    keep = max(1, int(len(indices) * fraction))
    rng = random.Random(seed)
    sampled = list(indices)
    rng.shuffle(sampled)
    return sorted(sampled[:keep])


# ---- Rubric / skill mappings -----------------------------------------


def _rubric_maps(questions):
    rubric_to_idx: dict[str, int] = {}
    idx_to_rubric: dict[int, dict[str, Any]] = {}
    idx = 0
    for question in questions:
        for local_idx, rubric in enumerate(question.rubrics):
            key = f"{question.id}__{local_idx}"
            rubric_to_idx[key] = idx
            idx_to_rubric[idx] = {
                "rubric_key": key,
                "question_id": question.id,
                "rubric_index": local_idx,
                "rubric_id": rubric.id,
                "rubric_description": rubric.description,
            }
            idx += 1
    return rubric_to_idx, idx_to_rubric


def _skill_map(dataset) -> dict[int, int]:
    skill_ids = sorted(int(skill.id) for skill in dataset.skills)
    return {skill_id: idx for idx, skill_id in enumerate(skill_ids)}


def _mapped_skill_graph(dataset, skill_to_idx: dict[int, int]) -> dict[str, list[int]]:
    graph: dict[str, list[int]] = {}
    for skill in dataset.skills:
        skill_id = int(skill.id)
        if skill_id not in skill_to_idx:
            continue
        prereqs = [
            skill_to_idx[int(prereq_id)]
            for prereq_id in skill.prerequisites
            if int(prereq_id) in skill_to_idx
        ]
        graph[str(skill_to_idx[skill_id])] = sorted(set(prereqs))
    return graph


def _skills_for_rubric(question, rubric_index: int) -> list[int]:
    rubric = question.rubrics[rubric_index]
    skills = rubric.skill_ids or question.skill_ids
    return sorted(int(skill) for skill in skills)


def _initial_composite_concept_map(
    questions,
    skill_to_idx: dict[int, int],
) -> dict[tuple[int, ...], int]:
    """Build stable concept IDs from the question/rubric schema."""
    composite_to_idx: dict[tuple[int, ...], int] = {}
    for question in questions:
        for rubric_index, _ in enumerate(question.rubrics):
            mapped_skills = tuple(
                skill_to_idx[skill_id]
                for skill_id in _skills_for_rubric(question, rubric_index)
                if skill_id in skill_to_idx
            )
            if not mapped_skills:
                mapped_skills = (0,)
            if mapped_skills not in composite_to_idx:
                composite_to_idx[mapped_skills] = len(composite_to_idx)
    return composite_to_idx


def _encoded_student_interactions(
    libkt_dataset: LIBKTDataset,
    student_index: int,
    q_by_id: dict[str, Any],
    idx_to_rubric: dict[int, dict[str, Any]],
    skill_to_idx: dict[int, int],
    composite_to_idx: dict[tuple[int, ...], int],
) -> list[Interaction]:
    """Build interactions from the exact tensors consumed by the DBN.

    This deliberately does not re-read schema responses.  Duplicate handling,
    truncation, sparse time indices, missing values, and semantic-solution
    filtering must first pass through :class:`LIBKTDataset`, which is the
    source used by DBN training and evaluation.
    """
    observations = libkt_dataset.observations[student_index]
    missing = libkt_dataset.masks[student_index]
    solution_indices = libkt_dataset.solution_indices[student_index]
    rubric_solution_indices = libkt_dataset.rubric_solution_indices
    scored = scored_rubric_mask(
        ~missing,
        solution_indices,
        rubric_solution_indices,
    )
    time_step_length = min(
        int(libkt_dataset.lengths[student_index]),
        int(observations.shape[0]),
    )
    student = libkt_dataset.dataset.students[student_index]

    interactions: list[Interaction] = []
    event_offset = 0
    for time_step in range(time_step_length):
        observed_indices = torch.nonzero(~missing[time_step], as_tuple=False).flatten()
        for global_rubric_index in observed_indices.tolist():
            rubric_metadata = idx_to_rubric[int(global_rubric_index)]
            question = q_by_id[str(rubric_metadata["question_id"])]
            rubric_index = int(rubric_metadata["rubric_index"])
            score = int(observations[time_step, global_rubric_index].item())
            if score not in (0, 1):
                raise ValueError(
                    "PyKT requires binary rubric scores, but the shared DBN "
                    f"tensor contains {score} for student={student.student_id}, "
                    f"time_step={time_step}, rubric={rubric_metadata['rubric_key']}."
                )

            mapped_skills = tuple(
                skill_to_idx[skill_id]
                for skill_id in _skills_for_rubric(question, rubric_index)
                if skill_id in skill_to_idx
            )
            if not mapped_skills:
                mapped_skills = (0,)
            if mapped_skills not in composite_to_idx:
                composite_to_idx[mapped_skills] = len(composite_to_idx)

            response_solution = int(
                solution_indices[time_step, global_rubric_index].item()
            )
            rubric_solution = int(rubric_solution_indices[global_rubric_index].item())
            interactions.append(
                Interaction(
                    question_idx=int(global_rubric_index),
                    concept_idx=composite_to_idx[mapped_skills],
                    concept_indices=mapped_skills,
                    response=score,
                    timestamp=int(time_step) * 1000 + event_offset,
                    use_time=0,
                    rubric_key=str(rubric_metadata["rubric_key"]),
                    source_question_id=str(question.id),
                    rubric_index=rubric_index,
                    student_id=str(student.student_id),
                    time_step=int(time_step),
                    response_solution_index=(
                        response_solution if response_solution >= 0 else None
                    ),
                    rubric_solution_index=(
                        rubric_solution if rubric_solution > 0 else None
                    ),
                    selected_rubric=bool(scored[time_step, global_rubric_index].item()),
                    is_testcase=bool(
                        libkt_dataset.rubric_is_testcase[global_rubric_index].item()
                    ),
                )
            )
            event_offset += 1
    return interactions


# ---- Gap / timing stats ----------------------------------------------


def _log2_gap(value: int) -> int:
    return max(0, round(math.log(max(value, 0) + 1, 2)))


def _gap_stats(records: list[SequenceRecord]) -> dict[str, int]:
    max_rgap = max_sgap = max_pcount = 0
    for record in records:
        last_by_concept: dict[int, int] = {}
        count_by_concept: dict[int, int] = {}
        prev_t: int | None = None
        for item in record.interactions:
            if not item.selected_rubric:
                continue
            concept = item.concept_idx
            if concept in last_by_concept:
                max_rgap = max(
                    max_rgap, _log2_gap(item.timestamp - last_by_concept[concept])
                )
            if prev_t is not None:
                max_sgap = max(max_sgap, _log2_gap(item.timestamp - prev_t))
            max_pcount = max(max_pcount, _log2_gap(count_by_concept.get(concept, 0)))
            last_by_concept[concept] = item.timestamp
            count_by_concept[concept] = count_by_concept.get(concept, 0) + 1
            prev_t = item.timestamp
    return {
        "num_rgap": max_rgap + 1,
        "num_sgap": max_sgap + 1,
        "num_pcount": max_pcount + 1,
    }


def _normalize_export_splits(
    split_indices: Any,
) -> tuple[list[int], list[int], list[int]]:
    """Return train/valid/test index lists from a partial split specification."""

    def normalize(indices: Any) -> list[int]:
        if indices is None:
            return []
        return [int(index) for index in indices]

    if isinstance(split_indices, dict):
        return (
            normalize(split_indices.get("train")),
            normalize(split_indices.get("valid")),
            normalize(split_indices.get("test")),
        )

    values = list(split_indices)
    if len(values) > 3:
        raise ValueError("split_indices must contain at most train, valid, and test.")
    values.extend([None] * (3 - len(values)))
    return normalize(values[0]), normalize(values[1]), normalize(values[2])


# ---- Export entry-point -----------------------------------------------


def _export_pykt_data(
    dataset,
    data_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    mock_run: bool = False,
    mock_fraction: float = 0.1,
    max_time_steps: int = -1,
    split_indices: Any | None = None,
    split_source: str | None = None,
    libkt_dataset: LIBKTDataset | None = None,
) -> PyKTExport:
    """Export the DBN tensor view as pykt sequence records.

    ``split_indices`` may provide any subset of ``train``, ``valid``, and
    ``test``. Missing splits are exported as empty record lists.  When a
    ``libkt_dataset`` is supplied (as it is by the shared pipeline), its
    encoded observations, masks, horizons, and rubric ordering are reused
    directly rather than reconstructed from the raw schema.
    """
    if output_dir is None:
        if data_dir is None:
            raise ValueError("output_dir is required to export pykt data.")
        output_dir = data_dir
        data_dir = None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pykt_data_dir = output_dir / "pykt_data"
    pykt_data_dir.mkdir(parents=True, exist_ok=True)

    if libkt_dataset is None:
        libkt_dataset = LIBKTDataset(
            dataset,
            max_time_steps=max_time_steps,
        )
    elif libkt_dataset.dataset is not dataset:
        raise ValueError(
            "libkt_dataset must wrap the same schema dataset being exported."
        )

    if split_indices is None:
        resolved_data_dir = Path(data_dir) if data_dir is not None else None
        train_idx, valid_idx, test_idx, resolved_split_source = _split_student_indices(
            dataset,
            data_dir=resolved_data_dir,
            train_ratio=train_ratio,
            valid_ratio=valid_ratio,
            test_ratio=test_ratio,
            seed=seed,
            mock_run=mock_run,
            mock_fraction=mock_fraction,
        )
    else:
        train_idx, valid_idx, test_idx = _normalize_export_splits(split_indices)
        resolved_split_source = split_source or "dataloader"

    rubric_to_idx, idx_to_rubric = _rubric_maps(dataset.questions)
    if rubric_to_idx != libkt_dataset.rubric_to_idx:
        raise ValueError("PyKT and DBN rubric index mappings do not match.")
    skill_to_idx = _skill_map(dataset)
    q_by_id = {str(q.id): q for q in dataset.questions}
    composite_to_idx = _initial_composite_concept_map(dataset.questions, skill_to_idx)
    rubric_concept_idx: dict[str, int] = {}
    for question in dataset.questions:
        for rubric_index, _ in enumerate(question.rubrics):
            rubric_key = f"{question.id}__{rubric_index}"
            mapped_skills = tuple(
                skill_to_idx[skill_id]
                for skill_id in _skills_for_rubric(question, rubric_index)
                if skill_id in skill_to_idx
            )
            if not mapped_skills:
                mapped_skills = (0,)
            rubric_concept_idx[str(rubric_to_idx[rubric_key])] = composite_to_idx[
                mapped_skills
            ]

    def make_record(split: str, fold: int, idx: int) -> SequenceRecord:
        student = dataset.students[idx]
        interactions = _encoded_student_interactions(
            libkt_dataset,
            idx,
            q_by_id,
            idx_to_rubric,
            skill_to_idx,
            composite_to_idx,
        )
        return SequenceRecord(
            split=split,
            fold=fold,
            uid=str(student.student_id),
            interactions=interactions,
            time_step_length=int(libkt_dataset.lengths[idx]),
        )

    train_records = [make_record("train", 0, idx) for idx in train_idx]
    valid_records = [make_record("valid", 1, idx) for idx in valid_idx]
    test_records = [make_record("test", -1, idx) for idx in test_idx]
    all_records = [*train_records, *valid_records, *test_records]
    max_len = max(
        (
            sum(item.selected_rubric for item in record.interactions)
            for record in all_records
        ),
        default=0,
    )
    sequence_length = max(2, max_len)

    max_concepts = max(
        (len(concept_indices) for concept_indices in composite_to_idx),
        default=1,
    )
    gaps = _gap_stats(all_records)
    data_config = {
        "dataset_name": dataset.name,
        "dpath": str(pykt_data_dir),
        "num_q": len(rubric_to_idx),
        "num_c": len(composite_to_idx),
        "num_students": dataset.num_students,
        "num_original_c": max(1, len(skill_to_idx)),
        "input_type": ["questions", "concepts"],
        "max_concepts": max_concepts,
        "num_at": 1,
        "num_it": gaps["num_sgap"],
        "min_seq_len": 2,
        "maxlen": sequence_length,
        "emb_path": "",
        "folds": [0, 1],
        **gaps,
    }

    mappings = {
        "dataset_name": dataset.name,
        "split_source": resolved_split_source,
        "sequence_length": sequence_length,
        "rubric_to_idx": rubric_to_idx,
        "idx_to_rubric": {str(k): v for k, v in idx_to_rubric.items()},
        "skill_to_idx": {str(k): v for k, v in skill_to_idx.items()},
        "composite_concept_to_idx": {
            "_".join(str(s) for s in key): value
            for key, value in composite_to_idx.items()
        },
        "idx_to_composite_concept": {
            str(value): list(key) for key, value in composite_to_idx.items()
        },
        "rubric_concept_idx": rubric_concept_idx,
        "skill_graph": _mapped_skill_graph(dataset, skill_to_idx),
        "student_id_to_index": {
            str(student.student_id): index
            for index, student in enumerate(dataset.students)
        },
        "splits": {
            "train": [dataset.students[idx].student_id for idx in train_idx],
            "valid": [dataset.students[idx].student_id for idx in valid_idx],
            "test": [dataset.students[idx].student_id for idx in test_idx],
        },
        "data_config": data_config,
    }

    return PyKTExport(
        output_dir=output_dir,
        pykt_data_dir=pykt_data_dir,
        dataset_name=dataset.name,
        sequence_length=sequence_length,
        train_records=train_records,
        valid_records=valid_records,
        test_records=test_records,
        classic_num_concepts=len(composite_to_idx),
        original_num_concepts=max(1, len(skill_to_idx)),
        num_questions=len(rubric_to_idx),
        max_concepts=max_concepts,
        mappings=mappings,
        data_config=data_config,
        gap_stats=gaps,
    )


# =====================================================================
# 3.  Torch Dataset for pykt-style batches
# =====================================================================


class BaselineSequenceDataset(TorchDataset):
    """In-memory tensor dataset matching pykt model input dictionaries."""

    def __init__(
        self,
        records: list[SequenceRecord],
        export: PyKTExport,
        quelevel: bool,
        concept_qmatrix: torch.Tensor | np.ndarray | None = None,
    ):
        self.records = records
        self.export = export
        self.quelevel = quelevel
        self.sequence_length = export.sequence_length
        self.max_concepts = export.max_concepts
        if torch.is_tensor(concept_qmatrix):
            concept_qmatrix = concept_qmatrix.detach().cpu().numpy()
        self.concept_qmatrix = (
            None
            if concept_qmatrix is None
            else np.asarray(concept_qmatrix, dtype=np.float32)
        )
        if (
            self.concept_qmatrix is not None
            and self.concept_qmatrix.shape[0] != export.num_questions
        ):
            raise ValueError(
                "Input qmatrix rows must match the exported rubric count; "
                f"got {self.concept_qmatrix.shape[0]} and {export.num_questions}."
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        # DBN's CodeWorkout likelihood uses only rubrics belonging to the
        # response's ground-truth solution. Apply that same shared mask before
        # building any PyKT model input so models whose internal loss ignores
        # ``smasks`` cannot learn from non-selected solution rubrics either.
        seq = [item for item in record.interactions if item.selected_rubric]
        length = len(seq)
        pad = self.sequence_length - length

        questions = [i.question_idx for i in seq] + [-1] * pad
        if self.concept_qmatrix is None:
            concepts = [i.concept_idx for i in seq]
        else:
            concepts = [
                int(np.argmax(self.concept_qmatrix[i.question_idx])) for i in seq
            ]
        concepts += [-1] * pad
        responses = [i.response for i in seq] + [-1] * pad
        timestamps = [i.timestamp for i in seq] + [-1] * pad
        usetimes = [i.use_time for i in seq] + [-1] * pad
        selectmasks = [1] * length + [-1] * pad
        itseqs = _interval_times(timestamps)
        rgaps, sgaps, pcounts = _gap_sequences(seq, self.sequence_length)
        rgaps = _clip_gap_values(
            rgaps,
            int(
                self.export.data_config.get(
                    "num_rgap",
                    self.export.gap_stats["num_rgap"],
                )
            ),
        )
        sgaps = _clip_gap_values(
            sgaps,
            int(
                self.export.data_config.get(
                    "num_sgap",
                    self.export.gap_stats["num_sgap"],
                )
            ),
        )
        pcounts = _clip_gap_values(
            pcounts,
            int(
                self.export.data_config.get(
                    "num_pcount",
                    self.export.gap_stats["num_pcount"],
                )
            ),
        )

        dcur: dict[str, Any] = {
            "qseqs": torch.tensor(questions[:-1], dtype=torch.long),
            "shft_qseqs": torch.tensor(questions[1:], dtype=torch.long),
            "rseqs": torch.tensor(responses[:-1], dtype=torch.float32),
            "shft_rseqs": torch.tensor(responses[1:], dtype=torch.float32),
            "tseqs": torch.tensor(timestamps[:-1], dtype=torch.long),
            "shft_tseqs": torch.tensor(timestamps[1:], dtype=torch.long),
            "utseqs": torch.tensor(usetimes[:-1], dtype=torch.long),
            "shft_utseqs": torch.tensor(usetimes[1:], dtype=torch.long),
            "itseqs": torch.tensor(itseqs[:-1], dtype=torch.long),
            "shft_itseqs": torch.tensor(itseqs[1:], dtype=torch.long),
            "masks": torch.tensor(
                [
                    q0 != -1 and q1 != -1
                    for q0, q1 in zip(questions[:-1], questions[1:])
                ],
                dtype=torch.bool,
            ),
            "smasks": torch.tensor(
                [mask != -1 for mask in selectmasks[1:]], dtype=torch.bool
            ),
            "sdseqs": torch.ones(self.sequence_length - 1, dtype=torch.long),
            "shft_sdseqs": torch.ones(self.sequence_length - 1, dtype=torch.long),
            "qdseqs": torch.ones(self.sequence_length - 1, dtype=torch.long),
            "shft_qdseqs": torch.ones(self.sequence_length - 1, dtype=torch.long),
            "sample_index": torch.tensor(index, dtype=torch.long),
            "ground_seq": torch.tensor([max(length, 0)], dtype=torch.float32),
        }
        if self.quelevel:
            concept_rows = [
                list(item.concept_indices)
                + [-1] * (self.max_concepts - len(item.concept_indices))
                for item in seq
            ]
            concept_rows.extend([[-1] * self.max_concepts for _ in range(pad)])
            concept_tensor = torch.tensor(concept_rows, dtype=torch.long)
            dcur["cseqs"] = concept_tensor[:-1]
            dcur["shft_cseqs"] = concept_tensor[1:]
        else:
            dcur["cseqs"] = torch.tensor(concepts[:-1], dtype=torch.long)
            dcur["shft_cseqs"] = torch.tensor(concepts[1:], dtype=torch.long)

        dgaps = {
            "rgaps": torch.tensor(rgaps[:-1], dtype=torch.long),
            "shft_rgaps": torch.tensor(rgaps[1:], dtype=torch.long),
            "sgaps": torch.tensor(sgaps[:-1], dtype=torch.long),
            "shft_sgaps": torch.tensor(sgaps[1:], dtype=torch.long),
            "pcounts": torch.tensor(pcounts[:-1], dtype=torch.long),
            "shft_pcounts": torch.tensor(pcounts[1:], dtype=torch.long),
        }
        _zero_pad_positions(dcur, dgaps)
        return {"dcur": dcur, "dgaps": dgaps}


def _interval_times(timestamps: list[int]) -> list[int]:
    out: list[int] = []
    prev: int | None = None
    for ts in timestamps:
        if ts == -1:
            out.append(-1)
        elif prev is None or prev == -1:
            out.append(0)
        else:
            out.append(_log2_gap(ts - prev))
        prev = ts
    return out


def _gap_sequences(
    seq: list[Interaction], sequence_length: int
) -> tuple[list[int], list[int], list[int]]:
    rgaps: list[int] = []
    sgaps: list[int] = []
    pcounts: list[int] = []
    last_by_concept: dict[int, int] = {}
    count_by_concept: dict[int, int] = {}
    prev_t: int | None = None
    for item in seq:
        concept = item.concept_idx
        rgaps.append(
            0
            if concept not in last_by_concept
            else _log2_gap(item.timestamp - last_by_concept[concept])
        )
        sgaps.append(0 if prev_t is None else _log2_gap(item.timestamp - prev_t))
        pcounts.append(_log2_gap(count_by_concept.get(concept, 0)))
        last_by_concept[concept] = item.timestamp
        count_by_concept[concept] = count_by_concept.get(concept, 0) + 1
        prev_t = item.timestamp

    pad = sequence_length - len(seq)
    return rgaps + [-1] * pad, sgaps + [-1] * pad, pcounts + [-1] * pad


def _clip_gap_values(values: list[int], num_values: int) -> list[int]:
    upper = max(0, int(num_values) - 1)
    return [min(value, upper) if value >= 0 else value for value in values]


def _zero_pad_positions(dcur: dict[str, Any], dgaps: dict[str, Any]) -> None:
    """Keep pykt's exported -1 padding out of embedding and one-hot lookups."""
    masks = dcur["masks"]
    smasks = dcur["smasks"]

    for key in ("qseqs", "rseqs", "tseqs", "utseqs", "itseqs", "sdseqs", "qdseqs"):
        dcur[key] = dcur[key].masked_fill(~masks, 0)
    for key in (
        "shft_qseqs",
        "shft_rseqs",
        "shft_tseqs",
        "shft_utseqs",
        "shft_itseqs",
        "shft_sdseqs",
        "shft_qdseqs",
    ):
        dcur[key] = dcur[key].masked_fill(~smasks, 0)

    if dcur["cseqs"].dim() == 1:
        dcur["cseqs"] = dcur["cseqs"].masked_fill(~masks, 0)
        dcur["shft_cseqs"] = dcur["shft_cseqs"].masked_fill(~smasks, 0)
    elif dcur["cseqs"].dim() == 2:
        dcur["cseqs"] = dcur["cseqs"].masked_fill(~masks.unsqueeze(-1), 0)
        dcur["shft_cseqs"] = dcur["shft_cseqs"].masked_fill(~smasks.unsqueeze(-1), 0)

    for key in ("rgaps", "sgaps", "pcounts"):
        dgaps[key] = dgaps[key].masked_fill(~masks, 0)
    for key in ("shft_rgaps", "shft_sgaps", "shft_pcounts"):
        dgaps[key] = dgaps[key].masked_fill(~smasks, 0)


# =====================================================================
# 4.  Model construction — pykt.models.init_model + HCGKT adapter
# =====================================================================


def _sequence_kind(model_name: str) -> str:
    return "quelevel" if model_name in QUE_TYPE_MODELS else "classic"


def _model_defaults(
    model_name: str, sequence_length: int
) -> tuple[dict[str, Any], str]:
    config = deepcopy(MODEL_DEFAULTS[model_name])
    for key, value in list(config.items()):
        if key in {"seq_len", "num_steps"} and value is None:
            config[key] = sequence_length
    emb_type = MODEL_EMB_TYPES.get(model_name, "qid")
    return config, emb_type


def _prepare_model_config(
    model_name: str,
    export: PyKTExport,
    overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str, float]:
    config, emb_type = _model_defaults(model_name, export.sequence_length)
    overrides = dict(overrides or {})
    if "emb_type" in overrides:
        emb_type = str(overrides.pop("emb_type"))
    config.update(overrides)
    learning_rate = float(config.pop("learning_rate", 1e-3))
    if model_name == "fa_kt" and importlib.util.find_spec("mamba_ssm") is None:
        config["use_moe"] = False
        if "onlymamba" in emb_type:
            emb_type = emb_type.replace("onlymamba", "nomoe")
        elif "nomoe" not in emb_type:
            emb_type = emb_type + "nomoe"
    return config, emb_type, learning_rate


def _model_data_config(
    model_name: str,
    export: PyKTExport,
    qmatrix: torch.Tensor | np.ndarray | None = None,
) -> dict[str, Any]:
    data_config = deepcopy(export.data_config)
    if model_name in {"lpkt", "hcgkt"}:
        if qmatrix is None:
            raise ValueError(f"{model_name} requires the input Q-matrix.")
        data_config["num_c"] = int(qmatrix.shape[1])
    elif _sequence_kind(model_name) == "quelevel":
        data_config["num_c"] = export.original_num_concepts
    else:
        data_config["num_c"] = export.classic_num_concepts
    data_config["maxlen"] = export.sequence_length
    return data_config


def _prepare_sidecar_files(
    model_name: str,
    data_config: dict[str, Any],
) -> None:
    if model_name == "gkt":
        n = max(1, int(data_config["num_c"]))
        graph = np.zeros((n, n), dtype=np.float32)
        if n > 1:
            graph[:] = 1.0 / (n - 1)
            np.fill_diagonal(graph, 0.0)
        np.savez(Path(data_config["dpath"]) / "gkt_graph_dense.npz", matrix=graph)


# ---- Q-dependent model initialization helpers -------------------------


def _input_qmatrix_array(
    qmatrix: torch.Tensor | np.ndarray | None,
    data_config: dict[str, Any],
) -> np.ndarray:
    """Return the wrapper's Q-matrix and validate it against pyKT dimensions."""
    if qmatrix is None:
        raise ValueError("This pyKT model requires the input Q-matrix.")
    if torch.is_tensor(qmatrix):
        matrix = qmatrix.detach().cpu().numpy()
    else:
        matrix = np.asarray(qmatrix)
    matrix = np.asarray(matrix, dtype=np.float32)
    expected_shape = (int(data_config["num_q"]), int(data_config["num_c"]))
    if matrix.shape != expected_shape:
        raise ValueError(
            f"Input qmatrix must have shape {expected_shape}, got {matrix.shape}."
        )
    return matrix


def _build_hcgkt_assets(
    qmatrix: np.ndarray,
    skill_graph: dict[int, list[int]],
) -> dict[str, np.ndarray]:
    num_concepts = int(qmatrix.shape[1])
    question_concept_map = _question_concept_map(qmatrix)
    concept_relation = _skill_relation(skill_graph, num_concepts)
    positive_matrix = _question_relation(qmatrix, concept_relation)
    concept_features = _skill_features(skill_graph, num_concepts)
    return {
        "positive_matrix": positive_matrix.astype(np.float32),
        "question_concept_map": question_concept_map.astype(np.int64),
        "concept_features": concept_features.astype(np.float32),
    }


def _question_concept_map(qmatrix: np.ndarray) -> np.ndarray:
    max_concepts = max(1, int((qmatrix > 0).sum(axis=1).max(initial=1)))
    concept_map = np.full((qmatrix.shape[0], max_concepts), -1, dtype=np.int64)
    for row_idx, row in enumerate(qmatrix):
        concepts = np.flatnonzero(row > 0)
        if concepts.size == 0:
            concepts = np.array([0], dtype=np.int64)
        concept_map[row_idx, : concepts.size] = concepts
    return concept_map


def _normalized_skill_graph(
    skill_graph: dict[int, list[int]],
    num_concepts: int,
) -> dict[int, set[int]]:
    return {
        int(skill): {
            int(prereq)
            for prereq in prereqs
            if 0 <= int(prereq) < num_concepts and int(prereq) != int(skill)
        }
        for skill, prereqs in skill_graph.items()
        if 0 <= int(skill) < num_concepts
    }


def _skill_relation(
    skill_graph: dict[int, list[int]],
    num_concepts: int,
) -> np.ndarray:
    graph = _normalized_skill_graph(skill_graph, num_concepts)
    relation = np.eye(num_concepts, dtype=np.float32)
    for skill, prereqs in graph.items():
        for prereq in prereqs:
            relation[skill, prereq] = 1.0
            relation[prereq, skill] = 1.0
    return relation


def _question_relation(qmatrix: np.ndarray, concept_relation: np.ndarray) -> np.ndarray:
    relation = qmatrix @ concept_relation @ qmatrix.T
    relation = (relation > 0).astype(np.float32)
    np.fill_diagonal(relation, 1.0)
    row_sums = relation.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return relation / row_sums


def _skill_features(
    skill_graph: dict[int, list[int]],
    num_concepts: int,
) -> np.ndarray:
    graph = _normalized_skill_graph(skill_graph, num_concepts)
    features = np.zeros((num_concepts, HCGKT_CONCEPT_FEATURE_DIM), dtype=np.float32)
    for skill in range(num_concepts):
        _set_feature(features, skill, skill, 1.0)
        for prereq in graph.get(skill, set()):
            _set_feature(features, skill, num_concepts + prereq, 1.0)
        for dependent, prereqs in graph.items():
            if skill in prereqs:
                _set_feature(
                    features,
                    skill,
                    2 * num_concepts + dependent,
                    1.0,
                )
    return features


def _set_feature(features: np.ndarray, row: int, raw_col: int, value: float) -> None:
    col = raw_col % HCGKT_CONCEPT_FEATURE_DIM
    features[row, col] = max(features[row, col], value)


# ---- Build pykt model instance ----------------------------------------


def _build_pykt_model(
    model_name: str,
    model_config: dict[str, Any],
    data_config: dict[str, Any],
    emb_type: str,
    qmatrix: torch.Tensor | np.ndarray | None = None,
    skill_graph: dict[int, list[int]] | None = None,
) -> nn.Module:
    if model_name == "lpkt":
        from pykt.models.lpkt import LPKT

        input_qmatrix = _input_qmatrix_array(qmatrix, data_config)
        # Upstream LPKT adds one to ``n_question`` when allocating its skill
        # state. Account for that internal offset instead of padding/rebuilding
        # the caller's Q-matrix.
        model = LPKT(
            data_config["num_at"],
            data_config["num_it"],
            data_config["num_q"],
            data_config["num_c"] - 1,
            **model_config,
            q_matrix=torch.from_numpy(input_qmatrix.copy()),
            emb_type=emb_type,
            emb_path=data_config["emb_path"],
        )
        # LPKT stores q_matrix as a plain tensor. Register it so the supplied
        # matrix follows the model when the trainer changes devices.
        q_matrix = model.q_matrix
        del model.q_matrix
        model.register_buffer("q_matrix", q_matrix)
        return model

    if model_name == "hcgkt":
        try:
            from .hcgkt_adapter import SafeHCGKT
        except ModuleNotFoundError as exc:
            if exc.name != "pykt.models.hcgkt":
                raise
            raise ImportError(
                "HCGKT requires a pyKT distribution providing pykt.models.hcgkt. "
                "Choose a model supplied by your installed pyKT distribution "
                "or install a compatible implementation."
            ) from exc

        input_qmatrix = _input_qmatrix_array(qmatrix, data_config)
        return SafeHCGKT(
            data_config["num_c"],
            data_config["num_q"],
            **model_config,
            emb_type=emb_type,
            emb_path=data_config["emb_path"],
            hcgkt_assets=_build_hcgkt_assets(
                input_qmatrix,
                skill_graph or {},
            ),
        )

    from pykt.models import init_model

    model = init_model(model_name, model_config, data_config, emb_type)
    if model is None:
        raise RuntimeError(
            f"The installed pyKT distribution does not provide {model_name!r}. "
            "Choose an available model or install a compatible implementation."
        )
    return model


# =====================================================================
# 5.  Training and evaluation loop
# =====================================================================


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_loader(
    records: list[SequenceRecord],
    export: PyKTExport,
    model_name: str,
    *,
    batch_size: int,
    shuffle: bool,
    qmatrix: torch.Tensor | np.ndarray | None = None,
) -> DataLoader:
    dataset = BaselineSequenceDataset(
        records,
        export,
        quelevel=_sequence_kind(model_name) == "quelevel",
        concept_qmatrix=qmatrix if model_name == "hcgkt" else None,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and len(dataset) > 0,
        num_workers=0,
    )


def _move_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_move_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(v, device) for v in value)
    return value


def _state_dict_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _set_torch_mode(model: nn.Module, training: bool) -> nn.Module:
    """Set nn.Module mode without calling pykt models' overloaded train API."""
    nn.Module.train(model, training)
    return model


# ---- Model-specific forward dispatch ---------------------------------


def _forward_result(
    model: nn.Module,
    model_name: str,
    dcur: dict[str, torch.Tensor],
    dgaps: dict[str, torch.Tensor],
    *,
    rel: np.ndarray | None,
    train: bool,
) -> dict[str, Any]:
    q, c, r, t = dcur["qseqs"], dcur["cseqs"], dcur["rseqs"], dcur["tseqs"]
    qshft = dcur["shft_qseqs"]
    cshft = dcur["shft_cseqs"]
    rshft = dcur["shft_rseqs"]
    tshft = dcur["shft_tseqs"]
    cq = torch.cat((q[:, 0:1], qshft), dim=1)
    cc = torch.cat((c[:, 0:1], cshft), dim=1)
    cr = torch.cat((r[:, 0:1], rshft), dim=1)
    out: dict[str, Any] = {"preloss": []}

    if model_name == "dkt":
        y = model(c.long(), r.long())
        out["pred"] = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
    elif model_name == "dkt+":
        y = model(c.long(), r.long())
        out["pred"] = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
        out["curr_pred"] = (y * one_hot(c.long(), model.num_c)).sum(-1)
        out["all_pred"] = y
    elif model_name == "dkt_forget":
        y = model(c.long(), r.long(), dgaps)
        out["pred"] = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
    elif model_name in {"dkvmn", "deep_irt", "skvmn"}:
        out["pred"] = model(cc.long(), cr.long())[:, 1:]
    elif model_name in {"kqn", "sakt"}:
        out["pred"] = model(c.long(), r.long(), cshft.long())
    elif model_name == "saint":
        out["pred"] = model(cq.long(), cc.long(), r.long())[:, 1:]
    elif model_name in {"akt", "extrakt", "folibikt", "robustkt", "lefokt_akt"}:
        y, reg_loss = model(cc.long(), cr.long(), cq.long())
        out["pred"] = y[:, 1:]
        out["preloss"].append(reg_loss)
    elif model_name == "mockt":
        y, reg_loss = model(dcur["ground_seq"].long(), cc.long(), cr.long(), cq.long())
        out["pred"] = y[:, 1:]
        out["preloss"].append(reg_loss)
    elif model_name in {"simplekt", "stablekt", "sparsekt", "cskt"}:
        y = model(dcur, train=train) if train else model(dcur)
        if isinstance(y, tuple):
            y, *aux = y
            out["aux"] = aux
        out["pred"] = y[:, 1:]
    elif model_name == "ukt":
        y = model(dcur, train=train) if train else model(dcur)
        if isinstance(y, tuple):
            if train and getattr(model, "use_CL", 0) != 0 and len(y) >= 5:
                pred, sim, *aux = y
                out["preloss"].append(getattr(model, "cl_weight", 1.0) * sim)
                out["aux"] = aux
                y = pred
            else:
                y, *aux = y
                out["aux"] = aux
        out["pred"] = y[:, 1:]
    elif model_name == "hcgkt":
        perb = _hcgkt_perturbation(model) if train else None
        y = model(dcur, train=train, perb=perb)
        if isinstance(y, tuple):
            y, *aux = y
            out["aux"] = aux
            if train:
                out["preloss"].extend(v for v in aux if torch.is_tensor(v))
        out["pred"] = y[:, 1:]
    elif model_name == "rekt":
        out["pred"] = model(dcur, train=train) if train else model(dcur)
    elif model_name == "atdkt":
        y = model(dcur, train=train) if train else model(dcur)
        if isinstance(y, tuple):
            y, *aux = y
            out["aux"] = aux
        if (
            getattr(model, "emb_type", "").find("bkt") == -1
            and getattr(model, "emb_type", "").find("addcshft") == -1
        ):
            y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
        out["pred"] = y
    elif model_name in {"datakt", "fa_kt"}:
        y = model(dcur, dgaps, train=train) if train else model(dcur, dgaps)
        if isinstance(y, tuple):
            y, *aux = y
            out["aux"] = aux
        out["pred"] = y[:, 1:]
    elif model_name == "dtransformer":
        if train:
            if getattr(model, "emb_type", "") == "qid_cl":
                y, loss = model.get_cl_loss(cc.long(), cr.long(), cq.long())
            else:
                y, loss = model.get_loss(cc.long(), cr.long(), cq.long())
            out["pred"] = y[:, 1:]
            out["preloss"].append(loss)
        else:
            logits, *_ = model.predict(cc.long(), cr.long(), cq.long())
            out["pred"] = torch.sigmoid(logits)[:, 1:]
    elif model_name == "gkt":
        out["pred"] = model(cc.long(), cr.long())
    elif model_name == "lpkt":
        cit = torch.cat((dcur["itseqs"][:, 0:1], dcur["shft_itseqs"]), dim=1)
        out["pred"] = model(cq.long(), cr.long(), cit.long())[:, 1:]
    elif model_name == "hawkes":
        ct = torch.cat((t[:, 0:1], tshft), dim=1)
        out["pred"] = model(cc.long(), cq.long(), ct.long(), cr.long())[:, 1:]
    elif model_name == "rkt":
        if rel is None:
            raise ValueError("RKT requires a relation matrix.")
        y, _ = model(dcur, rel, train=train)
        out["pred"] = y[:, 1:]
    elif model_name == "dimkt":
        out["pred"] = model(
            q.long(),
            c.long(),
            dcur["sdseqs"].long(),
            dcur["qdseqs"].long(),
            r.long(),
            qshft.long(),
            cshft.long(),
            dcur["shft_sdseqs"].long(),
            dcur["shft_qdseqs"].long(),
        )
    else:
        raise NotImplementedError(f"No runner branch implemented for {model_name}.")
    return out


def _predict(
    model: nn.Module,
    model_name: str,
    dcur: dict[str, torch.Tensor],
    dgaps: dict[str, torch.Tensor],
    *,
    rel: np.ndarray | None,
) -> torch.Tensor:
    if model_name in QUE_TYPE_MODELS:
        return model.predict_one_step(dcur)
    if model_name in {"atkt", "atktfix"}:
        c, r = dcur["cseqs"], dcur["rseqs"]
        cshft = dcur["shft_cseqs"]
        y, _ = model(c.long(), r.long())
        return (y * one_hot(cshft.long(), model.num_c)).sum(-1)
    return _forward_result(model, model_name, dcur, dgaps, rel=rel, train=False)["pred"]


# ---- Loss functions ---------------------------------------------------


def _safe_bce(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.numel() == 0:
        return pred.sum() * 0.0
    return binary_cross_entropy(pred.double(), target.double())


def _training_loss(
    model: nn.Module,
    model_name: str,
    dcur: dict[str, torch.Tensor],
    dgaps: dict[str, torch.Tensor],
    rel: np.ndarray | None,
) -> torch.Tensor:
    if model_name in QUE_TYPE_MODELS:
        _, loss = model.train_one_step(dcur)
        return loss
    if model_name in {"atkt", "atktfix"}:
        return _atkt_loss(model, dcur)
    result = _forward_result(model, model_name, dcur, dgaps, rel=rel, train=True)
    return _loss_from_result(model, model_name, dcur, result)


def _loss_from_result(
    model: nn.Module,
    model_name: str,
    dcur: dict[str, torch.Tensor],
    result: dict[str, Any],
) -> torch.Tensor:
    pred = result["pred"]
    r = dcur["rseqs"]
    rshft = dcur["shft_rseqs"]
    sm = dcur["smasks"].bool()

    if model_name == "dkt+":
        y_next = torch.masked_select(pred, sm)
        y_curr = torch.masked_select(result["curr_pred"], sm)
        r_next = torch.masked_select(rshft, sm)
        r_curr = torch.masked_select(r, sm)
        loss = _safe_bce(y_next, r_next) + model.lambda_r * _safe_bce(y_curr, r_curr)
        y_all = result["all_pred"]
        if y_all.size(1) > 1 and sm[:, 1:].any():
            loss_w1 = (
                torch.masked_select(
                    torch.norm(y_all[:, 1:] - y_all[:, :-1], p=1, dim=-1), sm[:, 1:]
                ).mean()
                / model.num_c
            )
            loss_w2 = (
                torch.masked_select(
                    torch.norm(y_all[:, 1:] - y_all[:, :-1], p=2, dim=-1) ** 2,
                    sm[:, 1:],
                ).mean()
                / model.num_c
            )
            loss = loss + model.lambda_w1 * loss_w1 + model.lambda_w2 * loss_w2
        return loss

    selected_pred = torch.masked_select(pred, sm)
    selected_target = torch.masked_select(rshft, sm)
    loss = _safe_bce(selected_pred, selected_target)
    for preloss in result.get("preloss", []):
        if torch.is_tensor(preloss):
            loss = loss + preloss
        else:
            loss = loss + torch.tensor(float(preloss), device=loss.device)
    return loss


def _atkt_loss(model: nn.Module, dcur: dict[str, torch.Tensor]) -> torch.Tensor:
    from pykt.models.atkt import _l2_normalize_adv

    c = dcur["cseqs"]
    r = dcur["rseqs"]
    cshft = dcur["shft_cseqs"]
    rshft = dcur["shft_rseqs"]
    sm = dcur["smasks"].bool()

    y, features = model(c.long(), r.long())
    pred = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
    loss = _safe_bce(torch.masked_select(pred, sm), torch.masked_select(rshft, sm))
    features_grad = grad(loss, features, retain_graph=True)[0]
    perturb = model.epsilon * _l2_normalize_adv(features_grad.detach()).to(c.device)
    adv_pred, _ = model(c.long(), r.long(), perturb)
    adv_pred = (adv_pred * one_hot(cshft.long(), model.num_c)).sum(-1)
    adv_loss = _safe_bce(
        torch.masked_select(adv_pred, sm), torch.masked_select(rshft, sm)
    )
    return loss + model.beta * adv_loss


# ---- HCGKT helpers ----------------------------------------------------


def _hcgkt_perturbation(model: nn.Module) -> torch.Tensor | None:
    step_size = getattr(model, "step_size", None)
    sfm_cl = getattr(model, "sfm_cl", None)
    pro_embed = getattr(sfm_cl, "pro_embed", None)
    if step_size is None or float(step_size) <= 0 or pro_embed is None:
        return None
    perturb = torch.empty_like(pro_embed).uniform_(-float(step_size), float(step_size))
    perturb.requires_grad_()
    return perturb


def _update_hcgkt_target_network(model: nn.Module) -> None:
    mm = getattr(model, "mm", None)
    sfm_cl = getattr(model, "sfm_cl", None)
    gcl = getattr(sfm_cl, "gcl", None)
    if mm is None or gcl is None or not hasattr(gcl, "update_target_network"):
        return
    gcl.update_target_network(float(mm))


# ---- RKT relation matrix ----------------------------------------------


def _build_rkt_relation(export: PyKTExport) -> np.ndarray:
    n = max(1, export.num_questions)
    rel = np.eye(n, dtype=np.float32)
    for record in [*export.train_records, *export.valid_records]:
        qids = [
            item.question_idx for item in record.interactions if item.selected_rubric
        ]
        for left, right in zip(qids, qids[1:]):
            rel[left, right] += 1.0
            rel[right, left] += 1.0
    max_value = float(rel.max())
    if max_value > 0:
        rel /= max_value
    return rel


# ---- Time-step evaluation protocol -----------------------------------


def _evaluate_time_steps(
    model: nn.Module,
    loader: DataLoader,
    records: list[SequenceRecord],
    model_name: str,
    *,
    device: torch.device,
    rel: np.ndarray | None,
    include_solution_candidates: bool = False,
    include_testcase_scores: bool = False,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate with the same time-step protocol used by LIBKT.

    Conditions on scored observations before time ``t`` and predicts exactly
    the rubric cells selected by the shared DBN evaluation mask at time ``t``.
    A neutral prediction is emitted for cold-start targets so those ground-
    truth cells are not silently dropped from the metrics.

    When ``include_solution_candidates`` is true, probabilities are also
    emitted for the non-selected semantic-solution rubrics at each question.
    These additional targets never enter the history or rubric metrics; they
    are used by :class:`PyKTEvaluator` to infer a solution choice.
    """
    from libkt.evaluation.metrics import compute_metrics, compute_testcase_metrics

    if model_name in {"dkt", "dkt+"}:
        return _evaluate_dense_concept_time_steps(
            model,
            records,
            device=device,
            include_solution_candidates=include_solution_candidates,
            include_testcase_scores=include_testcase_scores,
        )

    export = loader.dataset.export
    quelevel = _sequence_kind(model_name) == "quelevel"
    y_true: list[float] = []
    y_score: list[float] = []
    testcase_true: list[float] = []
    testcase_score: list[float] = []
    rows: list[dict[str, Any]] = []
    target_records: list[SequenceRecord] = []
    target_specs: list[tuple[SequenceRecord, Any, int]] = []

    for record in records:
        history: list[Any] = []
        by_time: dict[int, list[Any]] = {}
        for item in record.interactions:
            by_time.setdefault(item.time_step, []).append(item)

        for time_step in sorted(by_time):
            interactions_at_time = by_time[time_step]
            selected_targets = [
                item for item in interactions_at_time if item.selected_rubric
            ]
            targets = _time_step_prediction_targets(
                interactions_at_time,
                include_solution_candidates=include_solution_candidates,
            )
            if time_step > 0 and not history:
                for target in targets:
                    pred = 0.5
                    if target.selected_rubric:
                        destination = (
                            (testcase_true, testcase_score)
                            if include_testcase_scores and target.is_testcase
                            else (y_true, y_score)
                        )
                        destination[0].append(float(target.response))
                        destination[1].append(pred)
                    rows.append(_row_for_prediction(record, target, pred))
            elif time_step > 0:
                for target in targets:
                    # BaselineSequenceDataset keeps only selected rubrics. Mark
                    # this one candidate as selected in the temporary record so
                    # it can be queried without changing the actual history.
                    query_target = (
                        target
                        if target.selected_rubric
                        else replace(target, selected_rubric=True)
                    )
                    interactions = [*history, query_target]
                    if len(interactions) > export.sequence_length:
                        interactions = interactions[-export.sequence_length :]
                    target_pos = len(interactions) - 2
                    target_records.append(
                        SequenceRecord(
                            split=record.split,
                            fold=record.fold,
                            uid=record.uid,
                            interactions=interactions,
                        )
                    )
                    target_specs.append((record, target, target_pos))
            history.extend(selected_targets)

    if target_records:
        target_loader = DataLoader(
            BaselineSequenceDataset(
                target_records,
                export,
                quelevel=quelevel,
                # HCGKT trains on the Q-matrix-derived concept for each
                # rubric.  Preserve that mapping for the temporary
                # autoregressive records built during validation/evaluation;
                # otherwise their composite concept IDs can exceed HCGKT's
                # concept embedding size.
                concept_qmatrix=loader.dataset.concept_qmatrix,
            ),
            batch_size=loader.batch_size or 64,
            shuffle=False,
            num_workers=0,
        )

        with torch.no_grad():
            for batch in target_loader:
                batch = _move_to_device(batch, device)
                dcur = batch["dcur"]
                preds = _predict(model, model_name, dcur, batch["dgaps"], rel=rel)
                preds = torch.clamp(preds.float(), 1e-7, 1 - 1e-7)
                sample_indices = dcur["sample_index"].detach().cpu().tolist()

                for batch_row, sample_index in enumerate(sample_indices):
                    record, target, target_pos = target_specs[int(sample_index)]
                    pred = _select_prediction(preds, batch_row, target_pos)
                    if target.selected_rubric:
                        destination = (
                            (testcase_true, testcase_score)
                            if include_testcase_scores and target.is_testcase
                            else (y_true, y_score)
                        )
                        destination[0].append(float(target.response))
                        destination[1].append(pred)
                    rows.append(_row_for_prediction(record, target, pred))

    metrics = compute_metrics(torch.tensor(y_true), torch.tensor(y_score))
    if include_testcase_scores:
        metrics.update(
            compute_testcase_metrics(
                torch.tensor(testcase_true),
                torch.tensor(testcase_score),
            )
        )
    metrics = {k: float(v) for k, v in metrics.items()}
    return metrics, rows


def _evaluate_dense_concept_time_steps(
    model: nn.Module,
    records: list[SequenceRecord],
    *,
    device: torch.device,
    include_solution_candidates: bool = False,
    include_testcase_scores: bool = False,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Fast time-step evaluation for DKT/DKT+ (all-concept output)."""
    from libkt.evaluation.metrics import compute_metrics, compute_testcase_metrics

    y_true: list[float] = []
    y_score: list[float] = []
    testcase_true: list[float] = []
    testcase_score: list[float] = []
    rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for record in records:
            history: list[Any] = []
            by_time: dict[int, list[Any]] = {}
            for item in record.interactions:
                by_time.setdefault(item.time_step, []).append(item)

            for time_step in sorted(by_time):
                interactions_at_time = by_time[time_step]
                selected_targets = [
                    item for item in interactions_at_time if item.selected_rubric
                ]
                targets = _time_step_prediction_targets(
                    interactions_at_time,
                    include_solution_candidates=include_solution_candidates,
                )
                if time_step > 0 and not history:
                    for target in targets:
                        pred = 0.5
                        if target.selected_rubric:
                            destination = (
                                (testcase_true, testcase_score)
                                if include_testcase_scores and target.is_testcase
                                else (y_true, y_score)
                            )
                            destination[0].append(float(target.response))
                            destination[1].append(pred)
                        rows.append(_row_for_prediction(record, target, pred))
                elif time_step > 0:
                    concepts = torch.tensor(
                        [[item.concept_idx for item in history]],
                        dtype=torch.long,
                        device=device,
                    )
                    responses = torch.tensor(
                        [[item.response for item in history]],
                        dtype=torch.long,
                        device=device,
                    )
                    preds = torch.clamp(
                        model(concepts, responses)[0, -1].float(),
                        1e-7,
                        1 - 1e-7,
                    )
                    for target in targets:
                        pred = float(preds[target.concept_idx].detach().cpu())
                        if target.selected_rubric:
                            destination = (
                                (testcase_true, testcase_score)
                                if include_testcase_scores and target.is_testcase
                                else (y_true, y_score)
                            )
                            destination[0].append(float(target.response))
                            destination[1].append(pred)
                        rows.append(_row_for_prediction(record, target, pred))
                history.extend(selected_targets)

    metrics = compute_metrics(torch.tensor(y_true), torch.tensor(y_score))
    if include_testcase_scores:
        metrics.update(
            compute_testcase_metrics(
                torch.tensor(testcase_true),
                torch.tensor(testcase_score),
            )
        )
    metrics = {k: float(v) for k, v in metrics.items()}
    return metrics, rows


def _time_step_prediction_targets(
    interactions: list[Any],
    *,
    include_solution_candidates: bool,
) -> list[Any]:
    """Return scored targets plus optional semantic-solution candidates."""
    if not include_solution_candidates:
        return [item for item in interactions if item.selected_rubric]
    return [
        item
        for item in interactions
        if item.selected_rubric
        or (
            item.rubric_solution_index is not None
            and item.rubric_solution_index > 0
            and item.response_solution_index is not None
            and item.response_solution_index > 0
        )
    ]


def _select_prediction(preds: torch.Tensor, batch_row: int, target_pos: int) -> float:
    if preds.dim() == 0:
        selected = preds
    elif preds.dim() == 1:
        selected = (
            preds[target_pos] if preds.shape[0] > target_pos else preds[batch_row]
        )
    elif preds.dim() == 2:
        selected = preds[batch_row, target_pos]
    elif preds.shape[-1] == 1:
        selected = preds.squeeze(-1)[batch_row, target_pos]
    else:
        raise ValueError(f"Unsupported prediction shape: {tuple(preds.shape)}")
    return float(selected.detach().cpu())


def _row_for_prediction(
    record: SequenceRecord, target: Any, pred: float
) -> dict[str, Any]:
    row = {
        "split": record.split,
        "uid": record.uid,
        "time_step": target.time_step,
        "source_question_id": target.source_question_id,
        "rubric_index": target.rubric_index,
        "rubric_key": target.rubric_key,
        "question_idx": target.question_idx,
        "concept_idx": target.concept_idx,
        "concept_indices": list(target.concept_indices),
        "true": int(target.response),
        "pred_prob": pred,
        "is_testcase": bool(target.is_testcase),
    }
    if target.rubric_solution_index is not None:
        row["solution_index"] = int(target.rubric_solution_index)
    if target.response_solution_index is not None:
        row["response_solution_index"] = int(target.response_solution_index)
    return row


# ---- I/O helpers -------------------------------------------------------


def _write_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(data), f, indent=2)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    return value


def _write_predictions(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    _write_json(output_dir / "predictions.json", {"predictions": rows})
    fieldnames = [
        "split",
        "uid",
        "time_step",
        "source_question_id",
        "rubric_index",
        "rubric_key",
        "question_idx",
        "concept_idx",
        "concept_indices",
        "true",
        "pred_prob",
    ]
    with open(output_dir / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["concept_indices"] = "_".join(
                str(v) for v in row["concept_indices"]
            )
            writer.writerow(csv_row)


# =====================================================================
# 6.  PyKTKnowledgeTracing — LIBKT DBN-API adapter
# =====================================================================


class PyKTKnowledgeTracing(nn.Module):
    """Adapter wrapping any pykt-library model behind the LIBKT DBN API.

    When integrated into the ``libkt.main`` pipeline, this adapter:

    1. Converts the LIBKT ``Dataset`` to flat rubric-level sequences.
    2. Stores the pykt inner model fitted by ``PyKTTrainer`` (since pykt models
       cannot be optimised via the DBN log-likelihood objective).
    3. Exposes ``forward()`` to return ``(log_likelihood, [p_emit], belief)``
       so the MLE trainer/evaluator can call it without changes.

    Parameters
    ----------
    model_name : str
        Canonical pykt model key (e.g. ``"dkt"``, ``"akt"``).
    sequence_length : int
        Maximum flattened interaction-sequence length.
    num_students, num_skills, num_rubrics :
        Standard LIBKT dimension arguments.
    qmatrix : torch.Tensor or None
        ``(num_rubrics, num_skills)`` Q-matrix. ``None`` uses uniform rows.
    skill_graph : dict
        ``{skill_id: [prereq_ids]}``.
    priors : dict
        LIBKT prior tensors (unused by pykt models but accepted for API
        compatibility).
    update_qmatrix : bool
        Ignored — retained for API compatibility.
    device : str or torch.device
        Target device string.
    """

    def __init__(
        self,
        model_name: str,
        sequence_length: int,
        num_students: int = 1,
        num_skills: int = 1,
        num_rubrics: int | None = None,
        qmatrix: list[list[float]] | torch.Tensor | None = None,
        skill_graph: dict[int, list[int]] | None = None,
        priors: dict[str, torch.Tensor] | None = None,
        update_qmatrix: bool = False,
        device: torch.device | str = "cpu",
        **extra_kwargs,
    ) -> None:
        super().__init__()
        self.model_name = normalize_pykt_model_name(model_name)
        self.sequence_length = sequence_length
        self.num_students = int(num_students)
        self.num_skills = int(num_skills)
        self.num_rubrics = int(num_rubrics or 1)
        self.num_c = 1  # Nominal; actual num_c set during training.
        self._device_str = str(device)

        # Retain the resolved input Q-matrix so every Q-dependent pyKT model
        # is initialized from the same matrix supplied to this wrapper.
        self.register_buffer(
            "_qmatrix",
            resolve_qmatrix(qmatrix, self.num_rubrics, self.num_skills),
            persistent=False,
        )
        self._skill_graph = skill_graph or {}

        # Populated by PyKTTrainer after training.
        self._inner_model: nn.Module | None = None
        self._export: PyKTExport | None = None
        self._rkt_relation: np.ndarray | None = None
        self._test_metrics: dict[str, float] | None = None
        self._predictions: list[dict[str, Any]] | None = None
        self._run_config: dict[str, Any] | None = None
        self._trained = False

        # Lightweight placeholder parameter so the module is non-empty
        # (avoids optimizer errors when the MLE trainer builds param groups).
        self._placeholder = nn.Parameter(torch.zeros(1), requires_grad=False)

    @property
    def qmatrix(self) -> torch.Tensor:
        """Return the resolved rubric-skill loading matrix."""
        return self._qmatrix

    # ------------------------------------------------------------------
    # LIBKT DBN API — forward
    # ------------------------------------------------------------------

    def forward(
        self,
        index: torch.Tensor,
        observations: torch.Tensor,
        mask: torch.Tensor,
        length: torch.Tensor,
        max_t: int | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """Return ``(log_likelihood, [emission_probs], final_belief)``.

        After ``PyKTTrainer`` fits the wrapped model, this method uses the
        cached test metrics to produce a synthetic log-likelihood
        consistent with the BCE performance achieved during training.

        If called *before* the trainer runs, the output is a zero-valued
        placeholder to keep the MLE trainer happy.
        """
        device = observations.device
        batch_size = observations.shape[0]
        num_rubrics = observations.shape[2] if observations.dim() == 3 else 1
        max_length = min(int(length.max().item()), observations.shape[1])
        if max_t is not None:
            max_length = min(max_t, max_length)

        if not self._trained or self._test_metrics is None:
            # Not yet trained — return placeholder values.
            total_ll = torch.tensor(0.0, device=device)
            p_emit = torch.full((batch_size, num_rubrics), 0.5, device=device)
            all_p_emit = [p_emit for _ in range(max_length)]
            belief = torch.full(
                (batch_size, max(1, self.num_skills)), 0.5, device=device
            )
            return total_ll, all_p_emit, belief

        # Produce a synthetic LL from cached metrics.
        log_loss = float(self._test_metrics.get("log_loss", 0.5))
        total_observed = 0
        for pos in range(max_length):
            total_observed += (
                int((~mask[:, pos]).any(dim=-1).sum().item())
                if mask.dim() == 3
                else batch_size
            )
        total_ll = torch.tensor(-log_loss * max(total_observed, 1), device=device)
        p_emit = torch.full((batch_size, num_rubrics), 0.5, device=device)
        all_p_emit = [p_emit for _ in range(max_length)]
        belief = torch.full((batch_size, max(1, self.num_skills)), 0.5, device=device)
        return total_ll, all_p_emit, belief

    # ------------------------------------------------------------------
    # Parameter accessors (API compatibility)
    # ------------------------------------------------------------------

    def get_emission_parameters(self) -> Iterator[nn.Parameter]:
        if self._inner_model is not None:
            yield from self._inner_model.parameters()
        else:
            yield self._placeholder

    def get_transition_parameters(
        self, index: torch.Tensor | list[int] | None = None
    ) -> Iterator[nn.Parameter]:
        # pykt models don't separate emission/transition parameters.
        return iter([])

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save_parameters(self, output_dir: str | Path) -> None:
        """Save pykt model parameters and metrics."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "model_name": self.model_name,
            "trained": self._trained,
        }
        if self._test_metrics is not None:
            payload["test_metrics"] = self._test_metrics
        if self._run_config is not None:
            payload["run_config"] = self._run_config
        _write_json(output_dir / "pykt_parameters.json", payload)

        if self._inner_model is not None:
            torch.save(
                _state_dict_to_cpu(self._inner_model),
                output_dir / "pykt_model_state.pt",
            )


__all__ = [
    "ALL_PYKT_MODELS",
    "PyKTKnowledgeTracing",
    "is_pykt_model_name",
    "normalize_pykt_model_name",
]
