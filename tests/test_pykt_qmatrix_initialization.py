"""Tests that Q-dependent pyKT models use the wrapper's input Q-matrix."""

import numpy as np
import pytest
import torch

from libkt.data.schema import Dataset
from libkt.model.baselines.pykt import (
    PyKTKnowledgeTracing,
    _build_pykt_model,
    _evaluate_time_steps,
    _export_pykt_data,
    _make_loader,
    _model_data_config,
    _predict,
    _prepare_model_config,
)


def _dataset() -> Dataset:
    return Dataset.from_dict(
        "pykt_qmatrix",
        {
            "skills": [
                {"id": 0, "name": "A"},
                {"id": 1, "name": "B", "prerequisites": [0]},
            ],
            "questions": [
                {
                    "id": "q1",
                    "content": "Question",
                    # Deliberately different from the input Q-matrix below.
                    "skill_ids": [0],
                    "rubrics": [
                        {"id": "r1", "description": "First", "skill_ids": [0]},
                        {"id": "r2", "description": "Second", "skill_ids": [0]},
                        {"id": "r3", "description": "Third", "skill_ids": [0]},
                    ],
                }
            ],
            "students": [
                {
                    "student_id": "s1",
                    "time_steps": [
                        {
                            "t": 0,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "answer",
                                    "rubric_scores": [1, 0, 1],
                                }
                            ],
                        }
                    ],
                }
            ],
        },
    )


def test_lpkt_initialization_uses_wrapper_qmatrix(tmp_path) -> None:
    dataset = _dataset()
    input_qmatrix = torch.tensor(
        [
            [0.0, 1.0],
            [0.25, 0.75],
            [1.0, 0.0],
        ]
    )
    wrapper = PyKTKnowledgeTracing(
        model_name="dkt",
        sequence_length=3,
        num_students=1,
        num_skills=2,
        num_rubrics=3,
        qmatrix=input_qmatrix,
        skill_graph={1: [0]},
    )
    export = _export_pykt_data(
        dataset,
        output_dir=tmp_path,
        split_indices={"train": [0]},
    )

    lpkt_config = _model_data_config("lpkt", export, wrapper.qmatrix)
    assert lpkt_config["num_c"] == input_qmatrix.shape[1]
    lpkt_model_config, lpkt_emb_type, _ = _prepare_model_config("lpkt", export)
    lpkt = _build_pykt_model(
        "lpkt",
        lpkt_model_config,
        lpkt_config,
        lpkt_emb_type,
        qmatrix=wrapper.qmatrix,
        skill_graph=wrapper._skill_graph,
    )
    expected_lpkt = input_qmatrix.clone()
    expected_lpkt[expected_lpkt == 0] = lpkt_model_config["gamma"]
    torch.testing.assert_close(lpkt.q_matrix.cpu(), expected_lpkt)
    lpkt_batch = next(
        iter(
            _make_loader(
                export.train_records,
                export,
                "lpkt",
                batch_size=1,
                shuffle=False,
                qmatrix=wrapper.qmatrix,
            )
        )
    )
    lpkt_prediction = _predict(
        lpkt,
        "lpkt",
        lpkt_batch["dcur"],
        lpkt_batch["dgaps"],
        rel=None,
    )
    assert torch.isfinite(lpkt_prediction).all()


def test_hcgkt_initialization_uses_wrapper_qmatrix(tmp_path) -> None:
    pytest.importorskip(
        "pykt.models.hcgkt", reason="Installed pyKT does not provide HCGKT"
    )
    dataset = _dataset()
    input_qmatrix = torch.tensor(
        [
            [0.0, 1.0],
            [0.25, 0.75],
            [1.0, 0.0],
        ]
    )
    wrapper = PyKTKnowledgeTracing(
        model_name="dkt",
        sequence_length=3,
        num_students=1,
        num_skills=2,
        num_rubrics=3,
        qmatrix=input_qmatrix,
        skill_graph={1: [0]},
    )
    export = _export_pykt_data(
        dataset,
        output_dir=tmp_path,
        split_indices={"train": [0]},
    )

    hcgkt_config = _model_data_config("hcgkt", export, wrapper.qmatrix)
    concept_map = np.array([[1, -1], [0, 1], [0, -1]], dtype=np.int64)
    hcgkt_model_config, hcgkt_emb_type, _ = _prepare_model_config("hcgkt", export)
    hcgkt = _build_pykt_model(
        "hcgkt",
        hcgkt_model_config,
        hcgkt_config,
        hcgkt_emb_type,
        qmatrix=wrapper.qmatrix,
        skill_graph=wrapper._skill_graph,
    )
    assert hcgkt.n_question == input_qmatrix.shape[1]
    torch.testing.assert_close(
        hcgkt.sfm_cl.question_concept_map,
        torch.from_numpy(concept_map),
    )
    assert hcgkt.sfm_cl.concept_features.shape[0] == input_qmatrix.shape[1]
    assert not (tmp_path / "pykt_data" / "qmatrix.npz").exists()
    assert not (tmp_path / "pykt_data" / "hcgkt_dataset_graphs.npz").exists()

    batch = next(
        iter(
            _make_loader(
                export.train_records,
                export,
                "hcgkt",
                batch_size=1,
                shuffle=False,
                qmatrix=wrapper.qmatrix,
            )
        )
    )["dcur"]
    assert batch["cseqs"].tolist() == [[1, 1]]
    assert batch["shft_cseqs"].tolist() == [[1, 0]]


def test_hcgkt_time_step_evaluation_preserves_qmatrix_concept_mapping(
    tmp_path,
) -> None:
    dataset = Dataset.from_dict(
        "hcgkt_eval_mapping",
        {
            "skills": [
                {"id": 0, "name": "A"},
                {"id": 1, "name": "B"},
            ],
            "questions": [
                {
                    "id": "q1",
                    "content": "Question",
                    "skill_ids": [0, 1],
                    "rubrics": [
                        {"id": "r1", "description": "A", "skill_ids": [0]},
                        {"id": "r2", "description": "B", "skill_ids": [1]},
                        {
                            "id": "r3",
                            "description": "A and B",
                            "skill_ids": [0, 1],
                        },
                    ],
                }
            ],
            "students": [
                {
                    "student_id": "s1",
                    "time_steps": [
                        {
                            "t": 0,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "first",
                                    "rubric_scores": [1, 0, 1],
                                }
                            ],
                        },
                        {
                            "t": 1,
                            "responses": [
                                {
                                    "question_id": "q1",
                                    "answer_text": "second",
                                    "rubric_scores": [0, 1, 0],
                                }
                            ],
                        },
                    ],
                }
            ],
        },
    )
    qmatrix = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.5],
        ]
    )
    export = _export_pykt_data(
        dataset,
        output_dir=tmp_path,
        split_indices={"train": [0]},
    )
    assert export.classic_num_concepts == 3

    loader = _make_loader(
        export.train_records,
        export,
        "hcgkt",
        batch_size=1,
        shuffle=False,
        qmatrix=qmatrix,
    )

    class ConceptRangeHCGKT(torch.nn.Module):
        def forward(self, dcur, *, train=False, perb=None):
            del train, perb
            assert int(dcur["cseqs"].max()) < qmatrix.shape[1]
            assert int(dcur["shft_cseqs"].max()) < qmatrix.shape[1]
            return torch.full_like(dcur["rseqs"], 0.5)

    metrics, rows = _evaluate_time_steps(
        ConceptRangeHCGKT(),
        loader,
        export.train_records,
        "hcgkt",
        device=torch.device("cpu"),
        rel=None,
    )

    assert all(np.isfinite(value) for value in metrics.values())
    assert len(rows) == 3
