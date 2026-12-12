"""
Tests for the Q-matrix constructor and prior builder.
"""

import json
import tempfile
from pathlib import Path
import hashlib

import torch
import pytest

from libkt.data.dataset import load_dataset
from libkt.data.schema import Dataset
from libkt.config import ExperimentConfig, QMatrixConfig
from libkt.prerequisites import QMatrixConstructor
from libkt.prior import PriorBuilder

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_DATA = {
    "skills": [
        {
            "id": 0,
            "name": "Recursion",
            "description": "Recursive programming",
            "prerequisites": [],
        },
        {
            "id": 1,
            "name": "Sorting",
            "description": "Sorting algorithms",
            "prerequisites": [0],
        },
    ],
    "questions": [
        {
            "id": "q_01",
            "content": "Factorial function",
            "skill_ids": [0],
            "rubrics": [
                {"id": "r_01_0", "description": "Base case", "skill_ids": [0]},
                {"id": "r_01_1", "description": "Recursive call", "skill_ids": [0]},
            ],
        },
        {
            "id": "q_02",
            "content": "Merge sort",
            "skill_ids": [1],
            "rubrics": [
                {"id": "r_02_0", "description": "Divide step", "skill_ids": [0, 1]},
            ],
        },
    ],
    "students": [
        {"student_id": "s1", "time_steps": []},
        {"student_id": "s2", "time_steps": []},
    ],
}


@pytest.fixture
def dataset_fixture():
    return Dataset.from_dict("example", SAMPLE_DATA)


@pytest.fixture
def config_fixture():
    return ExperimentConfig(exp_name="example")


def _dummy_embedding_fn(text: str) -> torch.Tensor:
    """Deterministic dummy embedding function for testing."""
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    torch.manual_seed(seed)
    return torch.randn(64)


# ---------------------------------------------------------------------------
# Q-matrix tests
# ---------------------------------------------------------------------------


class TestQMatrixConstructor:

    def test_predefined_json(self, dataset_fixture, config_fixture):
        """Load a predefined Q-matrix from a JSON file."""
        q_data = [[1.0, 0.0], [1.0, 0.0], [0.5, 1.0]]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(q_data, f)
            path = f.name

        cfg = QMatrixConfig(construction_method="predefined", predefined_path=path)
        constructor = QMatrixConstructor(
            cfg, config_fixture.construction_llm, dataset_fixture
        )
        q = constructor.construct()
        assert q.shape == (3, 2)
        assert q[0, 0].item() == 1.0

        Path(path).unlink()

    def test_predefined_json_filters_rows_for_removed_questions(self, config_fixture):
        """Drop original Q-matrix rows for questions filtered by load_dataset."""
        raw = json.loads(json.dumps(SAMPLE_DATA))
        raw["students"] = [
            {
                "student_id": "stu_001",
                "time_steps": [
                    {
                        "t": 0,
                        "responses": [
                            {
                                "question_id": "q_01",
                                "answer_text": "a",
                                "rubric_scores": [1, 1],
                            },
                            {
                                "question_id": "q_02",
                                "answer_text": "b",
                                "rubric_scores": [0],
                            },
                        ],
                    }
                ],
            },
            {
                "student_id": "stu_002",
                "time_steps": [
                    {
                        "t": 0,
                        "responses": [
                            {
                                "question_id": "q_01",
                                "answer_text": "c",
                                "rubric_scores": [0, 1],
                            },
                            {
                                "question_id": "q_02",
                                "answer_text": "d",
                                "rubric_scores": [0],
                            },
                        ],
                    }
                ],
            },
        ]
        q_data = [[1.0, 0.0], [0.75, 0.25], [0.0, 1.0]]

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "dataset.json"
            qmatrix_path = Path(tmpdir) / "qmatrix.json"
            dataset_path.write_text(json.dumps(raw), encoding="utf-8")
            qmatrix_path.write_text(json.dumps(q_data), encoding="utf-8")

            dataset = load_dataset("example", dataset_path, filter_uninformative=True)
            cfg = QMatrixConfig(
                construction_method="predefined", predefined_path=str(qmatrix_path)
            )
            constructor = QMatrixConstructor(
                cfg, config_fixture.construction_llm, dataset
            )

            q = constructor.construct()

        assert [question.id for question in dataset.questions] == ["q_01"]
        assert q.shape == (2, 2)
        assert torch.allclose(q, torch.tensor(q_data[:2]))

    def test_from_embeddings(self, dataset_fixture, config_fixture):
        """Construct Q-matrix from dummy embeddings."""
        cfg = QMatrixConfig(construction_method="embeddings", threshold=0.0)
        constructor = QMatrixConstructor(
            cfg, config_fixture.construction_llm, dataset_fixture
        )

        def embed(texts, device=None):
            return torch.stack([_dummy_embedding_fn(text) for text in texts]).to(device)

        q = constructor.build_from_embeddings(embed)
        assert q.shape == (3, 2)
        assert set(torch.unique(q).tolist()).issubset({0.0, 1.0})


# ---------------------------------------------------------------------------
# Prior builder tests
# ---------------------------------------------------------------------------


class TestPriorBuilder:

    def test_default_priors(self, dataset_fixture, config_fixture):
        builder = PriorBuilder(config_fixture, dataset_fixture)
        priors = builder.build()  # no embeddings → defaults
        assert "beta" in priors
        assert priors["beta"].shape == (dataset_fixture.num_students, 2)
        assert "eta" in priors
        assert "gamma" in priors

    def test_embedding_priors(self, dataset_fixture, config_fixture):
        builder = PriorBuilder(config_fixture, dataset_fixture)
        config_fixture.dbn.prior_construction_method = "embeddings"
        embeddings = torch.stack(
            [_dummy_embedding_fn(s.description) for s in dataset_fixture.skills]
        )
        priors = builder.build(skill_embeddings=embeddings)
        assert priors["beta"].shape == (2,)
        assert priors["eta"].shape == (2,)
        # Skill 1 has prerequisite [0], so gamma should have entry for skill 1
        assert 1 in priors["gamma"]
        assert priors["gamma"][1].shape == (1,)
