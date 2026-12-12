"""
Tests for data loading and schema parsing.
"""

import json
import logging

import tempfile
from pathlib import Path


import libkt.data.schema as schema_module
from libkt.data.schema import (
    Skill,
    Rubric,
    Question,
    Dataset,
)
from libkt.data.dataset import LIBKTDataset, load_dataset, build_dataloaders


def test_documented_dataset_json_matches_schema():
    documentation = schema_module.__doc__
    payload = json.loads(
        documentation[documentation.index("{") : documentation.rindex("}") + 1]
    )
    dataset = schema_module.Dataset.from_dict("docs", payload)
    assert dataset.num_students == 1
    assert dataset.num_questions == 1
    assert dataset.num_rubrics == 1


# ---------------------------------------------------------------------------
# Sample dataset as a dictionary
# ---------------------------------------------------------------------------

SAMPLE_DATA = {
    "skills": [
        {
            "id": 0,
            "name": "Recursion",
            "description": "Recursive algorithms",
            "prerequisites": [],
        },
        {
            "id": 1,
            "name": "Sorting",
            "description": "Sorting algorithms",
            "prerequisites": [],
        },
    ],
    "questions": [
        {
            "id": "q_01",
            "content": "Write a recursive factorial function.",
            "skill_ids": [0],
            "rubrics": [
                {"id": "r_01_0", "description": "Correct base case", "skill_ids": [0]},
                {
                    "id": "r_01_1",
                    "description": "Correct recursive call",
                    "skill_ids": [0],
                },
            ],
        },
        {
            "id": "q_02",
            "content": "Implement merge sort.",
            "skill_ids": [1],
            "rubrics": [
                {
                    "id": "r_02_0",
                    "description": "Correct divide step",
                    "skill_ids": [0, 1],
                },
            ],
        },
    ],
    "students": [
        {
            "student_id": "stu_001",
            "time_steps": [
                {
                    "t": 0,
                    "responses": [
                        {
                            "question_id": "q_01",
                            "answer_text": "def f(n): ...",
                            "rubric_scores": [1, 1],
                        },
                    ],
                },
                {
                    "t": 1,
                    "responses": [
                        {
                            "question_id": "q_02",
                            "answer_text": "def ms(a): ...",
                            "rubric_scores": [0],
                        },
                    ],
                },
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
                            "answer_text": "def f(n): ...",
                            "rubric_scores": [0, 1],
                        },
                    ],
                },
            ],
        },
    ],
}


def _dataset_with_n_students(name: str, n_students: int) -> Dataset:
    data = json.loads(json.dumps(SAMPLE_DATA))
    data["students"] = []

    for i in range(n_students):
        data["students"].append(
            {
                "student_id": f"stu_{i:03d}",
                "time_steps": [
                    {
                        "t": 0,
                        "responses": [
                            {
                                "question_id": "q_01",
                                "answer_text": f"answer_{i}",
                                "rubric_scores": [i % 2, 1],
                            }
                        ],
                    }
                ],
            }
        )

    return Dataset.from_dict(name, data)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSchema:
    """Tests for the data schema classes."""

    def test_skill_creation(self):
        s = Skill(id=0, name="Recursion", description="...", prerequisites=[1, 2])
        assert s.id == 0
        assert s.prerequisites == [1, 2]

    def test_rubric_defaults(self):
        r = Rubric(id="r1", description="test")
        assert r.max_score == 1.0
        assert r.rubric_type == "semantic"
        assert r.skill_ids == []
        assert r.solution_index is None

    def test_question_num_rubrics(self):
        q = Question(
            id="q1",
            content="test",
            rubrics=[
                Rubric(id="r1", description="a"),
                Rubric(id="r2", description="b"),
            ],
        )
        assert q.num_rubrics == 2

    def test_dataset_from_dict(self):
        ds = Dataset.from_dict("example", SAMPLE_DATA)
        assert ds.num_skills == 2
        assert ds.num_questions == 2
        assert ds.num_students == 2
        assert ds.question_by_id("q_01") is not None
        assert ds.question_by_id("nonexistent") is None
        assert ds.skill_by_id(0).name == "Recursion"


class TestDataset:
    """Tests for the PyTorch dataset wrapper."""

    def test_libkt_dataset(self):
        ds = Dataset.from_dict("example", SAMPLE_DATA)
        libkt = LIBKTDataset(ds, max_time_steps=5)
        assert len(libkt) == 2

        sample = libkt[0]
        assert "index" in sample
        assert "observations" in sample
        assert "mask" in sample
        assert "length" in sample
        assert sample["observations"].shape == (5, libkt.total_rubrics)
        assert sample["mask"].shape == (5, libkt.total_rubrics)

    def test_libkt_dataset_exposes_answer_metadata(self):
        ds = Dataset.from_dict("example", SAMPLE_DATA)
        libkt = LIBKTDataset(ds, max_time_steps=5)

        sample = libkt[0]

        assert [event["question_id"] for event in sample["metadata"][0]] == ["q_01"]
        assert [event["answer_text"] for event in sample["metadata"][0]] == [
            "def f(n): ..."
        ]
        event_t1 = sample["metadata"][1][0]
        assert event_t1["t"] == 1
        assert event_t1["question_id"] == "q_02"
        assert event_t1["answer_text"] == "def ms(a): ..."
        assert event_t1["rubric_scores"] == [0]

    def test_max_time_steps_minus_one_keeps_full_sequences(self):
        ds = Dataset.from_dict("example", SAMPLE_DATA)
        libkt = LIBKTDataset(ds, max_time_steps=-1)

        # Full horizon should match the longest student trajectory (t=0,1).
        assert libkt.max_time_steps == 2

        sample_0 = libkt[0]
        sample_1 = libkt[1]

        assert sample_0["observations"].shape == (2, libkt.total_rubrics)
        assert sample_1["observations"].shape == (2, libkt.total_rubrics)
        assert sample_0["length"].item() == 2
        assert sample_1["length"].item() == 1

    def test_max_time_steps_minus_one_uses_time_index_horizon(self):
        data_with_gap = {
            "skills": SAMPLE_DATA["skills"],
            "questions": SAMPLE_DATA["questions"],
            "students": [
                {
                    "student_id": "stu_gap",
                    "time_steps": [
                        {
                            "t": 0,
                            "responses": [
                                {
                                    "question_id": "q_01",
                                    "answer_text": "a0",
                                    "rubric_scores": [1, 0],
                                }
                            ],
                        },
                        {
                            "t": 3,
                            "responses": [
                                {
                                    "question_id": "q_02",
                                    "answer_text": "a3",
                                    "rubric_scores": [1],
                                }
                            ],
                        },
                    ],
                }
            ],
        }
        ds = Dataset.from_dict("example_gap", data_with_gap)
        libkt = LIBKTDataset(ds, max_time_steps=-1)

        # Full horizon should follow max observed t + 1.
        assert libkt.max_time_steps == 4
        sample = libkt[0]
        assert sample["length"].item() == 4
        r2_idx = libkt.rubric_to_idx["q_02__0"]
        assert sample["observations"][3, r2_idx].item() == 1
        assert sample["mask"][3, r2_idx].item() is False

    def test_load_and_build_dataloaders(self):
        # Write sample data to a temp file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(SAMPLE_DATA, f)
            path = f.name

        ds = load_dataset("example", path)
        assert ds.num_students == 2

        train_loader, valid_loader, test_loader = build_dataloaders(
            ds,
            train_ratio=0.5,
            valid_ratio=0.0,
            test_ratio=0.5,
            max_time_steps=5,
            batch_size=1,
            random_seed=42,
        )

        assert len(train_loader.dataset) == 1
        assert len(valid_loader.dataset) == 0
        assert len(test_loader.dataset) == 1

        train_batch = next(iter(train_loader))
        assert train_batch["observations"].shape[0] == 1
        assert train_batch["length"].shape[0] == 1

        Path(path).unlink()  # clean up

    def test_build_dataloaders_logs_post_filter_submission_totals(self, caplog):
        ds = _dataset_with_n_students("example", 3)

        with caplog.at_level(logging.INFO, logger="libkt.data.dataset"):
            build_dataloaders(
                ds,
                train_ratio=1.0,
                valid_ratio=1.0,
                test_ratio=1.0,
                max_time_steps=5,
                batch_size=1,
                random_seed=42,
            )

        assert (
            "Submission totals after filtering — train: 1, valid: 1, test: 1."
            in caplog.messages
        )

    def test_build_dataloaders_preserves_answer_metadata(self):
        ds = Dataset.from_dict("example", SAMPLE_DATA)
        train_loader, _, _ = build_dataloaders(
            ds,
            train_ratio=1.0,
            valid_ratio=0.0,
            test_ratio=0.0,
            max_time_steps=5,
            batch_size=2,
            random_seed=42,
            shuffle_train=False,
        )

        batch = next(iter(train_loader))

        assert len(batch["metadata"]) == 2
        flat_question_ids = [
            event["question_id"]
            for sample_metadata in batch["metadata"]
            for time_events in sample_metadata
            for event in time_events
        ]
        flat_answer_texts = [
            event["answer_text"]
            for sample_metadata in batch["metadata"]
            for time_events in sample_metadata
            for event in time_events
        ]
        assert {"q_01", "q_02"}.issubset(set(flat_question_ids))
        assert "def ms(a): ..." in flat_answer_texts

    def test_load_dataset_filter_uninformative_preserves_original_layout(self):
        raw = json.loads(json.dumps(SAMPLE_DATA))
        raw["students"].append(
            {
                "student_id": "stu_003",
                "time_steps": [
                    {
                        "t": 0,
                        "responses": [
                            {
                                "question_id": "q_02",
                                "answer_text": "def ms_only(a): ...",
                                "rubric_scores": [0],
                            }
                        ],
                    }
                ],
            }
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(raw, f)
            path = f.name

        ds = load_dataset("example", path, filter_uninformative=True)

        assert [q.id for q in ds.questions] == ["q_01"]
        assert ds.original_question_ids == ["q_01", "q_02"]
        assert ds.original_question_num_rubrics == {"q_01": 2, "q_02": 1}
        assert ds.removed_uninformative_question_ids == ["q_02"]
        assert ds.num_students == 3
        first_student_steps = [
            (step.t, len(step.responses)) for step in ds.students[0].time_steps
        ]
        third_student_steps = [
            (step.t, len(step.responses)) for step in ds.students[2].time_steps
        ]
        assert first_student_steps == [(0, 1), (1, 0)]
        assert third_student_steps == [(0, 0)]
        for student in ds.students:
            for step in student.time_steps:
                assert all(r.question_id != "q_02" for r in step.responses)

        Path(path).unlink()

    def test_foundationalassist_uses_predefined_split_files(self):
        sample_with_third_student = json.loads(json.dumps(SAMPLE_DATA))
        sample_with_third_student["students"].append(
            {
                "student_id": "stu_003",
                "time_steps": [
                    {
                        "t": 0,
                        "responses": [
                            {
                                "question_id": "q_02",
                                "answer_text": "def ms2(a): ...",
                                "rubric_scores": [1],
                            },
                        ],
                    }
                ],
            }
        )

        ds = Dataset.from_dict("FoundationalASSIST", sample_with_third_student)

        with tempfile.TemporaryDirectory() as tmpdir:
            split_dir = Path(tmpdir)
            (split_dir / "trainset.json").write_text(
                json.dumps(["stu_003"]),
                encoding="utf-8",
            )
            (split_dir / "validset.json").write_text(
                json.dumps({"student_ids": ["stu_001"]}),
                encoding="utf-8",
            )
            (split_dir / "testset.json").write_text(
                json.dumps({"ids": ["stu_002"]}),
                encoding="utf-8",
            )

            # Ratios are intentionally contradictory to prove predefined splits
            # are used for foundationalassist instead of random splitting.
            train_loader, valid_loader, test_loader = build_dataloaders(
                ds,
                train_ratio=1.0,
                valid_ratio=0.0,
                test_ratio=0.0,
                max_time_steps=5,
                batch_size=2,
                random_seed=42,
                data_dir=split_dir,
            )

        assert len(train_loader.dataset) == 1
        assert len(valid_loader.dataset) == 1
        assert len(test_loader.dataset) == 1

        assert set(train_loader.dataset.indices) == {2}
        assert set(valid_loader.dataset.indices) == {0}
        assert set(test_loader.dataset.indices) == {1}

    def test_mock_run_uses_ten_percent_of_data_for_random_split(self):
        ds = _dataset_with_n_students("example", 100)

        train_loader, valid_loader, test_loader = build_dataloaders(
            ds,
            train_ratio=0.6,
            valid_ratio=0.2,
            test_ratio=0.2,
            max_time_steps=5,
            batch_size=8,
            random_seed=42,
            mock_run=True,
            mock_fraction=0.1,
        )

        assert len(train_loader.dataset) == 6
        assert len(valid_loader.dataset) == 2
        assert len(test_loader.dataset) == 2
        assert (
            len(train_loader.dataset)
            + len(valid_loader.dataset)
            + len(test_loader.dataset)
            == 10
        )

    def test_mock_run_uses_ten_percent_of_each_predefined_split(self):
        ds = _dataset_with_n_students("FoundationalASSIST", 30)

        train_ids = [f"stu_{i:03d}" for i in range(0, 10)]
        valid_ids = [f"stu_{i:03d}" for i in range(10, 20)]
        test_ids = [f"stu_{i:03d}" for i in range(20, 30)]

        with tempfile.TemporaryDirectory() as tmpdir:
            split_dir = Path(tmpdir)
            (split_dir / "trainset.json").write_text(
                json.dumps(train_ids),
                encoding="utf-8",
            )
            (split_dir / "validset.json").write_text(
                json.dumps(valid_ids),
                encoding="utf-8",
            )
            (split_dir / "testset.json").write_text(
                json.dumps(test_ids),
                encoding="utf-8",
            )

            train_loader, valid_loader, test_loader = build_dataloaders(
                ds,
                train_ratio=0.0,
                valid_ratio=0.0,
                test_ratio=1.0,
                max_time_steps=5,
                batch_size=4,
                random_seed=42,
                data_dir=split_dir,
                mock_run=True,
                mock_fraction=0.1,
            )

        assert len(train_loader.dataset) == 1
        assert len(valid_loader.dataset) == 1
        assert len(test_loader.dataset) == 1

        assert train_loader.dataset.indices[0] in range(0, 10)
        assert valid_loader.dataset.indices[0] in range(10, 20)
        assert test_loader.dataset.indices[0] in range(20, 30)


class TestEncodingCorrectness:
    """Verify that rubric scores are encoded at the correct positions."""

    def test_encoding_positions(self):
        ds = Dataset.from_dict("example", SAMPLE_DATA)
        libkt = LIBKTDataset(ds, max_time_steps=5)

        # Student stu_001: t=0, q_01 rubrics [1, 1]; t=1, q_02 rubric [0]
        sample = libkt[0]
        obs = sample["observations"]
        mask = sample["mask"]

        # At t=0, the first two rubric positions (q_01) should be observed
        r0_idx = libkt.rubric_to_idx["q_01__0"]
        r1_idx = libkt.rubric_to_idx["q_01__1"]
        assert obs[0, r0_idx].item() == 1
        assert obs[0, r1_idx].item() == 1
        assert mask[0, r0_idx].item() is False  # observed
        assert mask[0, r1_idx].item() is False

        # At t=1, q_02 rubric should be 0
        r2_idx = libkt.rubric_to_idx["q_02__0"]
        assert obs[1, r2_idx].item() == 0
        assert mask[1, r2_idx].item() is False
