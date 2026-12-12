"""Phase accounting with a deterministic clock and CPU experiment doubles."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

import libkt.main as pipeline
from libkt.config import ExperimentConfig
from libkt.utils import timing


@pytest.fixture
def clock(monkeypatch):
    class Clock:
        seconds = 0.0

        def advance(self, seconds):
            self.seconds += seconds

    clock = Clock()
    monkeypatch.setattr(timing, "perf_counter", lambda: clock.seconds)
    return clock


def _read_timings(output_dir):
    return json.loads((output_dir / "timings.json").read_text())


def test_phase_switches_accumulate_and_new_invocations_preserve_other_phases(
    tmp_path, clock
):
    timer = timing.ExperimentTimer(tmp_path)
    timer.start("training_validation")
    clock.advance(4)
    timer.start("testing")
    clock.advance(2)
    timer.start("training_validation")
    clock.advance(3)
    timer.stop()
    assert _read_timings(tmp_path) == {
        "training_validation_seconds": 7,
        "testing_seconds": 2,
    }

    # Evaluation-only invocations replace testing and retain training time.
    with timing.ExperimentTimer(tmp_path).measure("testing"):
        clock.advance(5)
    assert _read_timings(tmp_path) == {
        "training_validation_seconds": 7,
        "testing_seconds": 5,
    }
    with timing.ExperimentTimer(tmp_path).measure("code_generation_testing"):
        clock.advance(8)
    assert _read_timings(tmp_path)["code_generation_testing_seconds"] == 8


def test_failed_phase_does_not_keep_a_stale_duration(tmp_path, clock):
    timer = timing.ExperimentTimer(tmp_path)
    timer.record("testing", 50)
    with pytest.raises(RuntimeError), timer.measure("testing"):
        clock.advance(2)
        raise RuntimeError("evaluation failed")
    assert _read_timings(tmp_path)["testing_seconds"] is None


@pytest.mark.parametrize("device", ["cuda:2", "mps"])
def test_accelerator_work_is_synchronized_at_phase_boundaries(
    tmp_path, clock, monkeypatch, device
):
    calls = []

    def synchronize(*args):
        calls.append(args)
        clock.advance(1)

    if device.startswith("cuda"):
        monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    else:
        monkeypatch.setattr(torch.mps, "synchronize", synchronize)
    with timing.ExperimentTimer(tmp_path, device).measure("testing"):
        clock.advance(4)
    # The initial wait is excluded; the final wait belongs to this phase.
    assert _read_timings(tmp_path)["testing_seconds"] == 5
    assert calls == (
        [(torch.device(device),)] * 2 if device.startswith("cuda") else [(), ()]
    )


def _pipeline_doubles(tmp_path, monkeypatch, clock, model_names):
    config = ExperimentConfig(exp_name="timing_test")
    config.data.data_path = str(tmp_path / "dataset.json")
    config.training.device = "cpu"
    config.training.models = ",".join(model_names)
    config.training.method = "MLE"
    directories = [tmp_path / name for name in model_names]
    for directory in directories:
        directory.mkdir()
    monkeypatch.setattr(pipeline, "setup_output_dir", lambda *a, **k: directories)
    monkeypatch.setattr(
        pipeline, "load_dataset", lambda *a, **k: SimpleNamespace(skills=[])
    )
    monkeypatch.setattr(
        pipeline, "step1_construct_prerequisites", lambda *a, **k: (None, {}, {})
    )
    monkeypatch.setattr(
        pipeline, "build_dataloaders", lambda *a, **k: ("train", "valid", "test")
    )

    def build_model(*args):
        clock.advance(100)  # Model construction is outside either timed phase.
        return SimpleNamespace(save_parameters=lambda *a: clock.advance(1))

    trainer = SimpleNamespace(
        save_history=lambda: clock.advance(1),
        set_runtime_context=lambda **k: None,
        setup=lambda: clock.advance(2),
        load_checkpoint=lambda *a: clock.advance(3),
    )

    def train(config, loader, model, **kwargs):
        assert loader == "train"
        assert kwargs["valid_loader"] == "valid"
        clock.advance(10)  # Training.
        clock.advance(3)  # Validation.
        return trainer

    def evaluate(config, loader, model, **kwargs):
        assert loader == "test"
        clock.advance(5)
        return SimpleNamespace(
            save_metrics=lambda: None,
            save_predictions=lambda: clock.advance(1),
        )

    monkeypatch.setattr(pipeline, "build_model", build_model)
    monkeypatch.setattr(pipeline, "build_trainer", lambda *a, **k: trainer)
    monkeypatch.setattr(pipeline, "step3_train", train)
    monkeypatch.setattr(pipeline, "step4_evaluate", evaluate)
    return config, directories


def test_pipeline_records_separate_timings_for_every_model(
    tmp_path, monkeypatch, clock
):
    config, directories = _pipeline_doubles(
        tmp_path, monkeypatch, clock, ["BKT", "IRT"]
    )
    pipeline.run_pipeline(config)
    for directory in directories:
        assert _read_timings(directory) == {
            "training_validation_seconds": 14,
            "testing_seconds": 7,
            "code_generation_testing_seconds": None,
        }


@pytest.mark.parametrize("saved_training_seconds", [None, 123])
def test_test_only_preserves_training_or_leaves_it_unknown(
    tmp_path, monkeypatch, clock, saved_training_seconds
):
    config, directories = _pipeline_doubles(tmp_path, monkeypatch, clock, ["BKT"])
    if saved_training_seconds is not None:
        timing.ExperimentTimer(directories[0]).record(
            "training_validation", saved_training_seconds
        )
    config.training.test_only = True
    monkeypatch.setattr(
        pipeline, "_resolve_resume_checkpoint", lambda *a, **k: tmp_path / "checkpoint"
    )
    monkeypatch.setattr(
        pipeline, "step3_train", lambda *a, **k: pytest.fail("training must be skipped")
    )
    pipeline.run_pipeline(config)
    assert _read_timings(directories[0]) == {
        "training_validation_seconds": saved_training_seconds,
        "testing_seconds": 12,  # Checkpoint setup/load plus evaluation.
    }


def test_llmkt_records_zero_training_and_times_testing(tmp_path, monkeypatch, clock):
    from libkt.evaluation import llm_evaluator

    config, directories = _pipeline_doubles(tmp_path, monkeypatch, clock, ["LIBKT"])
    config.training.method = "LLMKT"
    monkeypatch.setattr(
        llm_evaluator,
        "LLMKTEvaluator",
        lambda *a, **k: SimpleNamespace(
            setup=lambda: clock.advance(1),
            evaluate=lambda loader: clock.advance(6),
            save_metrics=lambda: None,
            save_predictions=lambda: None,
        ),
    )
    pipeline.run_pipeline(config)
    assert _read_timings(directories[0]) == {
        "training_validation_seconds": 0,
        "testing_seconds": 7,
    }
