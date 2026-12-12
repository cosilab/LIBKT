"""Wall-clock phase timings shared by experiment entry points."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

logger = logging.getLogger(__name__)


class ExperimentTimer:
    """Accumulate phase seconds within one invocation and save each phase.

    Phases absent from this invocation retain their saved values, so evaluation
    alone preserves training timings. Repeated measurements in this instance
    add together; a new instance replaces a phase's previous duration.
    """

    def __init__(self, output_dir: str | Path, device=None) -> None:
        self.path = Path(output_dir) / "timings.json"
        self.device = device
        self._seconds: dict[str, float] = {}
        self._phase: str | None = None
        self._started = 0.0

    def _synchronize(self) -> None:
        if self.device is None:
            return
        import torch

        device = torch.device(self.device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    def _save(self, values: dict[str, float | None]) -> None:
        data = {"training_validation_seconds": None, "testing_seconds": None}
        if self.path.exists():
            data.update(json.loads(self.path.read_text(encoding="utf-8")))
        data.update(values)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(self.path)

    def reset(self, *phases: str) -> None:
        """Clear stale results for phases about to run; unknown stays null."""
        for phase in phases:
            self._seconds.pop(phase, None)
        self._save({f"{phase}_seconds": None for phase in phases})

    def record(self, phase: str, seconds: float) -> None:
        self._seconds[phase] = self._seconds.get(phase, 0.0) + seconds
        self._save({f"{phase}_seconds": self._seconds[phase]})
        logger.info(
            "Wall-clock %s: %.3f s (%s)", phase, self._seconds[phase], self.path
        )

    def start(self, phase: str) -> None:
        """Switch phases, saving the completed interval before starting another."""
        self.stop()
        self._save({f"{phase}_seconds": None})
        self._synchronize()
        self._phase = phase
        self._started = perf_counter()

    def stop(self) -> None:
        if self._phase is None:
            return
        self._synchronize()
        seconds = perf_counter() - self._started
        phase, self._phase = self._phase, None
        self.record(phase, seconds)

    @contextmanager
    def measure(self, phase: str):
        """Time a completed block, leaving its duration null if it fails."""
        self.start(phase)
        try:
            yield
        except BaseException:
            self._phase = None
            raise
        else:
            self.stop()
