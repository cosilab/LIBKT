"""Inference sub-package — EM training loop and parameter estimation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .trainer import Trainer, build_trainer

if TYPE_CHECKING:
    from .em_trainer_approx import EMTrainerApprox
    from .em_trainer_approx_v2 import LIBKTEMTrainerApprox
    from .em_trainer_exact import EMTrainerExact
    from .mle_trainer import MLETrainer
    from .pykt_trainer import PyKTTrainer


def __getattr__(name: str) -> Any:
    if name == "MLETrainer":
        from .mle_trainer import MLETrainer

        return MLETrainer
    if name == "EMTrainer" or name == "EMTrainerApprox":
        from .em_trainer_approx import EMTrainerApprox

        return EMTrainerApprox
    if name == "EMTrainerExact":
        from .em_trainer_exact import EMTrainerExact

        return EMTrainerExact
    if name == "LIBKTEMTrainerApprox":
        from .em_trainer_approx_v2 import LIBKTEMTrainerApprox

        return LIBKTEMTrainerApprox
    if name == "PyKTTrainer":
        from .pykt_trainer import PyKTTrainer

        return PyKTTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Trainer",
    "build_trainer",
    "MLETrainer",
    "EMTrainerApprox",
    "EMTrainerExact",
    "LIBKTEMTrainerApprox",
    "PyKTTrainer",
]
