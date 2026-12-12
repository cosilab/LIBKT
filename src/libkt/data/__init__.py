"""Data sub-package — schemas, loading, and pre-processing utilities."""

from __future__ import annotations

from importlib import import_module

from .schema import Dataset, Question, Response, Rubric, Skill, StudentRecord, TimeStep

__all__ = [
    "Skill",
    "Rubric",
    "Question",
    "Response",
    "TimeStep",
    "StudentRecord",
    "Dataset",
    "LIBKTDataset",
    "load_dataset",
    "build_dataloaders",
    "libkt_collate",
    "prepare_synthesis_dataset",
]

_DATASET_EXPORTS = {
    "LIBKTDataset",
    "build_dataloaders",
    "load_dataset",
    "libkt_collate",
}
_SYNTHESIS_EXPORTS = {"prepare_synthesis_dataset"}


def __getattr__(name: str):
    """Lazy-load torch-backed helpers only when callers ask for them."""
    if name in _DATASET_EXPORTS:
        module = import_module(".dataset", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _SYNTHESIS_EXPORTS:
        module = import_module(".synthesis", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
