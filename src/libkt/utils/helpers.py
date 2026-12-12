"""
General-purpose helper utilities.
"""

from __future__ import annotations

import logging
import os
import random
import sys
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch.

    Parameters:
        seed:  Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """Return a CUDA device if available, otherwise CPU.

    Returns:
        :class:`torch.device`.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def configure_experiment_devices(config, *, auto_device: bool = False) -> None:
    """Apply experiment GPU placement config in-place.

    ``training.gpu_ids`` controls the experiment layout: the DBN always uses
    the first id, while vLLM receives either the remaining ids or the full list
    depending on ``training.llm_gpu_mode``.
    """
    if getattr(config, "_gpu_layout_configured", False) and not auto_device:
        return

    training = config.training
    gpu_ids = getattr(training, "gpu_ids", None)

    if not gpu_ids:
        if auto_device:
            training.device = str(get_device())
        return

    if not torch.cuda.is_available():
        raise RuntimeError(
            "training.gpu_ids was set, but CUDA is not available to PyTorch."
        )

    training.device = f"cuda:{gpu_ids[0]}"

    mode = getattr(training, "llm_gpu_mode", "separate")
    if len(gpu_ids) == 1 or mode == "shared":
        llm_gpu_ids = list(gpu_ids)
    else:
        llm_gpu_ids = list(gpu_ids[1:])

    llm_configs = (
        config.likelihood_llm,
        getattr(config, "generation_llm", None),
        config.construction_llm,
        getattr(config, "grading_llm", None),
        getattr(config, "test_grading_llm", None),
    )
    for llm_config in llm_configs:
        if llm_config is None:
            continue
        if getattr(llm_config, "vllm_gpu_ids", None) is None:
            llm_config.vllm_gpu_ids = list(llm_gpu_ids)

    logger.info(
        "Configured GPU layout: DBN on %s; vLLM GPUs=%s (mode=%s).",
        training.device,
        llm_gpu_ids,
        mode,
    )
    setattr(config, "_gpu_layout_configured", True)


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> None:
    """Configure the root logger with a console (and optional file) handler.

    Parameters:
        level:     Logging level.
        log_file:  Optional path to a log file.
    """
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    handlers: list = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=level, format=fmt, handlers=handlers)
