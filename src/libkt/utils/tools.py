import gc
import json
import logging
import shlex
import subprocess
import time
from contextlib import suppress
from typing import Dict
from urllib.parse import urlparse

import numpy as np
import psutil
import requests
import torch
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from transformers.utils import (
    is_torch_cuda_available,
    is_torch_mps_available,
    is_torch_npu_available,
    is_torch_xpu_available,
)
from ..llm.reasoning import vllm_reasoning_settings

logger = logging.getLogger(__name__)


def compute_regression_metrics(
    true_vals: np.ndarray, pred_vals: np.ndarray
) -> Dict[str, float]:
    """Compute MSE, MAE, R2 between true and predicted values."""
    mse = float(mean_squared_error(true_vals, pred_vals))
    mae = float(mean_absolute_error(true_vals, pred_vals))
    r2 = float(r2_score(true_vals, pred_vals))
    spm = float(spearmanr(true_vals, pred_vals)[0])
    return {"MSE": mse, "MAE": mae, "R2": r2, "SpearmanR": spm}


def run_server(cmd_string):
    try:
        server_process = subprocess.Popen(cmd_string, shell=True)
        return server_process
    except Exception as e:
        print(f"Error starting server: {e}")
        return None


def kill(proc_pid, timeout: float = 30.0):
    """Terminate a process tree and wait for OS/GPU resources to release."""
    try:
        process = psutil.Process(proc_pid)
    except psutil.NoSuchProcess:
        return

    children = process.children(recursive=True)
    processes = children + [process]
    for proc in processes:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            proc.terminate()

    _, alive = psutil.wait_procs(processes, timeout=timeout)
    for proc in alive:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            proc.kill()
    if alive:
        psutil.wait_procs(alive, timeout=min(timeout, 5.0))


def shutdown_server(process, timeout: float = 30.0):
    if process is None:
        return
    try:
        kill(process.pid, timeout=timeout)
        wait = getattr(process, "wait", None)
        if callable(wait):
            with suppress(subprocess.TimeoutExpired, OSError):
                wait(timeout=min(timeout, 5.0))
        logger.info("Server shutdown successfully.")
    except Exception as e:
        logger.warning("Error shutting down server: %s", e)


def check_health(url):
    server_ok = False
    while server_ok is False:
        try:
            # Send a GET request to the health check endpoint
            response = requests.get(url)

            # Check if the server is healthy
            if response.status_code == 200:
                server_ok = True
            else:
                time.sleep(1)

        except requests.exceptions.RequestException:
            time.sleep(1)
    return server_ok


def _vllm_health_url(base_url: str) -> str:
    """Return the vLLM health endpoint for a configured base URL."""
    return f"{base_url.rstrip('/')}/health"


def _is_vllm_alive(base_url: str, timeout: float = 5.0) -> bool:
    """Return whether a vLLM server is answering health checks."""
    try:
        response = requests.get(_vllm_health_url(base_url), timeout=timeout)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def _vllm_serve_command(
    model_name: str,
    base_url: str,
    runner: str,
    *,
    max_model_len: int | None = None,
    gpu_ids: list[int] | None = None,
    gpu_memory_utilization: float | None = None,
    tensor_parallel_size: int | None = None,
    lora_adapter_path: str | None = None,
    lora_model_name: str | None = None,
    lora_max_rank: int | None = None,
    reasoning_parser: str | None = None,
    chat_template_kwargs: dict | None = None,
) -> str:
    """Build the shell command used to start a vLLM OpenAI-compatible server."""
    parsed = urlparse(base_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or 8000

    command_parts = [
        "vllm",
        "serve",
        model_name,
        "--runner",
        runner,
        "--host",
        host,
        "--port",
        str(port),
    ]

    if max_model_len is not None:
        command_parts.extend(["--max-model-len", str(max_model_len)])

    if runner == "generate":
        if reasoning_parser:
            command_parts.extend(["--reasoning-parser", reasoning_parser])
        if chat_template_kwargs:
            command_parts.extend(
                ["--default-chat-template-kwargs", json.dumps(chat_template_kwargs)]
            )

    if gpu_memory_utilization is not None:
        command_parts.extend(
            ["--gpu-memory-utilization", f"{gpu_memory_utilization:g}"]
        )

    if tensor_parallel_size is None and gpu_ids and len(gpu_ids) > 1:
        tensor_parallel_size = len(gpu_ids)
    if tensor_parallel_size is not None:
        command_parts.extend(["--tensor-parallel-size", str(tensor_parallel_size)])

    if lora_adapter_path:
        if not lora_model_name:
            raise ValueError(
                "lora_model_name is required when lora_adapter_path is set."
            )
        command_parts.extend(
            [
                "--enable-lora",
                "--lora-modules",
                f"{lora_model_name}={lora_adapter_path}",
            ]
        )
        if lora_max_rank is not None:
            command_parts.extend(["--max-lora-rank", str(lora_max_rank)])

    command = " ".join(shlex.quote(part) for part in command_parts)
    if gpu_ids:
        visible_devices = ",".join(str(gpu_id) for gpu_id in gpu_ids)
        command = f"CUDA_VISIBLE_DEVICES={shlex.quote(visible_devices)} {command}"
    return command


def ensure_vllm_server(
    config,
    runner: str = "generate",
    *,
    wait_timeout: float = 600.0,
    fail_if_unmanaged: bool = False,
):
    """Ensure vLLM is alive, starting a server when this process needs one.

    Returns:
        The started process when this function launched vLLM, otherwise ``None``.
    """
    if _is_vllm_alive(config.llm_base_url):
        if fail_if_unmanaged:
            raise RuntimeError(
                "vLLM is already reachable at "
                f"{config.llm_base_url}, but this run does not own that process. "
                "Disable likelihood_llm.finetune, stop the external server, or "
                "use a different likelihood_llm.llm_base_url."
            )
        logger.info("vLLM server is alive at %s.", config.llm_base_url)
        return None

    active_lora_adapter_path = getattr(config, "active_lora_adapter_path", None)
    active_lora_model_name = getattr(config, "active_lora_model_name", None)
    lora_max_rank = getattr(config, "vllm_lora_max_rank", None)
    if active_lora_adapter_path and lora_max_rank is None:
        lora_max_rank = getattr(config, "lora_r", None)

    command = _vllm_serve_command(
        config.model_name,
        config.llm_base_url,
        runner,
        max_model_len=getattr(config, "max_model_len", None),
        gpu_ids=getattr(config, "vllm_gpu_ids", None),
        gpu_memory_utilization=getattr(config, "vllm_gpu_memory_utilization", None),
        tensor_parallel_size=getattr(config, "vllm_tensor_parallel_size", None),
        lora_adapter_path=active_lora_adapter_path,
        lora_model_name=active_lora_model_name,
        lora_max_rank=lora_max_rank,
        reasoning_parser=vllm_reasoning_settings(config)[0],
        chat_template_kwargs=vllm_reasoning_settings(config)[1],
    )
    logger.info(
        "vLLM server not reachable at %s; starting: %s", config.llm_base_url, command
    )
    process = run_server(command)
    if process is None:
        raise RuntimeError(f"Failed to start vLLM server with command: {command}")

    deadline = time.monotonic() + wait_timeout
    health_url = _vllm_health_url(config.llm_base_url)
    while time.monotonic() < deadline:
        if _is_vllm_alive(config.llm_base_url, timeout=2.0):
            logger.info("vLLM server became healthy at %s.", health_url)
            return process
        if process.poll() is not None:
            raise RuntimeError(
                "vLLM server exited before becoming healthy "
                f"(returncode={process.returncode})."
            )
        time.sleep(1)

    shutdown_server(process)
    raise TimeoutError(
        f"Timed out after {wait_timeout:.0f}s waiting for vLLM health at {health_url}."
    )


def torch_gc() -> None:
    r"""
    Collects GPU or NPU memory.
    """
    gc.collect()
    if is_torch_xpu_available():
        with suppress(Exception):
            torch.xpu.empty_cache()
    elif is_torch_npu_available():
        with suppress(Exception):
            torch.npu.empty_cache()
    elif is_torch_mps_available():
        with suppress(Exception):
            torch.mps.empty_cache()
    elif is_torch_cuda_available():
        with suppress(Exception):
            torch.cuda.synchronize()
        with suppress(Exception):
            torch.cuda.empty_cache()
        with suppress(Exception):
            torch.cuda.ipc_collect()
    gc.collect()
