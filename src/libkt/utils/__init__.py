"""Shared utility helpers."""

__all__ = [
    "set_seed",
    "get_device",
    "configure_experiment_devices",
    "setup_logging",
    "project_root_from_config",
    "setup_output_dir",
    "save_generated_data",
    "save_predictions",
    "compute_regression_metrics",
    "run_server",
    "shutdown_server",
    "check_health",
    "ensure_vllm_server",
    "torch_gc",
]

_EXPORT_MODULES = {
    "set_seed": "helpers",
    "get_device": "helpers",
    "configure_experiment_devices": "helpers",
    "setup_logging": "helpers",
    "project_root_from_config": "io",
    "setup_output_dir": "io",
    "save_generated_data": "io",
    "save_predictions": "io",
    "compute_regression_metrics": "tools",
    "run_server": "tools",
    "shutdown_server": "tools",
    "check_health": "tools",
    "ensure_vllm_server": "tools",
    "torch_gc": "tools",
}


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    value = getattr(import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
