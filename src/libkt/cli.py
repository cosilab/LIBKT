"""Command-line interface, with experiment dependencies loaded after parsing."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .config import ExperimentConfig

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="LIBKT — Open-Ended Knowledge Tracing")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a JSON experiment configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--mock-run",
        action="store_true",
        help="Run a quick execution on 10%% of data (debugging).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from checkpoint_latest.pt/model_state.pt if present.",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Checkpoint file or run directory to resume/load.",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Load a checkpoint and run only the testing/evaluation phase.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help=(
            "Use cached answer likelihoods only and skip LLM startup for "
            "likelihood scoring."
        ),
    )
    parser.add_argument(
        "--eval-code-gen",
        action="store_true",
        help=(
            "Run only generated-code evaluation for CodeWorkoutS19 or "
            "FalconCode62 using artifacts saved by a previous normal run."
        ),
    )
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="With --eval-code-gen, save generated code without evaluating it.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="Save a periodic checkpoint every N training epochs (0 disables).",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    args = parser.parse_args(argv)
    if args.generate_only and not args.eval_code_gen:
        parser.error("--generate-only requires --eval-code-gen.")

    # Keep help, version, and argument validation independent of ML imports.
    from .main import run_code_generation_evaluation, run_pipeline
    from .utils import configure_experiment_devices, setup_logging

    setup_logging()

    # Load or build config
    config_path: Path | None = None
    if args.config:
        resolved_config_path = Path(args.config)
        if (
            hasattr(resolved_config_path, "exists")
            and not resolved_config_path.exists()
        ):
            alt_path = Path("src") / args.config
            if alt_path.exists():
                resolved_config_path = alt_path
        config_path = resolved_config_path
        config = ExperimentConfig.from_json(resolved_config_path)
    else:
        config = ExperimentConfig(exp_name="default")

    # CLI overrides
    config.training.seed = args.seed
    configure_experiment_devices(config, auto_device=True)
    if args.resume:
        config.training.resume = True
    if args.resume_from is not None:
        config.training.resume_from = args.resume_from
    if args.test_only:
        config.training.test_only = True
        config.training.resume = True
    if args.offline:
        config.likelihood_llm.cache_only = True
    if args.checkpoint_every is not None:
        config.training.checkpoint_every = args.checkpoint_every
    logger.info("Using device: %s", config.training.device)

    if args.eval_code_gen:
        run_code_generation_evaluation(
            config, config_path=config_path, generate_only=args.generate_only
        )
    else:
        run_pipeline(config, config_path=config_path, mock_run=args.mock_run)
