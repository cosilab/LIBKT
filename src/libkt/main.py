"""
LIBKT — Main pipeline entry point
=================================

Orchestrates the full pipeline:

1. **Load data** from JSON.
2. **Construct Q-matrix** — either from a predefined file or via LLM
   embeddings (Step 1).
3. **Build priors** for model parameters using LLM embeddings (Step 2).
4. **Build the DBN model** with PyTorch.
5. **Train / infer** model parameters via EM / MLE (Step 3).
6. **Evaluate & predict** on the held-out test set.

Usage
-----
::

    # From the workspace root:
    python -m libkt.main --config configs/experiment.json

    # After the normal run, evaluate generated CodeWorkout submissions:
    python -m libkt.main --config configs/experiment.json --eval-code-gen

    # Inspect command-line options:
    python -m libkt --help
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from .config import ExperimentConfig
from .data import build_dataloaders, load_dataset, prepare_synthesis_dataset
from .evaluation import Evaluator, build_evaluator
from .inference import Trainer, build_trainer
from .llm import VLLMClient
from .llm.grading import build_llm_client, safe_model_name
from .llm.usage import configure_token_usage_logging
from .model import build_model, configured_model_names
from .prerequisites import QMatrixConstructor, SkillGraphConstructor
from .prior import PriorBuilder
from .utils import (
    configure_experiment_devices,
    set_seed,
    setup_output_dir,
)
from .utils.timing import ExperimentTimer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------


def _is_codeworkout_s19(config: ExperimentConfig) -> bool:
    """Detect CodeWorkoutS19 from either experiment name or dataset folder."""
    candidates = [config.exp_name.lower().replace("_incorub", "")]
    if config.data.data_path:
        data_path = Path(config.data.data_path)
        candidates.extend([data_path.stem, data_path.parent.name])
    normalized = {
        "".join(character for character in str(value).lower() if character.isalnum())
        for value in candidates
    }
    return bool({"codeworkouts19", "codeworkout"} & normalized)


def _is_falconcode62(config: ExperimentConfig) -> bool:
    """Detect the 62-question FalconCode Python dataset."""
    candidates = [config.exp_name.lower().replace("_incorub", "")]
    if config.data.data_path:
        data_path = Path(config.data.data_path)
        candidates.extend([data_path.stem, data_path.parent.name])
    normalized = {
        "".join(character for character in str(value).lower() if character.isalnum())
        for value in candidates
    }
    return bool({"falconcode62", "falconcode"} & normalized)


def _is_solution_aware_code_dataset(config: ExperimentConfig) -> bool:
    return _is_codeworkout_s19(config) or _is_falconcode62(config)


def _code_language(config: ExperimentConfig) -> str:
    return "python" if _is_falconcode62(config) else "java"


def _is_llmkt(config: ExperimentConfig) -> bool:
    """Return whether the experiment uses direct LLM knowledge tracing."""
    return str(config.training.method).strip().lower() == "llmkt"


def _output_model_names(config: ExperimentConfig) -> list[str]:
    """Keep LLMKT in the normal method-oriented result directory."""
    if _is_llmkt(config):
        return ["LIBKT"]
    return configured_model_names(config.training.models)


def _configure_codeworkout_s19(config: ExperimentConfig) -> None:
    """Select the semantic-only solution-aware EM path for CodeWorkoutS19."""
    if not _is_codeworkout_s19(config):
        return

    method = config.training.method.lower()
    if method == "llmkt":
        return
    configured_models = configured_model_names(config.training.models)
    uses_libkt_engine = all(
        name in {"LIBKT", "LIBKT-noisy"} for name in configured_models
    )
    if uses_libkt_engine and not method.startswith("em-approx-v2"):
        forward_suffix = "-forward" if "-forward" in method else ""
        config.training.method = f"em-approx-v2{forward_suffix}"
        logger.info(
            "CodeWorkoutS19 detected; using training.method=%s.",
            config.training.method,
        )


def _configure_solution_aware_code_dataset(config: ExperimentConfig) -> None:
    """Select solution-aware EM for supported semantic-code datasets."""
    if _is_codeworkout_s19(config):
        _configure_codeworkout_s19(config)
        return
    if not _is_falconcode62(config):
        return

    method = config.training.method.lower()
    if method == "llmkt":
        return
    configured_models = configured_model_names(config.training.models)
    if all(
        name in {"LIBKT", "LIBKT-noisy"} for name in configured_models
    ) and not method.startswith("em-approx-v2"):
        forward_suffix = "-forward" if "-forward" in method else ""
        config.training.method = f"em-approx-v2{forward_suffix}"
        logger.info(
            "FalconCode62 detected; using training.method=%s.",
            config.training.method,
        )


def _resolve_config_data_path(
    config: ExperimentConfig,
    config_path: Path | None,
) -> Path | None:
    """Resolve a relative dataset path from either the cwd or config tree."""
    if not config.data.data_path:
        return None
    configured_path = Path(config.data.data_path).expanduser()
    if configured_path.is_absolute():
        return configured_path

    candidates = [Path.cwd() / configured_path]
    if config_path is not None:
        candidates.extend(
            parent / configured_path for parent in config_path.resolve().parents
        )
    for candidate in candidates:
        if candidate.exists():
            resolved = candidate.resolve()
            config.data.data_path = str(resolved)
            return resolved
    return configured_path


def _resolve_code_dataset_dir(
    config: ExperimentConfig,
    *,
    template_dirname: str = "question_template",
) -> Path:
    """Locate code assets using hidden harnesses or student-visible starters."""
    if not config.data.data_path:
        raise ValueError("config.data.data_path is required for code generation.")
    dataset_dir = Path(config.data.data_path).parent
    candidates = [dataset_dir]
    if _is_falconcode62(config):
        project_root = Path(__file__).resolve().parents[2]
        candidates.extend(
            [
                project_root / "data" / "FalconCode",
                project_root / "src" / "data" / "FalconCode",
            ]
        )
    for candidate in candidates:
        if (candidate / template_dirname).is_dir():
            return candidate
    return dataset_dir


def step1_construct_prerequisites(
    config: ExperimentConfig,
    dataset,
    dataset_dir: str | Path | None = None,
) -> Tuple[torch.Tensor | None, Dict[int, List[int]], Dict[str, torch.Tensor]]:
    """Step 1: Build (or load) the Q-matrix and skill graph.

    Parameters:
        config:        Experiment configuration.
        dataset:       Parsed dataset.
        dataset_dir:   Folder where LLM-constructed prerequisite caches live.

    Returns:
        Tuple ``(qmatrix, skill_graph, priors)`` where ``qmatrix`` is either a
        tensor of shape ``(total_rubrics, num_skills)`` or ``None`` (requesting
        uniform model loadings), ``skill_graph`` is
        ``{skill_id: [prereq_skill_id, ...]}``, and ``priors`` is a dictionary
        of prior tensors.
    """
    # ---- Construction LLM clients (for Q-matrix and skill graph) -----------
    # Honor the configured backend (OpenAI Responses or deployed/local vLLM).
    llm_client = None
    c_llm = config.construction_llm  # shorthand
    construction_backend = str(getattr(c_llm, "backend", "vllm") or "vllm").lower()
    use_openai = construction_backend == "openai"

    qmatrix_constructor = QMatrixConstructor(
        config=config.qmatrix,
        llm_config=c_llm,
        dataset=dataset,
        dataset_dir=dataset_dir,
        device=config.training.device,
    )

    skill_graph_constructor = SkillGraphConstructor(
        config=config.skill_graph,
        llm_config=c_llm,
        dataset=dataset,
        dataset_dir=dataset_dir,
        device=config.training.device,
    )

    prior_builder = PriorBuilder(config, dataset)

    qmatrix_method = config.qmatrix.construction_method
    skill_graph_method = config.skill_graph.construction_method
    qmatrix_cached = (
        qmatrix_method in {"prompts", "embeddings"} and qmatrix_constructor.has_cached()
    )
    skill_graph_cached = (
        skill_graph_method in {"prompts", "embeddings"}
        and skill_graph_constructor.has_cached()
    )

    if qmatrix_cached:
        logger.info("Cached Q-matrix found at %s.", qmatrix_constructor.cached_path)
    if skill_graph_cached:
        logger.info(
            "Cached skill graph found at %s.", skill_graph_constructor.cache_path
        )

    needs_embeddings = (qmatrix_method == "embeddings" and not qmatrix_cached) or (
        skill_graph_method == "embeddings" and not skill_graph_cached
    )
    needs_prompts = (qmatrix_method == "prompts" and not qmatrix_cached) or (
        skill_graph_method == "prompts" and not skill_graph_cached
    )

    if needs_embeddings or needs_prompts:
        if needs_embeddings and use_openai:
            if skill_graph_method == "embeddings":
                logger.warning(
                    "construction_llm %s (%s) does not "
                    "support embeddings; falling back to predefined skill graph.",
                    c_llm.model_name,
                    construction_backend,
                )
                config.skill_graph.construction_method = "predefined"
            if qmatrix_method == "embeddings" and not qmatrix_cached:
                raise ValueError(
                    "Q-matrix LLM construction requires embeddings, but "
                    f"construction_llm={c_llm.model_name!r} does not support "
                    "embedding extraction and no cached Q-matrix exists."
                )
        else:
            if use_openai:
                logger.info(
                    "Initialising OpenAI construction client (model=%s) …",
                    c_llm.model_name,
                )
                llm_client = build_llm_client(c_llm, purpose="construction")
            else:
                logger.info(
                    "Initialising vLLM client (model=%s) …",
                    c_llm.model_name,
                )
                if c_llm.llm_base_url:
                    llm_client = VLLMClient(c_llm)
                else:
                    from .llm import VLLMOfflineClient

                    llm_client = VLLMOfflineClient(c_llm)

    if llm_client is not None and dataset_dir is not None:
        configure_token_usage_logging(
            llm_client,
            Path(dataset_dir) / "llm_usage" / safe_model_name(c_llm.model_name),
            phase="construction",
        )

    # ---- Construct Q-matrix, skill graph, and priors ----------------------
    qmatrix = qmatrix_constructor.construct(llm_client=llm_client)
    if qmatrix is None:
        logger.info("No Q-matrix supplied; using uniform rubric-skill loadings.")
    else:
        logger.info("Q-matrix ready — shape %s.", tuple(qmatrix.shape))

    skill_graph = skill_graph_constructor.construct(llm_client=llm_client)
    dataset.update_skill_graph(
        skill_graph
    )  # Update dataset with the constructed skill graph
    logger.info("Skill graph ready — number of nodes: %s.", len(skill_graph))

    priors = prior_builder.build(llm_client=llm_client)
    logger.info("Priors computed.")

    if llm_client is not None and hasattr(llm_client, "close"):
        llm_client.close()

    return qmatrix, skill_graph, priors


def step3_train(
    config: ExperimentConfig,
    train_loader: torch.utils.data.DataLoader,
    model: nn.Module,
    valid_loader: torch.utils.data.DataLoader | None = None,
    output_dir: str | Path = "outputs",
    skills: List[Any] | None = None,
    resume_from: str | Path | None = None,
    data_dir: str | Path | None = None,
    mock_run: bool = False,
) -> Trainer:
    """Step 3: Train the model using the configured trainer.

    Parameters:
        config:      Experiment configuration.
        train_loader: Built training data loader.
        model:       Built (compiled) model.
        valid_loader: Optional validation data loader.
        output_dir:  Output directory for checkpoints.
        skills:      Skill metadata for answer-likelihood prompts.
        resume_from: Optional checkpoint file / run directory to resume.
        data_dir:    Dataset directory for trainers that need raw split context.
        mock_run:    Whether this pipeline is using a mock subset.

    Returns:
        The :class:`Trainer` instance (contains training history).
    """
    trainer = build_trainer(config, model, output_dir=output_dir)
    trainer.set_runtime_context(
        train_loader=train_loader,
        valid_loader=valid_loader,
        data_dir=data_dir,
        mock_run=mock_run,
    )
    trainer.setup()
    if resume_from is not None:
        trainer.load_checkpoint(resume_from)
    trainer.train(train_loader, valid_loader=valid_loader, skills=skills)
    return trainer


def step4_evaluate(
    config: ExperimentConfig,
    data_loader: torch.utils.data.DataLoader,
    model: nn.Module,
    trainer: Trainer | None = None,
    output_dir: str | Path = "outputs",
) -> Evaluator:
    """Step 4: Evaluate the model on the test set.

    Parameters:
        config:      Experiment configuration.
        data_loader: Built test data loader.
        model:       Trained model to evaluate.
        trainer:     Optional trainer (for access to EM engine during evaluation).
        output_dir:  Output directory for evaluation results.

    Returns:
        The :class:`Evaluator` instance (contains evaluation history).
    """
    source = Evaluator._source_dataset(data_loader)
    if (
        source is not None
        and hasattr(source.dataset, "incorub_initial_rows")
        and not hasattr(source.dataset, "incorub_full_dataset")
    ):
        from .evaluation.incremental_evaluator import IncrementalEvaluator

        evaluator = IncrementalEvaluator(config, model, output_dir=str(output_dir))
    else:
        evaluator = build_evaluator(config, model, output_dir=str(output_dir))
    evaluator.setup(em_engine=trainer)  # Pass the EM engine if available
    evaluator.evaluate(data_loader)
    return evaluator


def _resolve_resume_checkpoint(
    output_dir: str | Path,
    resume_from: str | Path | None = None,
    *,
    required: bool = False,
) -> Path | None:
    """Resolve a checkpoint path for resume/test-only execution."""
    source = Path(resume_from) if resume_from is not None else Path(output_dir)
    try:
        return Trainer.resolve_checkpoint_path(source)
    except FileNotFoundError:
        if required:
            raise
        logger.warning("No checkpoint found at %s; starting from scratch.", source)
        return None


def _merge_code_generation_metrics(
    output_dir: str | Path,
    generation_output_dir: str | Path,
    code_metrics: dict[str, Any],
) -> Path:
    """Merge model and code metrics in the resolved generation result folder."""
    model_metrics_path = Path(output_dir) / "metrics.json"
    if not model_metrics_path.exists():
        raise FileNotFoundError(
            f"Model metrics were not found at {model_metrics_path}. Run the normal "
            "training/evaluation command before --eval-code-gen."
        )
    with model_metrics_path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)
    if not isinstance(metrics, dict):
        raise ValueError(f"Expected a JSON object in {model_metrics_path}.")
    metrics.update(code_metrics)
    metrics_path = Path(generation_output_dir) / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)
        file.write("\n")
    logger.info("Model and generated-code metrics saved to %s.", metrics_path)
    return metrics_path


def _log_excluded_code_generation_rubrics(
    output_dir: str | Path,
    code_metrics: dict[str, float | int],
) -> None:
    """Report recoverable test-grader failures after an evaluation run."""
    failed_count = int(code_metrics.get("generated_code_failed_rubric_count", 0))
    if failed_count:
        logger.warning(
            "Code-generation evaluation for %s completed with %d rubric "
            "score(s) set to -1 and excluded because test-grading LLM "
            "requests or responses failed.",
            output_dir,
            failed_count,
        )


def run_code_generation_evaluation(
    config: ExperimentConfig,
    config_path: Path | None = None,
    *,
    generate_only: bool = False,
) -> None:
    """Run generated-code evaluation from artifacts of a completed model run.

    Recoverable test-grading LLM failures are persisted as rubric score ``-1``
    by the evaluator and omitted from the merged semantic metrics. Existing
    ``generated_codes.json`` submissions are reused without generation.
    """
    if generate_only:
        from .main_eval import run_code_generation_evaluation as run_generation

        run_generation(config, config_path=config_path, generate_only=True)
        return

    from .evaluation.em_evaluator_code import (
        CODE_GENERATION_INPUTS_FILENAME,
        GENERATED_CODES_FILENAME,
        code_generation_output_dir,
    )
    from .evaluation.em_evaluator_code import (
        evaluate as evaluate_code_generation,
        evaluate_generated_code,
        load_generated_code_submissions,
        load_evaluation_inputs,
    )

    configure_experiment_devices(config)
    _resolve_config_data_path(config, config_path)
    _configure_solution_aware_code_dataset(config)
    if not _is_solution_aware_code_dataset(config):
        raise ValueError(
            "--eval-code-gen is supported only for CodeWorkoutS19 and FalconCode62."
        )
    if not config.data.data_path:
        raise ValueError("config.data.data_path is required for --eval-code-gen.")

    set_seed(config.training.seed)
    model_names = _output_model_names(config)
    output_dirs = setup_output_dir(model_names, config.training.seed, config)
    ready_output_dirs = [
        output_dir
        for output_dir in output_dirs
        if (output_dir / GENERATED_CODES_FILENAME).exists()
        or (output_dir / CODE_GENERATION_INPUTS_FILENAME).exists()
    ]
    if not ready_output_dirs:
        expected = ", ".join(
            (
                f"{output_dir / GENERATED_CODES_FILENAME} or "
                f"{output_dir / CODE_GENERATION_INPUTS_FILENAME}"
            )
            for output_dir in output_dirs
        )
        raise FileNotFoundError(
            "No generated code or code-generation inputs were found. Run the "
            f"normal training/evaluation command first. Expected one of: {expected}"
        )

    dataset_dir = _resolve_code_dataset_dir(config)
    language = _code_language(config)
    language_name = language.title()
    question_template_dir = dataset_dir / "question_template"
    if not question_template_dir.is_dir():
        raise FileNotFoundError(
            f"Hidden {language_name} question templates were not found at "
            f"{question_template_dir}."
        )
    testcase_dir = dataset_dir / "testcases"

    for output_dir in ready_output_dirs:
        generation_output_dir = code_generation_output_dir(
            output_dir,
            config.generation_llm,
        )
        timer = ExperimentTimer(generation_output_dir, config.training.device)
        with timer.measure("code_generation_testing"):
            generated_codes_path = generation_output_dir / GENERATED_CODES_FILENAME
            if generated_codes_path.is_file():
                logger.info(
                    "Reusing generated submissions from %s; skipping code generation.",
                    generated_codes_path,
                )
                records = load_generated_code_submissions(generation_output_dir)
                code_metrics = evaluate_generated_code(
                    records,
                    test_grading_llm_config=config.test_grading_llm,
                    output_dir=generation_output_dir,
                    template_dir=question_template_dir,
                    testcase_dir=testcase_dir,
                    generation_llm_model=config.generation_llm.model_name,
                    language=language,
                )
            else:
                records = load_evaluation_inputs(output_dir)
                if _is_llmkt(config):
                    code_metrics = evaluate_generated_code(
                        records,
                        test_grading_llm_config=config.test_grading_llm,
                        output_dir=generation_output_dir,
                        template_dir=question_template_dir,
                        testcase_dir=testcase_dir,
                        generation_llm_model=config.generation_llm.model_name,
                        language=language,
                    )
                else:
                    answer_template_dir = dataset_dir / "answer_template"
                    if not answer_template_dir.is_dir():
                        raise FileNotFoundError(
                            f"Student-visible {language_name} answer templates were not "
                            f"found at {answer_template_dir}."
                        )
                    code_metrics = evaluate_code_generation(
                        records,
                        generation_llm_config=config.generation_llm,
                        test_grading_llm_config=config.test_grading_llm,
                        output_dir=output_dir,
                        template_dir=question_template_dir,
                        answer_template_dir=answer_template_dir,
                        testcase_dir=testcase_dir,
                        language=language,
                    )
            _log_excluded_code_generation_rubrics(output_dir, code_metrics)
            _merge_code_generation_metrics(
                output_dir,
                generation_output_dir,
                code_metrics,
            )

    logger.info("Independent code-generation evaluation complete.")


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    config: ExperimentConfig,
    config_path: Path | None = None,
    mock_run: bool = False,
) -> None:
    """Execute the entire LIBKT pipeline end-to-end.

    Parameters:
        config:      Experiment configuration.
        config_path: Optional path to the experiment config file.
        mock_run:    If True, run training/evaluation on a 10% data subset.
    """
    configure_experiment_devices(config)
    _resolve_config_data_path(config, config_path)
    _configure_solution_aware_code_dataset(config)

    # Set random seed for reproducibility
    set_seed(config.training.seed)

    if config.exp_name.lower() == "synthesis":
        prepare_synthesis_dataset(config, config_path=config_path)

    if not config.data.data_path:
        raise ValueError(
            "config.data.data_path is required for non-synthesis experiments."
        )

    model_names = _output_model_names(config)
    output_dir = setup_output_dir(model_names, config.training.seed, config)

    if mock_run:
        logger.info(r"Mock run enabled: using 10% of the dataset.")

    # ---- Load data -------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 0: Loading dataset")
    logger.info("=" * 60)
    dataset = load_dataset(
        config.exp_name,
        config.data.data_path,
        filter_uninformative=config.data.filter_uninformative,
        # LLMKT only consumes the held-out trajectory. Avoid launching the
        # train/validation grader while loading CodeWorkout data.
        grading_llm_config=None if _is_llmkt(config) else config.grading_llm,
        include_testcase_scores=config.training.include_testcase_scores,
    )
    if _is_codeworkout_s19(config):
        dataset.name = "CodeWorkoutS19"
    elif _is_falconcode62(config):
        dataset.name = "FalconCode62"

    dataset_dir = Path(config.data.data_path).parent

    from .data.incremental import is_incremental, prepare_incremental_dataset

    if is_incremental(config):
        supported = {
            "LIBKT",
            "LIBKT-noisy",
            "BKT",
            "DBKT",
            "DBKT_tau",
            "IRT",
            "IRT_tau",
        }
        if not _is_llmkt(config) and not set(model_names) <= supported:
            raise ValueError(
                "_incorub supports LIBKT, LIBKT-noisy, BKT, DBKT, "
                "DBKT_tau, IRT, IRT_tau, and training.method='LLMKT'."
            )
        dataset = prepare_incremental_dataset(
            dataset,
            config,
            data_dir=dataset_dir,
            train_ratio=config.data.train_ratio,
            valid_ratio=config.data.valid_ratio,
            test_ratio=config.data.test_ratio,
            random_seed=config.data.random_seed,
            mock_run=mock_run,
            mock_fraction=0.1,
        )
        for directory in output_dir:
            manifest_path = Path(directory) / "incremental_rubrics.json"
            if manifest_path.exists() and (
                config.training.resume
                or config.training.resume_from
                or config.training.test_only
            ):
                if json.loads(manifest_path.read_text()) != dataset.incorub_manifest:
                    raise ValueError(
                        "Incremental rubric layout or student splits differ from the saved run."
                    )
            manifest_path.write_text(
                json.dumps(dataset.incorub_manifest, indent=2) + "\n"
            )

    if _is_llmkt(config):
        logger.info("=" * 60)
        logger.info("LLMKT: skipping prerequisite construction and training")
        logger.info("=" * 60)
        _, _, test_loader = build_dataloaders(
            dataset,
            device=config.training.device,
            max_time_steps=config.data.max_time_steps,
            batch_size=config.training.batch_size,
            train_ratio=config.data.train_ratio,
            valid_ratio=config.data.valid_ratio,
            test_ratio=config.data.test_ratio,
            random_seed=config.data.random_seed,
            shuffle_train=False,
            data_dir=dataset_dir,
            mock_run=mock_run,
            mock_fraction=0.1,
        )
        from .evaluation.llm_evaluator import LLMKTEvaluator

        timer = ExperimentTimer(output_dir[0], config.training.device)
        timer.reset("training_validation", "testing")
        timer.record("training_validation", 0.0)
        with timer.measure("testing"):
            evaluator = LLMKTEvaluator(
                config,
                output_dir=str(output_dir[0]),
            )
            evaluator.setup()
            evaluator.evaluate(test_loader)
            evaluator.save_metrics()
            evaluator.save_predictions()
        logger.info("LLMKT pipeline complete.")
        return

    # ---- Step 1: Q-matrix ------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1: Constructing Q-matrix, skill graph, and priors")
    logger.info("=" * 60)
    qmatrix, skill_graph, priors = step1_construct_prerequisites(
        config,
        dataset,
        dataset_dir=dataset_dir,
    )

    # ---- Step 2: Build data loaders ---------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 2.1: Building dataloaders")
    logger.info("=" * 60)
    train_loader, valid_loader, test_loader = build_dataloaders(
        dataset,
        device=config.training.device,
        max_time_steps=config.data.max_time_steps,
        batch_size=config.training.batch_size,
        train_ratio=config.data.train_ratio,
        valid_ratio=config.data.valid_ratio,
        test_ratio=config.data.test_ratio,
        random_seed=config.data.random_seed,
        shuffle_train=config.training.shuffle_train,
        data_dir=dataset_dir,
        mock_run=mock_run,
        mock_fraction=0.1,
    )

    for midx, model_name in enumerate(model_names):
        logger.info("=" * 60)
        logger.info("STEP 2.2: Building %s model", model_name)
        logger.info("=" * 60)
        model = build_model(
            model_name,
            config,
            dataset,
            qmatrix,
            skill_graph,
            priors,
        )
        logger.info("%s model built successfully.", model_name)

        model_output_dir = output_dir[midx]
        timer = ExperimentTimer(model_output_dir, config.training.device)
        if config.training.test_only:
            timer.reset("testing")
        else:
            timer.reset("training_validation", "testing", "code_generation_testing")

        # ---- Trainer/evaluator path --------------------------------------
        wants_checkpoint = (
            bool(config.training.resume)
            or bool(config.training.resume_from)
            or bool(config.training.test_only)
        )
        resume_checkpoint = None
        if wants_checkpoint:
            resume_checkpoint = _resolve_resume_checkpoint(
                model_output_dir,
                resume_from=config.training.resume_from,
                required=bool(config.training.test_only or config.training.resume_from),
            )

        # ---- Step 3: Training ---------------------------------------------
        if config.training.test_only:
            logger.info("=" * 60)
            logger.info("STEP 3: Loading %s checkpoint for test-only run", model_name)
            logger.info("=" * 60)
            timer.start("testing")
            trainer = build_trainer(config, model, output_dir=model_output_dir)
            trainer.set_runtime_context(
                train_loader=train_loader,
                valid_loader=valid_loader,
                data_dir=dataset_dir,
                mock_run=mock_run,
            )
            trainer.setup()
            if hasattr(trainer, "_answer_likelihood_skills"):
                trainer._answer_likelihood_skills = list(dataset.skills)
            if resume_checkpoint is None:
                raise FileNotFoundError(
                    f"test_only=True requires a checkpoint in {model_output_dir} "
                    "or config.training.resume_from."
                )
            trainer.load_checkpoint(resume_checkpoint)
        else:
            logger.info("=" * 60)
            logger.info("STEP 3: Training %s", model_name)
            logger.info("=" * 60)
            timer.start("training_validation")
            trainer = step3_train(
                config,
                train_loader,
                model,
                valid_loader=valid_loader,
                output_dir=model_output_dir,
                skills=dataset.skills,
                resume_from=resume_checkpoint,
                data_dir=dataset_dir,
                mock_run=mock_run,
            )
            trainer.save_history()
        timer.stop()

        # ---- Step 4: Evaluation ------------------------------------------
        logger.info("=" * 60)
        logger.info("STEP 4: Evaluating %s", model_name)
        logger.info("=" * 60)
        with timer.measure("testing"):
            evaluator = step4_evaluate(
                config,
                test_loader,
                model,
                trainer=trainer,
                output_dir=model_output_dir,
            )
            evaluator.save_metrics()
            evaluator.save_predictions()
            model.save_parameters(model_output_dir)

    # ---- Pipeline complete ------------------------------------------------
    logger.info("Pipeline complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the command-line interface (kept for existing callers)."""
    from .cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
