"""
Configuration module for the LIBKT project.

Defines all hyper-parameters and experiment settings via dataclasses so that
they can be serialized to and from JSON.
"""

from __future__ import annotations

import json
import math
from numbers import Real
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


def _normalise_gpu_ids(value: Any) -> list[int] | None:
    """Normalise GPU id config values from JSON-friendly forms."""
    if value is None:
        return None

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        parts = [part.strip() for part in stripped.split(",")]
    elif isinstance(value, int):
        parts = [value]
    else:
        parts = list(value)

    gpu_ids: list[int] = []
    for part in parts:
        if isinstance(part, str):
            part = part.strip().removeprefix("cuda:")
            if not part:
                continue
        gpu_ids.append(int(part))

    return gpu_ids or None


def _normalise_gpu_memory_utilization(value: Any) -> float | None:
    """Accept either vLLM fractions (0.85) or percentages (85)."""
    if value is None:
        return None

    utilization = float(value)
    if utilization > 1.0:
        if utilization > 100.0:
            raise ValueError(
                "vLLM GPU memory utilization must be in (0, 1] or (0, 100]."
            )
        utilization /= 100.0

    if utilization <= 0.0 or utilization > 1.0:
        raise ValueError("vLLM GPU memory utilization must be in (0, 1] or (0, 100].")
    return utilization


def _normalise_llm_gpu_mode(value: Any) -> str:
    """Normalise aliases for how LLM GPUs are allocated."""
    mode = str(value or "separate").strip().lower().replace("-", "_")
    aliases = {
        "separate": "separate",
        "rest": "separate",
        "exclude_first": "separate",
        "dbn_first_llm_rest": "separate",
        "shared": "shared",
        "all": "shared",
        "include_first": "shared",
        "dbn_first_llm_all": "shared",
    }
    if mode not in aliases:
        raise ValueError("training.llm_gpu_mode must be one of 'separate' or 'shared'.")
    return aliases[mode]


def _normalise_optional_str_list(value: Any) -> list[str] | None:
    """Normalise optional comma-separated/list string configuration values."""
    if value is None:
        return None

    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
    else:
        parts = [str(part).strip() for part in value]

    return [part for part in parts if part] or None


# ---------------------------------------------------------------------------
# Data configuration
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    """Paths and split settings for the dataset.

    Attributes:
        data_path:       Path to the JSON dataset file.
        train_ratio:     Fraction of students used for training.
        valid_ratio:     Fraction of students used for validation.
        test_ratio:      Fraction of students used for testing.
        random_seed:     Seed used for the student-level split.
        max_time_steps:  Maximum number of time steps T to consider per student.
        filter_uninformative:
                         Whether to remove questions whose observed rubric-score
                         vectors are identical for every response.
    """

    data_path: str | None = None
    train_ratio: float = 0.8
    valid_ratio: float = 0.1
    test_ratio: float = 0.1
    random_seed: int = 42
    max_time_steps: int = -1  # -1 means no truncation
    filter_uninformative: bool = True


# ---------------------------------------------------------------------------
# Emission parameterisation
# ---------------------------------------------------------------------------


def validate_observation_epsilon(value: object) -> float:
    """Validate a manually specified symmetric rubric-grading flip rate."""
    if value is None:
        raise ValueError("LIBKT-noisy requires an explicit dbn.emission.epsilon.")
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("dbn.emission.epsilon must be a number in [0, 0.5].")
    epsilon = float(value)
    if not math.isfinite(epsilon) or not 0.0 <= epsilon <= 0.5:
        raise ValueError("dbn.emission.epsilon must be finite and in [0, 0.5].")
    return epsilon


@dataclass
class EmissionConfig:
    """Hyper-parameters for the 4PL-style emission model.

    Attributes:
        init_discrimination:  Initial value for discrimination param ``a``.
        init_difficulty:      Initial value for difficulty param ``b``.
        init_guessing:        Initial value for guessing param ``c``.
        init_slipping:        Initial value for slipping param ``d``.
        epsilon:              Fixed symmetric grading-noise rate. Required
                              explicitly when selecting LIBKT-noisy.
    """

    init_discrimination: float | None = None
    init_difficulty: float | None = None
    init_guessing: float | None = None
    init_slipping: float | None = None
    epsilon: float | None = None

    def __post_init__(self) -> None:
        if self.epsilon is not None:
            self.epsilon = validate_observation_epsilon(self.epsilon)

    @classmethod
    def from_dict(cls, data: dict) -> EmissionConfig:
        return cls(
            init_discrimination=data.get("init_discrimination", None),
            init_difficulty=data.get("init_difficulty", None),
            init_guessing=data.get("init_guessing", None),
            init_slipping=data.get("init_slipping", None),
            epsilon=data.get("epsilon", None),
        )


# ---------------------------------------------------------------------------
# Transition parameterisation
# ---------------------------------------------------------------------------


@dataclass
class TransitionConfig:
    """Hyper-parameters for the reparameterised skill-transition model.

    Attributes:
        init_beta:   Initial base learning rate β_n.
        init_eta:    Initial base forgetting rate η_n.
        init_gamma:  Initial penalty rate γ_{kn}.
    """

    init_prior: float | None = None
    init_beta: float | None = None
    init_eta: float | None = None
    init_gamma: float | None = None

    @classmethod
    def from_dict(cls, data: dict) -> TransitionConfig:
        return cls(
            init_prior=data.get("init_prior", None),
            init_beta=data.get("init_beta", None),
            init_eta=data.get("init_eta", None),
            init_gamma=data.get("init_gamma", None),
        )


# ---------------------------------------------------------------------------
# DBN / probabilistic-circuit configuration
# ---------------------------------------------------------------------------


@dataclass
class DBNConfig:
    """Parameters that control the construction of the DBN circuit.

    Attributes:
        emission: EmissionConfig
        transition: TransitionConfig
    """

    prior_construction_method: str = "default"  # "default" | "embeddings"
    emission: EmissionConfig = field(default_factory=EmissionConfig)
    transition: TransitionConfig = field(default_factory=TransitionConfig)

    @classmethod
    def from_dict(cls, data: dict) -> DBNConfig:
        return cls(
            prior_construction_method=data.get("prior_construction_method", "default"),
            emission=EmissionConfig.from_dict(data.get("emission", {})),
            transition=TransitionConfig.from_dict(data.get("transition", {})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> DBNConfig:
        """Load from a JSON file."""
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ---------------------------------------------------------------------------
# LLM configuration
# ---------------------------------------------------------------------------


@dataclass
class LLMConfig:
    """Settings for phase-specific LLM integrations.

    Attributes:
        mode:                 Answer likelihood scoring mode ("genprob",
                              "verbose", "byskill", or "byskillv2").
        model_name:           Model identifier or local path.
        backend:              ``"vllm"`` for deployed/local vLLM,
                              ``"openai"`` for the OpenAI Responses API, or
                              ``"anthropic"`` for the Claude Messages API.
        llm_base_url:         Optional base URL override for the selected backend.
        max_tokens:           Max tokens for generation requests.
        max_model_len:        Optional maximum model context length for vLLM.
        reasoning_parser:     vLLM parser name, ``"auto"`` for Gemma 4/Qwen3
                              detection, or ``"none"``/null to disable parsing.
        enable_thinking:      Optional thinking-mode override. Recognized
                              reasoning models default to enabled.
        chat_template_kwargs: Extra vLLM chat-template settings. An explicit
                              ``enable_thinking`` field takes precedence.
        temperature:          Sampling temperature when scoring.
        batch_size:           Batch size for LLM calls.
        num_previous_timesteps:
                              Number of prior student time steps included in an
                              LLMKT prompt. ``-1`` includes the full history.
        cache_only:           Reuse the answer-likelihood cache without
                              starting or calling an LLM backend.
        vllm_gpu_ids:         CUDA GPU ids exposed when this process launches
                              a vLLM server.
        vllm_gpu_memory_utilization:
                              Fraction of each GPU's memory vLLM may use. JSON
                              configs may specify either a fraction (0.85) or a
                              percentage (85).
        vllm_tensor_parallel_size:
                              Optional tensor-parallel size for vLLM. If unset
                              and multiple vLLM GPUs are selected, the launcher
                              uses the number of selected GPUs.
        finetune_frequency:   Run LLM finetuning every *n* EM optimization
                              epochs when ``finetune`` is enabled.
        finetune_num_trajectories_per_student:
                              Optional number of current-epoch E-step
                              trajectories to keep per student for LLM SFT
                              data. When unset, all sampled trajectories are
                              kept.
    """

    # "genprob" | "verbose" | "byskill" | "byskillv2" | "nonllm"
    mode: str = "nonllm"
    model_name: str = ""
    backend: str = "vllm"
    llm_base_url: str = ""
    max_tokens: int = 512
    max_model_len: int | None = None
    temperature: float | None = None
    batch_size: int | None = None
    num_previous_timesteps: int = -1
    cache_only: bool = False
    vllm_gpu_ids: list[int] | None = None
    vllm_gpu_memory_utilization: float | None = None
    vllm_tensor_parallel_size: int | None = None
    reasoning_parser: str | None = "auto"
    enable_thinking: bool | None = None
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    finetune: bool = False
    finetune_frequency: int = 1
    finetune_num_train_epochs: float = 1.0
    finetune_learning_rate: float = 2e-4
    finetune_batch_size: int = 1
    finetune_gradient_accumulation_steps: int = 1
    finetune_max_seq_length: int = 2048
    finetune_mixed_precision: str = "no"
    finetune_torch_dtype: str = "auto"
    finetune_output_dir: str = "llm_finetune"
    finetune_max_examples: int | None = None
    finetune_num_trajectories_per_student: int | None = None
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] | None = None
    lora_bias: str = "none"
    vllm_lora_max_rank: int | None = None
    active_lora_adapter_path: str | None = None
    active_lora_model_name: str | None = None
    openai_api_key_env: str = "OPENAI_API_KEY"
    openai_timeout: float = 120.0
    openai_max_retries: int = 3
    openai_text_verbosity: str = "low"
    openai_reasoning_effort: str = "high"
    openai_reasoning_mode: str = "pro"
    openai_reasoning_summary: str = "auto"
    openai_store: bool = True
    openai_include: list[str] = field(default_factory=list)
    anthropic_api_key_env: str = "ANTHROPIC_API_KEY"
    anthropic_timeout: float = 120.0
    anthropic_max_retries: int = 3

    def __post_init__(self) -> None:
        backend_aliases = {"api": "openai", "local": "vllm", "claude": "anthropic"}
        self.backend = backend_aliases.get(
            str(self.backend).strip().lower(),
            str(self.backend).strip().lower(),
        )
        if self.backend not in {"vllm", "openai", "anthropic"}:
            raise ValueError(
                "LLM backend must be 'vllm', 'openai', or 'anthropic'; "
                f"got {self.backend!r}."
            )
        if self.reasoning_parser is not None and not isinstance(
            self.reasoning_parser, str
        ):
            raise TypeError("LLM reasoning_parser must be a string or null.")
        if self.enable_thinking is not None and not isinstance(
            self.enable_thinking, bool
        ):
            raise TypeError("LLM enable_thinking must be a boolean or null.")
        if not isinstance(self.chat_template_kwargs, dict):
            raise TypeError("LLM chat_template_kwargs must be an object.")
        if "enable_thinking" in self.chat_template_kwargs and not isinstance(
            self.chat_template_kwargs["enable_thinking"], bool
        ):
            raise TypeError("chat_template_kwargs.enable_thinking must be a boolean.")
        self.chat_template_kwargs = dict(self.chat_template_kwargs)
        self.openai_api_key_env = str(self.openai_api_key_env)
        self.openai_timeout = float(self.openai_timeout)
        self.openai_max_retries = int(self.openai_max_retries)
        self.openai_text_verbosity = str(self.openai_text_verbosity)
        self.openai_reasoning_effort = str(self.openai_reasoning_effort)
        self.openai_reasoning_mode = str(self.openai_reasoning_mode)
        self.openai_reasoning_summary = str(self.openai_reasoning_summary)
        self.openai_store = bool(self.openai_store)
        self.openai_include = [str(value) for value in (self.openai_include or [])]
        self.anthropic_api_key_env = str(self.anthropic_api_key_env)
        self.anthropic_timeout = float(self.anthropic_timeout)
        self.anthropic_max_retries = int(self.anthropic_max_retries)
        if self.max_model_len is not None:
            self.max_model_len = int(self.max_model_len)
            if self.max_model_len < 1:
                raise ValueError("LLM max_model_len must be >= 1.")
        self.num_previous_timesteps = int(self.num_previous_timesteps)
        if self.num_previous_timesteps < -1:
            raise ValueError(
                "generation_llm.num_previous_timesteps must be -1 or >= 0."
            )
        self.vllm_gpu_ids = _normalise_gpu_ids(self.vllm_gpu_ids)
        self.vllm_gpu_memory_utilization = _normalise_gpu_memory_utilization(
            self.vllm_gpu_memory_utilization
        )
        if self.vllm_tensor_parallel_size is not None:
            self.vllm_tensor_parallel_size = int(self.vllm_tensor_parallel_size)
        self.finetune = bool(self.finetune)
        self.cache_only = bool(self.cache_only)
        self.finetune_frequency = int(self.finetune_frequency)
        if self.finetune_frequency < 1:
            raise ValueError("likelihood_llm.finetune_frequency must be >= 1.")
        self.finetune_num_train_epochs = float(self.finetune_num_train_epochs)
        self.finetune_learning_rate = float(self.finetune_learning_rate)
        self.finetune_batch_size = int(self.finetune_batch_size)
        self.finetune_gradient_accumulation_steps = int(
            self.finetune_gradient_accumulation_steps
        )
        self.finetune_max_seq_length = int(self.finetune_max_seq_length)
        self.finetune_mixed_precision = str(self.finetune_mixed_precision)
        self.finetune_torch_dtype = str(self.finetune_torch_dtype)
        self.finetune_output_dir = str(self.finetune_output_dir)
        if self.finetune_max_examples is not None:
            self.finetune_max_examples = int(self.finetune_max_examples)
        if self.finetune_num_trajectories_per_student is not None:
            self.finetune_num_trajectories_per_student = int(
                self.finetune_num_trajectories_per_student
            )
            if self.finetune_num_trajectories_per_student < 1:
                raise ValueError(
                    "likelihood_llm.finetune_num_trajectories_per_student "
                    "must be >= 1."
                )
        self.lora_r = int(self.lora_r)
        self.lora_alpha = int(self.lora_alpha)
        self.lora_dropout = float(self.lora_dropout)
        self.lora_target_modules = _normalise_optional_str_list(
            self.lora_target_modules
        )
        self.lora_bias = str(self.lora_bias)
        if self.vllm_lora_max_rank is not None:
            self.vllm_lora_max_rank = int(self.vllm_lora_max_rank)
        if self.active_lora_adapter_path and not self.active_lora_model_name:
            self.active_lora_model_name = (
                f"libkt_lora_{Path(self.active_lora_adapter_path).name}"
            )

    @classmethod
    def from_dict(cls, data: dict) -> "LLMConfig":
        """Construct from a plain dictionary with backend alias support."""
        values = dict(data)

        for alias in ("openai_base_url", "anthropic_base_url"):
            if alias in values and "llm_base_url" not in values:
                values["llm_base_url"] = values.pop(alias)
            else:
                values.pop(alias, None)

        for alias in ("gpu_ids", "gpus", "cuda_devices"):
            if alias in values and "vllm_gpu_ids" not in values:
                values["vllm_gpu_ids"] = values.pop(alias)
            else:
                values.pop(alias, None)

        memory_aliases = (
            "gpu_memory_utilization",
            "gpu_memory_percentage",
            "memory_percentage",
            "vllm_memory_percentage",
        )
        for alias in memory_aliases:
            if alias in values and "vllm_gpu_memory_utilization" not in values:
                values["vllm_gpu_memory_utilization"] = values.pop(alias)
            else:
                values.pop(alias, None)

        if (
            "tensor_parallel_size" in values
            and "vllm_tensor_parallel_size" not in values
        ):
            values["vllm_tensor_parallel_size"] = values.pop("tensor_parallel_size")
        else:
            values.pop("tensor_parallel_size", None)

        if "finetuning_frequency" in values and "finetune_frequency" not in values:
            values["finetune_frequency"] = values.pop("finetuning_frequency")
        else:
            values.pop("finetuning_frequency", None)

        values["vllm_gpu_ids"] = _normalise_gpu_ids(values.get("vllm_gpu_ids", None))
        values["vllm_gpu_memory_utilization"] = _normalise_gpu_memory_utilization(
            values.get("vllm_gpu_memory_utilization", None)
        )
        if values.get("vllm_tensor_parallel_size", None) is not None:
            values["vllm_tensor_parallel_size"] = int(
                values["vllm_tensor_parallel_size"]
            )
        values["lora_target_modules"] = _normalise_optional_str_list(
            values.get("lora_target_modules", None)
        )

        return cls(**values)


# ---------------------------------------------------------------------------
# Code-grading LLM configuration
# ---------------------------------------------------------------------------


@dataclass
class GradingLLMConfig(LLMConfig):
    """Settings for an LLM that grades code.

    ``ExperimentConfig.grading_llm`` grades CodeWorkout train/validation
    submissions during dataset loading. ``ExperimentConfig.test_grading_llm``
    grades generated code during held-out evaluation.

    ``backend="vllm"`` uses LIBKT's normal vLLM integration: a non-empty
    ``llm_base_url`` calls a deployed vLLM API, while an empty URL loads the
    model locally. ``backend="openai"`` uses the OpenAI Responses API and
    reads its credential from ``openai_api_key_env``. ``backend="anthropic"``
    uses Claude's Messages API and reads ``anthropic_api_key_env``.

    The subclass is retained as a semantic marker for grading phases. Backend
    settings live on :class:`LLMConfig` because construction and code generation
    can use the same API or vLLM integrations.
    """


# ---------------------------------------------------------------------------
# Q-matrix construction
# ---------------------------------------------------------------------------


@dataclass
class QMatrixConfig:
    """Configuration for the automated Q-matrix construction.

    Attributes:
        construction_method:  How to build the Q-matrix.  One of:

                              * ``"predefined"``  — load directly from dataset
                                metadata (``QMatrix.predefined_path``).
                              * ``"prompts"``     — query the LLM with pairwise
                                rubric-skill True/False prompts.
                              * ``"embeddings"``  — construct from LLM embeddings
                                (uses vLLM).

        predefined_path:  Path to the predefined Q-matrix (CSV / JSON).
        threshold:        Cosine-similarity threshold for binarising the
                          soft Q-matrix.
    """

    construction_method: str = "predefined"  # "predefined" | "prompts" | "embeddings"
    predefined_path: Optional[str] = None
    threshold: float = 0.5

    @classmethod
    def from_dict(cls, data: dict) -> "QMatrixConfig":
        """Construct from a plain dictionary.

        Accepts both the new ``construction_method`` key and the legacy
        ``use_predefined`` boolean for backward compatibility.
        """
        if "construction_method" in data:
            method = data["construction_method"]
        elif "use_predefined" in data:
            # Legacy mapping: True → predefined, False → embeddings
            method = "predefined" if data["use_predefined"] else "embeddings"
        else:
            method = "predefined"
        return cls(
            construction_method=method,
            predefined_path=data.get("predefined_path", None),
            threshold=data.get("threshold", 0.5),
        )


@dataclass
class SkillGraphConfig:
    """Configuration for the automated Skill Graph construction.

    Attributes:
        construction_method:  How to build the skill graph.  One of:

                              * ``"predefined"``  — load directly from dataset
                                metadata (``Skill.prerequisites`` field).
                              * ``human``       — use the human-annotated skill graph.
                              * ``"prompts"``     — query the LLM with pairwise
                                True/False prompts through the configured LLM.
                              * ``"embeddings"``  — embed each skill and
                                threshold cosine similarity (uses vLLM).

        threshold:            Cosine-similarity threshold used by the
                              ``"embeddings"`` method.
    """

    construction_method: str = (
        "predefined"  # "predefined" | "prompts" | "embeddings" | "human"
    )
    threshold: float = 0.5

    @classmethod
    def from_dict(cls, data: dict) -> "SkillGraphConfig":
        """Construct from a plain dictionary.

        Accepts both the new ``construction_method`` key and the legacy
        ``use_predefined`` boolean for backward compatibility.
        """
        if "construction_method" in data:
            method = data["construction_method"]
        elif "use_predefined" in data:
            # Legacy mapping: True → predefined, False → embeddings
            method = "predefined" if data["use_predefined"] else "embeddings"
        else:
            method = "predefined"
        return cls(
            construction_method=method,
            threshold=data.get("threshold", 0.5),
        )


# ---------------------------------------------------------------------------
# Training / inference
# ---------------------------------------------------------------------------


def _normalise_update_qmatrix(value: str | bool | None) -> str:
    """Normalize current and legacy Q-matrix update settings."""
    if value is None or value is False:
        return "none"
    if value is True:
        return "gradient"
    mode = str(value).strip().lower()
    if mode not in {"none", "gradient", "llm"}:
        raise ValueError(
            "training.update_qmatrix must be one of 'none', 'gradient', or "
            f"'llm'; got {value!r}."
        )
    return mode


@dataclass
class TrainingConfig:
    """Training loop hyper-parameters.

    Attributes:
        seed:               Random seed.
        num_epochs:         Number of epochs.
        test_num_epochs:    Number of epochs for testing phase.
        learning_rate:      Step-size for mini-batch.
        learning_rate_decay_gamma:
                    Multiplicative LR decay factor applied each epoch.
        test_learning_rate: Step-size for mini-batch.
        test_learning_rate_decay_gamma:
                    Multiplicative LR decay factor during evaluation
                    adaptation loops.
        batch_size:         Mini-batch size (number of student sequences).
        models:             Comma-separated model names, including ``DBKT_tau``
                            and ``IRT_tau`` for student-specific
                            trainable solution rationality (use method ``MLE``).
        method:             Optimisation/evaluation method (for example,
                            ``"MLE"``, ``"EM"``, or ``"LLMKT"``).
        device:             PyTorch device string (e.g. ``"cuda:0"`` or ``"cpu"``).
        gpu_ids:            Optional list of CUDA GPU ids used for this
                            experiment. When provided, the DBN is placed on
                            the first id.
        llm_gpu_mode:       For multi-GPU runs, ``"separate"`` assigns vLLM to
                            the remaining GPUs; ``"shared"`` exposes the full
                            list to vLLM so it can also use the first GPU.
        log_every:          Log metrics every *n* epochs.
        patience:           Early-stopping patience (0 = disabled).
        validation_epoch:
                    First epoch at which validation is evaluated.
        validation_patience:
                    Patience counted on validation metric non-improvement.
        validation_metric:  Metric name used for early stopping (default: ``"auc"``).
        validation_min_delta:
                    Minimum metric change required to count as improvement.
        update_qmatrix:      Q-matrix update mode: ``"none"`` keeps the
                    initialized matrix fixed, ``"gradient"`` trains it as an
                    emission loading parameter, and ``"llm"`` revises it
                    after validation from skill/rubric correlations.
        em_num_particles:   Number of particles for approximate posterior
                            trajectory sampling.
        em_resample_threshold:
                            ESS threshold ratio for particle resampling.
        em_emission_chunk_elements:
                            Approximate emission temporary tensor element
                            budget before splitting over time.
        em_transition_chunk_elements:
                            Approximate transition temporary tensor element
                            budget before splitting over time.
        solution_rationality_init:
                            Initial positive softmax rationality used by the
                            solution-choice model, including each student's
                            rationality in the ``_tau`` baselines.
        include_testcase_scores:
                    Whether CodeWorkout's individual binary testcase results
                    are included as additional training/evaluation targets.
                    Existing unprefixed metrics continue to describe
                    semantic-rubric predictions only.
        include_rubrics:
                    Whether LLMKT can use rubrics and predict mastery, solutions,
                    and rubric scores. If false, history uses overall scores,
                    prompts only request code, and only generated code is scored.
        checkpoint_every:
                    Save a training checkpoint every *n* epochs (0 = disabled).
        resume:     Whether to resume from the latest checkpoint in the output
                    directory when one exists.
        resume_from:
                    Explicit checkpoint file or run directory to resume from.
        test_only:  Load a checkpoint and run only the testing/evaluation phase.
    """

    seed: int = 42
    num_epochs: int = 200
    test_num_epochs: int = 100
    learning_rate: float = 0.1
    learning_rate_decay_gamma: float = 0.98
    test_learning_rate: float = 0.1
    test_learning_rate_decay_gamma: float = 0.98
    batch_size: int = 64
    shuffle_train: bool = True
    models: str | None = None
    method: str = "MLE"
    device: str = "cpu"
    gpu_ids: list[int] | None = None
    llm_gpu_mode: str = "shared"
    log_every: int = 5
    patience: int = 20
    validation_epoch: int = 5
    validation_patience: int = 15
    validation_metric: str = "auc"
    validation_min_delta: float = 0.0
    update_qmatrix: str = "none"  # "none" | "gradient" | "llm"
    em_num_particles: int = 96
    em_resample_threshold: float = 0.5
    em_emission_chunk_elements: int = 5_000_000
    em_transition_chunk_elements: int = 5_000_000
    solution_rationality_init: float = 1.0
    include_testcase_scores: bool = False
    include_rubrics: bool = True
    checkpoint_every: int = 10
    resume: bool = False
    resume_from: Optional[str] = None
    test_only: bool = False

    def __post_init__(self) -> None:
        if str(self.method).strip().lower().replace("_", "-") == "libkt-noisy":
            if (
                self.models
                and str(self.models).strip().lower().replace("_", "-") != "libkt-noisy"
            ):
                raise ValueError(
                    "training.method='LIBKT-noisy' cannot select other training.models."
                )
            self.models = "LIBKT-noisy"
            self.method = "EM-Approx-V2"
        self.gpu_ids = _normalise_gpu_ids(self.gpu_ids)
        self.llm_gpu_mode = _normalise_llm_gpu_mode(self.llm_gpu_mode)
        self.update_qmatrix = _normalise_update_qmatrix(self.update_qmatrix)
        self.solution_rationality_init = float(self.solution_rationality_init)
        if not isinstance(self.include_testcase_scores, bool):
            raise TypeError("training.include_testcase_scores must be a boolean.")
        if not isinstance(self.include_rubrics, bool):
            raise TypeError("training.include_rubrics must be a boolean.")
        if self.solution_rationality_init <= 0.0:
            raise ValueError("training.solution_rationality_init must be > 0.")

    @classmethod
    def from_dict(cls, data: dict) -> "TrainingConfig":
        values = dict(data)
        for alias in ("gpus", "cuda_devices"):
            if alias in values and "gpu_ids" not in values:
                values["gpu_ids"] = values.pop(alias)
            else:
                values.pop(alias, None)
        values["gpu_ids"] = _normalise_gpu_ids(values.get("gpu_ids", None))
        values["llm_gpu_mode"] = _normalise_llm_gpu_mode(
            values.get("llm_gpu_mode", "separate")
        )
        return cls(**values)


# ---------------------------------------------------------------------------
# Top-level experiment config
# ---------------------------------------------------------------------------


@dataclass
class ExperimentConfig:
    """Aggregates every sub-configuration for a single experiment run.

    Usage::

        cfg = ExperimentConfig.from_json("configs/experiment_01.json")
    """

    exp_name: str
    data: DataConfig = field(default_factory=DataConfig)
    dbn: DBNConfig = field(default_factory=DBNConfig)
    likelihood_llm: LLMConfig = field(default_factory=LLMConfig)
    generation_llm: LLMConfig = field(default_factory=LLMConfig)
    grading_llm: GradingLLMConfig = field(default_factory=GradingLLMConfig)
    test_grading_llm: GradingLLMConfig = field(default_factory=GradingLLMConfig)
    construction_llm: LLMConfig = field(default_factory=LLMConfig)
    skill_graph: SkillGraphConfig = field(default_factory=SkillGraphConfig)
    qmatrix: QMatrixConfig = field(default_factory=QMatrixConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self) -> None:
        models = [
            token.lower().replace("_", "").replace("-", "").replace(" ", "")
            for token in str(self.training.models or "").split(",")
        ]
        if "libktnoisy" in models:
            validate_observation_epsilon(self.dbn.emission.epsilon)
            if str(self.training.method).strip().lower() == "llmkt":
                raise ValueError(
                    "LIBKT-noisy cannot use training.method='LLMKT'; use 'EM-Approx-V2'."
                )
            if str(self.likelihood_llm.mode).lower() != "nonllm":
                raise ValueError("LIBKT-noisy requires likelihood_llm.mode='nonllm'.")

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Recursively convert to a plain dictionary."""
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        """Persist to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> ExperimentConfig:
        """Construct from a nested dictionary.

        Key aliases (for backward compatibility):

        * ``"llm"`` and ``"likelihood_llm"`` are both accepted for the
          likelihood / scoring LLM.  ``"likelihood_llm"`` takes precedence.
        * ``"generation_llm"`` is optional.  Older configs fall back to a
          separate copy of the resolved likelihood LLM config.
        * ``"construction_llm"`` is optional.  When absent it falls back to
          the resolved likelihood LLM config.
        * ``"grading_llm"`` is optional.  When absent it falls back to the
          resolved generation LLM config for compatibility with older files.
        * ``"test_grading_llm"`` is optional.  When absent it falls back to a
          separate copy of the resolved grading LLM config.  Generated-code
          evaluation uses this config rather than ``"grading_llm"``.
        """
        # Resolve likelihood LLM — accept both old and new key names
        raw_likelihood = d.get("likelihood_llm") or d.get("llm") or {}
        likelihood_llm = LLMConfig.from_dict(raw_likelihood)

        # Code generation is independent from answer-likelihood scoring. Old
        # configs used likelihood_llm for both jobs, so preserve that behavior
        # with a distinct config object when generation_llm is absent.
        raw_generation = d.get("generation_llm") or raw_likelihood
        generation_llm = LLMConfig.from_dict(raw_generation)

        # The training grader provides CodeWorkout train/validation labels.
        # Its backend chooses OpenAI Responses or vLLM; vLLM uses llm_base_url
        # when deployed and loads locally when the URL is empty.
        raw_grading = d.get("grading_llm") or raw_generation
        grading_llm = GradingLLMConfig.from_dict(raw_grading)

        # Test-time generated-code grading can use a separate service/model.
        # Older configs have only grading_llm, so retain their behavior with a
        # distinct config object rather than sharing mutable state.
        raw_test_grading = d.get("test_grading_llm") or raw_grading
        test_grading_llm = GradingLLMConfig.from_dict(raw_test_grading)

        # Resolve construction LLM — falls back to likelihood_llm if absent
        raw_construction = d.get("construction_llm") or raw_likelihood
        construction_llm = LLMConfig.from_dict(raw_construction)

        return cls(
            exp_name=d.get("exp_name", ""),
            data=DataConfig(**d.get("data", {})),
            dbn=DBNConfig.from_dict(d.get("dbn", {})),
            likelihood_llm=likelihood_llm,
            generation_llm=generation_llm,
            grading_llm=grading_llm,
            test_grading_llm=test_grading_llm,
            construction_llm=construction_llm,
            skill_graph=SkillGraphConfig.from_dict(d.get("skill_graph", {})),
            qmatrix=QMatrixConfig.from_dict(d.get("qmatrix", {})),
            training=TrainingConfig.from_dict(d.get("training", {})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> ExperimentConfig:
        """Load from a JSON file."""
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
