"""
vLLM Offline Client
===================

Thin wrapper around the vLLM offline `LLM` class for both
**text generation** and **embedding extraction**.

This client loads the LLM model directly into the current process
instead of making HTTP requests to a separate server.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import math
import multiprocessing
import os
from typing import Any, Dict, List, Optional

import torch

from ..config import LLMConfig
from ..utils import torch_gc
from .reasoning import parse_vllm_reasoning, vllm_reasoning_settings
from .usage import offline_token_usage, record_token_usage, recorded_response

logger = logging.getLogger(__name__)

_LLM_CLASS: Any | None = None
_SAMPLING_PARAMS_CLASS: Any | None = None


def _configure_vllm_multiprocessing() -> None:
    """Use spawn for vLLM's CUDA worker processes."""
    previous_method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
    if previous_method != "spawn":
        if previous_method:
            logger.warning(
                "Overriding VLLM_WORKER_MULTIPROC_METHOD=%r with 'spawn' for "
                "offline vLLM CUDA multiprocessing.",
                previous_method,
            )
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    current_method = multiprocessing.get_start_method(allow_none=True)
    if current_method != "spawn":
        multiprocessing.set_start_method("spawn", force=True)


def _load_vllm_classes() -> tuple[Any, Any]:
    """Load vLLM after multiprocessing has been configured."""
    global _LLM_CLASS, _SAMPLING_PARAMS_CLASS
    if _LLM_CLASS is None or _SAMPLING_PARAMS_CLASS is None:
        _configure_vllm_multiprocessing()
        from vllm import LLM, SamplingParams

        _LLM_CLASS = LLM
        _SAMPLING_PARAMS_CLASS = SamplingParams
    return _LLM_CLASS, _SAMPLING_PARAMS_CLASS


class VLLMOfflineClient:
    """Offline client for vLLM, loading the model directly into the current process.

    Parameters:
        config:  LLM configuration (model name, etc.).
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.model = config.model_name
        self.llm = None
        # We can use the tokenizer from vLLM
        self.tokenizer = None
        self.runner_type = "generate"  # Default runner type; can be switched to "pooling" for embeddings
        self._warned_gpu_ids = False

    def __del__(self):
        """Shut down the vLLM server if it was started by this client."""
        self.close()

    def close(self):
        """Release the in-process vLLM engine and cached accelerator memory."""
        llm = getattr(self, "llm", None)
        self.llm = None
        self.tokenizer = None
        if llm is None:
            torch_gc()
            return

        try:
            self._shutdown_vllm_object(llm)
        finally:
            del llm
            self._cleanup_vllm_distributed_state()
            torch_gc()

    @classmethod
    def _shutdown_vllm_object(cls, llm: Any) -> None:
        """Call available vLLM teardown hooks across supported versions."""
        seen_ids: set[int] = set()
        for label, obj in cls._vllm_teardown_objects(llm):
            if obj is None or id(obj) in seen_ids:
                continue
            seen_ids.add(id(obj))
            cls._call_teardown_hook(label, obj)

    @classmethod
    def _vllm_teardown_objects(cls, llm: Any) -> list[tuple[str, Any]]:
        objects: list[tuple[str, Any]] = [("LLM", llm)]
        for attr_path in (
            ("llm_engine",),
            ("engine",),
            ("engine_core",),
            ("llm_engine", "model_executor"),
            ("engine", "model_executor"),
            ("model_executor",),
        ):
            objects.append(
                (".".join(attr_path), cls._resolve_attr_path(llm, attr_path))
            )
        return objects

    @staticmethod
    def _resolve_attr_path(obj: Any, attr_path: tuple[str, ...]) -> Any:
        current = obj
        for attr in attr_path:
            current = getattr(current, attr, None)
            if current is None:
                return None
        return current

    @staticmethod
    def _call_teardown_hook(label: str, obj: Any) -> None:
        for hook_name in ("shutdown", "close"):
            hook = getattr(obj, hook_name, None)
            if not callable(hook):
                continue
            try:
                hook()
                logger.debug("Called vLLM %s.%s().", label, hook_name)
                return
            except Exception as exc:
                logger.debug(
                    "vLLM %s.%s() failed during cleanup: %s",
                    label,
                    hook_name,
                    exc,
                    exc_info=True,
                )

    @staticmethod
    def _cleanup_vllm_distributed_state() -> None:
        """Best-effort cleanup for vLLM's distributed runtime singletons."""
        cleanup_hooks = (
            ("vllm.distributed.parallel_state", "cleanup_dist_env_and_memory"),
            ("vllm.distributed.parallel_state", "destroy_model_parallel"),
            ("vllm.distributed.parallel_state", "destroy_distributed_environment"),
        )
        for module_name, hook_name in cleanup_hooks:
            with contextlib.suppress(Exception):
                hook = getattr(importlib.import_module(module_name), hook_name)
                hook()

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def is_alive(self) -> bool:
        """Return ``True`` since the offline model is loaded in-process."""
        return True

    def _llm_kwargs(self) -> Dict[str, Any]:
        """Return vLLM constructor kwargs from config."""
        kwargs: Dict[str, Any] = {}
        parser_name, _ = vllm_reasoning_settings(self.config)
        if self.runner_type == "generate" and parser_name:
            kwargs["reasoning_parser"] = parser_name

        if self.config.max_model_len is not None:
            kwargs["max_model_len"] = self.config.max_model_len

        if self.config.vllm_gpu_memory_utilization is not None:
            kwargs["gpu_memory_utilization"] = self.config.vllm_gpu_memory_utilization

        tensor_parallel_size = self.config.vllm_tensor_parallel_size
        if (
            tensor_parallel_size is None
            and self.config.vllm_gpu_ids
            and len(self.config.vllm_gpu_ids) > 1
        ):
            tensor_parallel_size = len(self.config.vllm_gpu_ids)
        if tensor_parallel_size is not None:
            kwargs["tensor_parallel_size"] = tensor_parallel_size

        if self.config.vllm_gpu_ids and not self._warned_gpu_ids:
            logger.warning(
                "vLLM offline mode runs in the current Python process, so "
                "vllm_gpu_ids cannot strictly isolate GPUs. Use llm_base_url "
                "to launch a managed vLLM server when exact GPU placement is required."
            )
            self._warned_gpu_ids = True

        return kwargs

    def prepare_runner(self, mode: str = "generate"):
        """Prepare the vLLM runner for the specified mode.

        Parameters:
            mode: One of "generate" or "pooling". Determines which runner to prepare.
        """
        if self.llm is not None and self.runner_type == mode:
            return  # Runner already prepared

        if self.llm is not None:
            self.close()

        LLM, _ = _load_vllm_classes()
        if mode == "generate":
            self.runner_type = "generate"
            # Text generation does not need multimodal encoder profiling.
            self.llm = LLM(
                self.model,
                runner="generate",
                language_model_only=True,
                **self._llm_kwargs(),
            )
            self.tokenizer = self.llm.get_tokenizer()
        elif mode == "pooling":
            self.runner_type = "pooling"
            self.llm = LLM(self.model, runner="pooling", **self._llm_kwargs())
            self.tokenizer = self.llm.get_tokenizer()
        else:
            raise ValueError(f"Unsupported runner mode: {mode}")

    # ------------------------------------------------------------------
    # Chat / completions
    # ------------------------------------------------------------------

    def _response_from_output(self, output: Any, messages: Any = None) -> str:
        text, reasoning_tokens = parse_vllm_reasoning(
            self.config,
            self.tokenizer,
            output,
            messages=messages,
            model_config=getattr(self.llm, "model_config", None),
        )
        usage = offline_token_usage(output)
        usage["reasoning_tokens"] = reasoning_tokens
        return recorded_response(self, text, usage)

    def generate(
        self,
        prompts: str | List[str],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        logprobs: bool = False,
        top_logprobs: int = 5,
        prompt_logprobs: Optional[int] = None,
    ) -> str | List[str]:
        """Generate a completion for the prompt.

        Parameters:
            prompt:        The prompt text.
            max_tokens:    Override for ``config.max_tokens``.
            temperature:   Override for ``config.temperature``.
            logprobs:      Whether to return log-probabilities.
            top_logprobs:  Number of top log-prob entries to return.
            prompt_logprobs:  Number of prompt log-prob entries to return.

        Returns:
            The generated text string.
        """
        _, SamplingParams = _load_vllm_classes()
        sampling_params = SamplingParams(
            max_tokens=max_tokens or self.config.max_tokens,
            temperature=(
                temperature if temperature is not None else self.config.temperature
            ),
            logprobs=top_logprobs if logprobs else None,
            prompt_logprobs=prompt_logprobs,
            **(
                {"skip_special_tokens": False}
                if vllm_reasoning_settings(self.config)[0] and prompt_logprobs is None
                else {}
            ),
        )

        outputs = self.llm.generate(prompts, sampling_params, use_tqdm=False)

        if prompt_logprobs is not None:
            # If prompt_logprobs is requested, return the full output dicts for downstream processing
            for output in outputs:
                record_token_usage(self, offline_token_usage(output))
            return outputs  # type: ignore

        responses = [self._response_from_output(output) for output in outputs]
        if isinstance(prompts, str):
            return responses[0]
        else:
            return responses

    def chat(
        self,
        messages: List[Dict[str, str]] | List[List[Dict[str, str]]],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        logprobs: bool = False,
        top_logprobs: int = 5,
    ) -> str | List[str]:
        """Generate a chat completion.

        Parameters:
            messages:      List of ``{"role": …, "content": …}`` dicts.
            max_tokens:    Override for ``config.max_tokens``.
            temperature:   Override for ``config.temperature``.
            logprobs:      Whether to return log-probabilities.
            top_logprobs:  Number of top log-prob entries.

        Returns:
            A list of generated text strings.
        """
        _, SamplingParams = _load_vllm_classes()
        sampling_params = SamplingParams(
            max_tokens=max_tokens or self.config.max_tokens,
            temperature=(
                temperature if temperature is not None else self.config.temperature
            ),
            logprobs=top_logprobs if logprobs else None,
            **(
                {"skip_special_tokens": False}
                if vllm_reasoning_settings(self.config)[0]
                else {}
            ),
        )

        _, template_kwargs = vllm_reasoning_settings(self.config)
        outputs = self.llm.chat(
            messages,
            sampling_params,
            use_tqdm=False,
            **({"chat_template_kwargs": template_kwargs} if template_kwargs else {}),
        )
        conversations = [messages] if isinstance(messages[0], dict) else messages
        responses = [
            self._response_from_output(output, conversation)
            for output, conversation in zip(outputs, conversations)
        ]
        if isinstance(messages[0], dict):
            return responses[0]
        else:
            return responses

    def chat_template(
        self,
        messages: str | List[str],
        **kwargs,
    ) -> str | List[str]:
        if isinstance(messages, str):
            formatted_messages = [
                {"role": "user", "content": messages},
            ]
        else:
            formatted_messages = []
            for msg in messages:
                formatted_messages.append(
                    [
                        {"role": "user", "content": msg},
                    ]
                )

        return self.chat(formatted_messages, **kwargs)

    def clear_chat(self):
        """Clear chat history."""
        return True

    # ------------------------------------------------------------------
    # Likelihood / log-probability helpers
    # ------------------------------------------------------------------

    def score_continuations(
        self,
        prefixes: List[str],
        continuations: List[str],
    ) -> List[Dict[str, Any]]:
        """Compute continuation log-likelihoods for a batch."""
        if len(prefixes) != len(continuations):
            raise ValueError(
                "prefixes and continuations must have the same length; "
                f"got {len(prefixes)} and {len(continuations)}."
            )
        if not prefixes:
            return []

        results: List[Dict[str, Any] | None] = [None] * len(prefixes)
        pending_indices: List[int] = []
        continuation_tokens: Dict[int, List[str]] = {}

        for idx, continuation in enumerate(continuations):
            if continuation == "":
                results[idx] = self._empty_continuation_stats()
                continue
            pending_indices.append(idx)
            continuation_tokens[idx] = self.tokenizer.tokenize(
                continuation, add_special_tokens=False
            )

        batch_prompts = [prefixes[idx] + continuations[idx] for idx in pending_indices]

        outputs = self.generate(
            batch_prompts,
            max_tokens=1,
            temperature=0.0,
            prompt_logprobs=0,
        )

        for position, out in enumerate(outputs):
            original_idx = pending_indices[position]
            prompt_logprobs = out.prompt_logprobs

            if prompt_logprobs is None:
                raise ValueError(
                    "vLLM did not return any continuation prompt " "log-probabilities."
                )

            # prompt_logprobs is a List[Optional[Dict[int, Logprob]]]
            # The first token is typically None (BOS token). We skip it.
            extracted_logprobs = []
            for logprob_dict in prompt_logprobs[1:]:
                if logprob_dict is None:
                    extracted_logprobs.append(None)
                else:
                    # With prompt_logprobs=0, the dict has exactly one entry
                    logprob_obj = next(iter(logprob_dict.values()))
                    extracted_logprobs.append(logprob_obj.logprob)

            continuation_logprobs = extracted_logprobs[
                -len(continuation_tokens[original_idx]) :
            ]

            if not continuation_logprobs:
                raise ValueError(
                    "vLLM did not return any continuation prompt " "log-probabilities."
                )

            results[original_idx] = self._likelihood_stats_from_token_logprobs(
                continuation_tokens[original_idx],
                continuation_logprobs,
            )

        completed_results: List[Dict[str, Any]] = []
        for result in results:
            if result is None:
                raise RuntimeError("Internal error: missing batch likelihood result.")
            completed_results.append(result)
        return completed_results

    @staticmethod
    def _empty_continuation_stats() -> Dict[str, Any]:
        return {
            "log_likelihood": 0.0,
            "likelihood": 1.0,
            "avg_log_likelihood": 0.0,
            "avg_likelihood": 1.0,
            "num_tokens": 0,
            "token_logprobs": [],
            "tokens": [],
        }

    @staticmethod
    def _likelihood_stats_from_token_logprobs(
        tokens: List[str],
        token_logprobs: List[float | None],
    ) -> Dict[str, Any]:
        if not token_logprobs:
            raise ValueError(
                "vLLM did not return any continuation prompt log-probabilities."
            )
        if any(logprob is None for logprob in token_logprobs):
            raise ValueError(
                "vLLM returned a missing log-probability for a continuation token."
            )

        num_tokens = len(tokens)
        if len(token_logprobs) != num_tokens:
            raise ValueError(
                f"Number of continuation log-probabilities ({len(token_logprobs)}) "
                f"does not match number of continuation tokens ({num_tokens})."
            )

        log_likelihood = sum(token_logprobs)
        avg_log_likelihood = log_likelihood / num_tokens

        return {
            "log_likelihood": log_likelihood,
            "likelihood": math.exp(log_likelihood),
            "avg_log_likelihood": avg_log_likelihood,
            "avg_likelihood": math.exp(avg_log_likelihood),
            "num_tokens": num_tokens,
            "token_logprobs": token_logprobs,
            "tokens": tokens,
        }

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def embed(self, texts: str | List[str], device: str = "cpu") -> torch.Tensor:
        """Request embedding vectors from the offline vLLM model.

        Parameters:
            texts:  A single string or a list of strings.
            device: Device to store the embeddings on.

        Returns:
            A list of embedding vectors (each a torch.Tensor of shape ``(embedding_dim,)`` on *device*).
        """
        if isinstance(texts, str):
            texts = [texts]

        if not (hasattr(self.llm, "embed") or hasattr(self.llm, "encode")):
            raise NotImplementedError(
                "This vLLM version/model does not support offline embeddings. "
                "You might need to initialize LLM with task='embed'."
            )

        outputs = self.llm.embed(texts, use_tqdm=False)

        embeddings = []
        for out in outputs:
            if hasattr(out, "outputs") and hasattr(out.outputs, "data"):
                emb = out.outputs.data
            elif hasattr(out, "outputs") and hasattr(out.outputs, "embedding"):
                emb = out.outputs.embedding
            elif hasattr(out, "outputs") and isinstance(out.outputs, list):
                emb = (
                    out.outputs[0].embedding
                    if hasattr(out.outputs[0], "embedding")
                    else out.outputs[0].data
                )
            else:
                raise ValueError("Could not extract embedding from vLLM output")

            embeddings.append(torch.tensor(emb, dtype=torch.float, device=device))

        return embeddings  # type: ignore
