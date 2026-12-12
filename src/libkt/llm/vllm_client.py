"""
vLLM HTTP client
================

Thin wrapper around the vLLM OpenAI-compatible REST API for both
**text generation** and **embedding extraction**.

The vLLM server is assumed to be running separately (e.g. via
``python -m vllm.entrypoints.openai.api_server --model <name>``).
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
import os
from typing import Any, Dict, List, Optional

import requests
import torch
from transformers import AutoTokenizer

from ..config import LLMConfig
from .usage import LLMResponse, api_token_usage, record_token_usage
from .reasoning import vllm_reasoning_settings
from ..utils import (
    ensure_vllm_server,
    shutdown_server,
    torch_gc,
)

logger = logging.getLogger(__name__)

MAX_WORKERS = os.cpu_count()


class VLLMClient:
    """HTTP client for a running vLLM server.

    Parameters:
        config:  LLM configuration (base URL, model name, etc.).
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.base_url = config.llm_base_url.rstrip("/")
        self.model = self._request_model_name()
        self.vllm_server_process = None
        self._prepared_model = None
        self.runner_type = "generate"  # Default runner type
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.session = requests.Session()

    def __del__(self):
        """Shut down the vLLM server if it was started by this client."""
        self.close()

    def _request_model_name(self) -> str:
        """Return the OpenAI model id to use in requests."""
        return (
            getattr(self.config, "active_lora_model_name", None)
            or self.config.model_name
        )

    def shutdown(self) -> None:
        """Shut down the vLLM server if it was started by this client."""
        if self.vllm_server_process is not None:
            shutdown_server(self.vllm_server_process)
            self.vllm_server_process = None
        self._prepared_model = None
        torch_gc()

    def close(self) -> None:
        """Close HTTP resources and any vLLM server owned by this client."""
        self.shutdown()
        session = getattr(self, "session", None)
        if session is not None:
            session.close()

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def is_alive(self) -> bool:
        """Return ``True`` if the vLLM server is reachable."""
        try:
            resp = self.session.get(f"{self.base_url}/health", timeout=5)
            return resp.status_code == 200
        except requests.ConnectionError:
            return False

    def prepare_runner(self, mode: str = "generate"):
        """Prepare the vLLM runner for the specified mode.

        Parameters:
            mode: One of "generate" or "pooling". Determines which runner to prepare.
        """
        self.model = self._request_model_name()
        if (
            self.vllm_server_process is not None
            and self.runner_type == mode
            and self._prepared_model == self.model
        ):
            return  # Runner already prepared

        self.shutdown()

        if mode == "generate":
            self.runner_type = "generate"
            self.vllm_server_process = ensure_vllm_server(
                self.config,
                runner="generate",
                fail_if_unmanaged=bool(getattr(self.config, "finetune", False)),
            )
            self._prepared_model = self.model

        elif mode == "pooling":
            self.runner_type = "pooling"
            self.vllm_server_process = ensure_vllm_server(
                self.config,
                runner="pooling",
                fail_if_unmanaged=bool(getattr(self.config, "finetune", False)),
            )
            self._prepared_model = self.model
        else:
            raise ValueError(f"Unsupported runner mode: {mode}")

    # ------------------------------------------------------------------
    # Chat / completions
    # ------------------------------------------------------------------

    def _post_generation(self, url: str, payload: dict[str, Any]) -> tuple[dict, dict]:
        try:
            resp = self.session.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            outputs = resp.json()
        except Exception:
            record_token_usage(self, None)
            raise
        usage = api_token_usage(outputs)
        record_token_usage(self, usage)
        return outputs, usage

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
        """Send a /v1/completions request and return the parsed JSON.

        Parameters:
            prompt:        The prompt text.
            max_tokens:    Override for ``config.max_tokens``.
            temperature:   Override for ``config.temperature``.
            logprobs:      Whether to return log-probabilities.
            top_logprobs:  Number of top log-prob entries to return.
            prompt_logprobs: Number of prompt log-probabilities to return (vLLM extension).

        Returns:
            The full JSON response from vLLM.
        """
        payload = {
            "model": self.model,
            "prompt": prompts,
            "max_tokens": max_tokens or self.config.max_tokens,
            "temperature": (
                temperature if temperature is not None else self.config.temperature
            ),
            "logprobs": top_logprobs if logprobs else None,
            "prompt_logprobs": prompt_logprobs,
        }

        url = f"{self.base_url}/v1/completions"
        outputs, usage = self._post_generation(url, payload)

        if prompt_logprobs is not None:
            # If prompt_logprobs is set, return the full response for scoring purposes
            return outputs

        if isinstance(prompts, str):
            return LLMResponse(outputs["choices"][0]["text"].strip(), usage)
        else:
            choices = sorted(outputs["choices"], key=lambda x: x["index"])
            # The completions endpoint reports batch usage, not per-prompt
            # usage. Keep the exact batch counts in the call log.
            return [
                LLMResponse(c["text"].strip(), usage if len(choices) == 1 else None)
                for c in choices
            ]

    def chat(
        self,
        messages: List[Dict[str, str]] | List[List[Dict[str, str]]],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        logprobs: bool = False,
        top_logprobs: int = 5,
    ) -> str | List[str]:
        """Send a /v1/chat/completions request.

        Parameters:
            messages:      List of ``{"role": …, "content": …}`` dicts, or a list of such lists for batching.
            format_messages: Whether to format the messages before sending.
            max_tokens:    Override for ``config.max_tokens``.
            temperature:   Override for ``config.temperature``.
            logprobs:      Whether to return log-probabilities.
            top_logprobs:  Number of top log-prob entries.

        Returns:
            The string response or a list of string responses.
        """

        def _chat_single(single_messages: List[Dict[str, str]]) -> str:
            payload = {
                "model": self.model,
                "messages": single_messages,
                "max_tokens": max_tokens or self.config.max_tokens,
                "temperature": (
                    temperature if temperature is not None else self.config.temperature
                ),
            }
            if logprobs:
                payload["logprobs"] = True
                payload["top_logprobs"] = top_logprobs
            parser_name, template_kwargs = vllm_reasoning_settings(self.config)
            if template_kwargs:
                payload["chat_template_kwargs"] = template_kwargs

            url = f"{self.base_url}/v1/chat/completions"
            outputs, usage = self._post_generation(url, payload)
            if parser_name and usage["reasoning_tokens"] is None:
                raise RuntimeError(
                    f"The vLLM server did not report reasoning-token usage for {parser_name!r}. "
                    f"Serve it with vLLM >=0.29.0 and --reasoning-parser {parser_name}; "
                    "check that thinking is enabled in the chat template."
                )
            text = outputs["choices"][0]["message"].get("content") or ""
            return LLMResponse(text.strip(), usage)

        if not messages:
            return ""

        is_batch = isinstance(messages[0], list)

        if is_batch:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(len(messages), MAX_WORKERS)
            ) as executor:
                return list(executor.map(_chat_single, messages))
        else:
            return _chat_single(messages)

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
        """Compute continuation log-likelihoods for a batch.

        Each request sends ``prompt`` as a list so vLLM can schedule the
        prompts together.  The returned list preserves the input order.
        """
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
        data = self.generate(
            batch_prompts,
            max_tokens=1,
            temperature=0.0,
            prompt_logprobs=0,
        )
        choices = data.get("choices", [])
        if len(choices) != len(pending_indices):
            raise ValueError(
                "vLLM response choice count did not match request batch size; "
                f"got {len(choices)} choices for {len(pending_indices)} prompts."
            )

        for position, choice in enumerate(
            sorted(choices, key=lambda item: item.get("index", 0))
        ):
            choice_index = int(choice.get("index", position))
            if choice_index < 0 or choice_index >= len(pending_indices):
                raise ValueError(
                    f"vLLM returned out-of-range choice index {choice_index} "
                    f"for batch of size {len(pending_indices)}."
                )

            original_idx = pending_indices[choice_index]
            full_data_logprobs = self._extract_prompt_token_logprobs_from_choice(choice)
            continuation_logprobs = full_data_logprobs[
                -len(continuation_tokens[original_idx]) :
            ]

            if not continuation_logprobs:
                raise ValueError(
                    "vLLM did not return any continuation prompt " "log-probabilities."
                )

            results[original_idx] = self._likelihood_stats_from_token_logprobs(
                continuation_tokens[original_idx], continuation_logprobs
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

    @classmethod
    def _extract_prompt_token_logprobs_from_choice(
        cls,
        choice: Dict[str, Any],
    ) -> List[float | None]:
        return [
            entry["logprob"]
            for entry in cls._extract_prompt_token_logprob_entries_from_choice(choice)
        ]

    @classmethod
    def _extract_prompt_token_logprob_entries_from_choice(
        cls,
        choice: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        prompt_logprobs = choice.get("prompt_logprobs")
        if prompt_logprobs is None:
            raise ValueError(
                "vLLM response did not include prompt_logprobs. "
                "Ensure the server supports the prompt_logprobs extension."
            )

        # Do not include the starting prompt token (e.g. BOS)
        return [
            cls._extract_prompt_logprob_entry(entry) for entry in prompt_logprobs[1:]
        ]

    @staticmethod
    def _extract_prompt_logprob_entry(entry: Any) -> Dict[str, Any]:
        if entry is None:
            return {"logprob": None, "token": None}
        if isinstance(entry, (int, float)):
            return {"logprob": float(entry), "token": None}
        if not isinstance(entry, dict):
            raise ValueError(f"Unsupported prompt_logprobs entry: {entry!r}")

        for key in ("logprob", "token_logprob"):
            value = entry.get(key)
            if isinstance(value, (int, float)):
                return {
                    "logprob": float(value),
                    "token": entry.get("decoded_token") or entry.get("token"),
                }

        candidates: List[Dict[str, Any]] = []
        for value in entry.values():
            if isinstance(value, (int, float)):
                candidates.append({"logprob": float(value), "token": None})
            elif isinstance(value, dict):
                logprob = value.get("logprob")
                if isinstance(logprob, (int, float)):
                    candidates.append(
                        {
                            "logprob": float(logprob),
                            "token": value.get("decoded_token") or value.get("token"),
                        }
                    )

        if len(candidates) == 1:
            return candidates[0]

        raise ValueError(
            "Ambiguous prompt_logprobs entry. This scorer expects "
            "prompt_logprobs=0 so each token has exactly one log-probability."
        )

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def embed(self, texts: str | List[str], device: str = "cpu") -> torch.Tensor:
        """Request embedding vectors from the vLLM server.

        Parameters:
            texts:  A single string or a list of strings.
            device: Device to store the embeddings on.

        Returns:
            A list of embedding vectors (each a torch.Tensor of shape ``(embedding_dim,)`` on *device*).
        """
        if isinstance(texts, str):
            texts = [texts]

        payload = {
            "model": self.model,
            "input": texts,
        }

        url = f"{self.base_url}/v1/embeddings"
        resp = self.session.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()

        # The OpenAI embeddings API returns {"data": [{"embedding": [...], "index": 0}, ...]}
        embeddings = sorted(data["data"], key=lambda x: x["index"])
        return torch.tensor(
            [e["embedding"] for e in embeddings], dtype=torch.float, device=device
        )
