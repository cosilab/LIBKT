"""Claude Messages API adapter for LIBKT's prompt generation interface."""

from __future__ import annotations

import contextlib
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .usage import LLMResponse, tracked_api_call


class AnthropicMessagesClient:
    """Generate one text response per prompt using the Anthropic SDK."""

    def __init__(self, llm_config: Any) -> None:
        try:
            from anthropic import Anthropic
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "The Anthropic backend requires the 'anthropic' package. "
                "Install it with 'pip install anthropic'."
            ) from exc

        api_key_env = str(
            getattr(llm_config, "anthropic_api_key_env", "ANTHROPIC_API_KEY")
        )
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise OSError(
                "The Anthropic backend requires the environment variable "
                f"{api_key_env} to be set."
            )

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": float(getattr(llm_config, "anthropic_timeout", 120.0)),
            "max_retries": int(getattr(llm_config, "anthropic_max_retries", 3)),
        }
        base_url = str(getattr(llm_config, "llm_base_url", "") or "")
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = Anthropic(**client_kwargs)
        self.config = llm_config
        self.model = str(llm_config.model_name)

    def prepare_runner(self, mode: str = "generate") -> None:
        """Match the shared client interface for prompt generation."""
        if mode != "generate":
            raise RuntimeError(
                "The Anthropic Messages client does not support embedding extraction."
            )

    def generate(
        self,
        prompts: list[str],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **_: Any,
    ) -> list[str]:
        if not prompts:
            return []
        if max_tokens is None:
            max_tokens = getattr(self.config, "max_tokens", 512)
        if max_tokens is None or int(max_tokens) < 1:
            raise ValueError("The Anthropic backend requires max_tokens >= 1.")
        if temperature is None:
            temperature = getattr(self.config, "temperature", None)
        batch_size = getattr(self.config, "batch_size", None)
        workers = min(len(prompts), int(batch_size or len(prompts)))
        if workers < 1:
            raise ValueError("The Anthropic backend requires batch_size >= 1.")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(
                executor.map(
                    lambda prompt: self._create_response(
                        prompt, int(max_tokens), temperature
                    ),
                    prompts,
                )
            )

    def chat_template(
        self,
        prompts: str | list[str],
        **kwargs: Any,
    ) -> str | list[str]:
        """Accept either a single plain prompt or an ordered prompt batch."""
        is_single = isinstance(prompts, str)
        responses = self.generate([prompts] if is_single else list(prompts), **kwargs)
        return responses[0] if is_single else responses

    def _create_response(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float | None,
    ) -> str:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            request["temperature"] = float(temperature)
        response, usage = tracked_api_call(
            self, self.client.messages.create, anthropic=True, **request
        )
        # Thinking and tool-use blocks are not part of the prediction JSON.
        text = "".join(
            block.text for block in response.content if block.type == "text"
        ).strip()
        return LLMResponse(text, usage)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.client.close()
