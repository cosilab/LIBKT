"""vLLM reasoning deployment settings and token-aware local parsing.

Uses vLLM 0.29's parser and original generated token IDs. Reasoning is never
inferred from a difference between visible text and reported output usage.
"""

from __future__ import annotations

import re
from typing import Any


def vllm_reasoning_settings(config: Any) -> tuple[str | None, dict[str, Any]]:
    """Resolve explicit settings or the supported Gemma 4/Qwen3 defaults."""
    if str(getattr(config, "backend", "vllm")).lower() != "vllm":
        return None, {}
    configured = getattr(config, "reasoning_parser", "auto")
    parser = str(configured).strip().lower() if configured is not None else "none"
    if parser == "auto":
        model = str(getattr(config, "model_name", "")).lower()
        if re.search(r"gemma[-_]?4(?:[-_/]|$)", model):
            parser = "gemma4"
        elif re.search(r"qwen3(?:[.\-_/]|$)", model) and not any(
            name in model for name in ("coder", "instruct-2507", "-base")
        ):
            parser = "qwen3"
        else:
            parser = "none"
    if parser in {"none", "off", ""}:
        parser = None
    kwargs = dict(getattr(config, "chat_template_kwargs", None) or {})
    thinking = getattr(config, "enable_thinking", None)
    if thinking is not None:
        kwargs["enable_thinking"] = thinking
    elif parser in {"gemma4", "qwen3"}:
        kwargs.setdefault("enable_thinking", True)
    return parser, kwargs


def _load_native_reasoning():
    try:
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionRequest,
        )
        from vllm.parser import ParserManager
    except ImportError as exc:
        raise ImportError(
            "Reasoning-enabled local inference requires vllm>=0.29.0,<0.30.0. "
            "Install LIBKT's llm dependencies on the inference host."
        ) from exc
    return ParserManager, ChatCompletionRequest


def parse_vllm_reasoning(
    config: Any,
    tokenizer: Any,
    request_output: Any,
    *,
    messages: list[dict[str, Any]] | None = None,
    model_config: Any = None,
) -> tuple[str, int | None]:
    """Separate final content and count reasoning with vLLM's native parser.

    One complete chunk is passed through the streaming parser so a thinking
    prefix already present in the prompt is accounted for, including when
    generation stops before the reasoning end marker. Each response gets its
    own parser state. The output-token total is left untouched.
    """
    completion = request_output.outputs[0]
    parser_name, kwargs = vllm_reasoning_settings(config)
    if parser_name is None:
        return completion.text.strip(), None
    if tokenizer is None or getattr(completion, "token_ids", None) is None:
        raise ValueError(
            "vLLM reasoning accounting requires the tokenizer and generated token IDs."
        )
    manager, request_type = _load_native_reasoning()
    parser_class = manager.get_parser(reasoning_parser_name=parser_name)
    if parser_class is None:
        raise ValueError(f"vLLM did not resolve reasoning parser {parser_name!r}.")
    parser = parser_class(
        tokenizer, chat_template_kwargs=kwargs, model_config=model_config
    )
    request = request_type(
        model=str(config.model_name),
        messages=messages or [],
        chat_template_kwargs=kwargs,
    )
    token_ids = list(completion.token_ids)
    delta = parser.parse_delta(
        completion.text,
        token_ids,
        request,
        prompt_token_ids=list(getattr(request_output, "prompt_token_ids", None) or []),
        finished=True,
    )
    reasoning_tokens = parser.count_reasoning_tokens(token_ids)
    if (
        isinstance(reasoning_tokens, bool)
        or not isinstance(reasoning_tokens, int)
        or not 0 <= reasoning_tokens <= len(token_ids)
    ):
        raise ValueError(
            f"vLLM returned an invalid reasoning-token count: {reasoning_tokens!r}."
        )
    content = getattr(delta, "content", None) if delta is not None else None
    return (content or "").strip(), reasoning_tokens
