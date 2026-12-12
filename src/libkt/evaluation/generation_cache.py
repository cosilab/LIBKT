"""Checkpoint code-generation responses independently of final evaluation results."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ..llm.grading import (
    call_llm,
    close_llm_client,
    llm_call_config,
    llm_model_name,
    supports_generation,
)
from ..llm.reasoning import vllm_reasoning_settings
from ..llm.usage import LLMResponse, configure_token_usage_logging, response_token_usage

logger = logging.getLogger(__name__)

GENERATION_RESPONSE_CACHE_FILENAME = "code_generation_response_cache.json"
_CACHE_VERSION = 1


def write_json_atomically(path: Path, payload: Any) -> None:
    """Leave the previous checkpoint intact if serialization or writing fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Could not load code-generation response cache {path}: {exc}"
        ) from exc
    if not isinstance(payload, Mapping) or payload.get("version") != _CACHE_VERSION:
        raise ValueError(
            f"Unsupported code-generation response cache format in {path}."
        )
    entries = payload.get("responses")
    if not isinstance(entries, dict):
        raise ValueError(
            f"Code-generation response cache {path} needs a responses object."
        )
    for key, entry in entries.items():
        if (
            not isinstance(key, str)
            or not isinstance(entry, dict)
            or not isinstance(entry.get("raw_response"), str)
            or (
                entry.get("token_usage") is not None
                and not isinstance(entry["token_usage"], Mapping)
            )
        ):
            raise ValueError(f"Invalid code-generation response cache entry in {path}.")
    return entries


def _request_keys(
    records: Sequence[Mapping[str, Any]],
    prompts: Sequence[str],
    llm_config: Any,
    *,
    max_tokens: int | None,
    temperature: float | None,
) -> list[str]:
    parser, template_kwargs = vllm_reasoning_settings(llm_config)
    settings = {
        "model_name": llm_model_name(llm_config),
        "backend": str(getattr(llm_config, "backend", "vllm") or "vllm").lower(),
        "llm_base_url": str(getattr(llm_config, "llm_base_url", "") or ""),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "max_model_len": getattr(llm_config, "max_model_len", None),
        "reasoning_parser": parser,
        "chat_template_kwargs": template_kwargs,
        "reasoning_protocol": "vllm-0.29-token-parser-v1",
        "active_lora_adapter_path": getattr(
            llm_config, "active_lora_adapter_path", None
        ),
        "active_lora_model_name": getattr(llm_config, "active_lora_model_name", None),
    }
    if settings["backend"] == "openai":
        for name, default in (
            ("openai_text_verbosity", "low"),
            ("openai_reasoning_effort", "high"),
            ("openai_reasoning_mode", "pro"),
            ("openai_reasoning_summary", "auto"),
        ):
            settings[name] = getattr(llm_config, name, default)
    # Identical prompts from distinct submissions still get independent samples.
    # Occurrences also distinguish repeated records without tying keys to batch size.
    occurrences: Counter[str] = Counter()
    keys = []
    for record, prompt in zip(records, prompts, strict=True):
        request = {
            "settings": settings,
            "uid": str(record.get("uid", "")),
            "time_step": record.get("time_step"),
            "source_question_id": str(record.get("source_question_id", "")),
            "prompt": prompt,
        }
        serialized = json.dumps(
            request, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        keys.append(f"{digest}:{occurrences[digest]}")
        occurrences[digest] += 1
    return keys


def generate_with_cache(
    records: Sequence[Mapping[str, Any]],
    prompts: Sequence[str],
    *,
    llm_config: Any,
    output_dir: Path,
    client_factory: Callable[..., Any],
) -> list[LLMResponse]:
    """Reuse saved responses and atomically checkpoint each completed batch.

    A failed or interrupted batch is retried on the next run. Completed
    batches retain both their response text and original token usage. A full
    cache hit never constructs a generation client or records another call.
    """
    batch_size, max_tokens, temperature = llm_call_config(llm_config, len(records))
    path = output_dir / GENERATION_RESPONSE_CACHE_FILENAME
    cache = _load_cache(path)
    keys = _request_keys(
        records, prompts, llm_config, max_tokens=max_tokens, temperature=temperature
    )
    missing = [index for index, key in enumerate(keys) if key not in cache]
    logger.info(
        "Reusing %d cached code-generation response(s); %d request(s) remain (%s).",
        len(records) - len(missing),
        len(missing),
        path,
    )
    if missing:
        logger.info("Loading code-generation LLM %s.", llm_model_name(llm_config))
        client = client_factory(llm_config, purpose="code-generation")
        try:
            configure_token_usage_logging(client, output_dir, phase="generation")
            if not supports_generation(client):
                raise TypeError("The code-generation LLM client cannot generate text.")
            for start in tqdm(
                range(0, len(missing), batch_size), desc="Code generation"
            ):
                indices = missing[start : start + batch_size]
                responses = call_llm(
                    client,
                    [prompts[index] for index in indices],
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                for index, response in zip(indices, responses, strict=True):
                    cache[keys[index]] = {
                        "raw_response": str(response),
                        "token_usage": response_token_usage(response),
                    }
                write_json_atomically(
                    path, {"version": _CACHE_VERSION, "responses": cache}
                )
                logger.info(
                    "Cached %d new code-generation response(s); %d/%d requests complete.",
                    len(indices),
                    len(records) - len(missing) + start + len(indices),
                    len(records),
                )
        finally:
            logger.info("Unloading code-generation LLM.")
            close_llm_client(client)
    return [
        LLMResponse(cache[key]["raw_response"], cache[key].get("token_usage"))
        for key in keys
    ]
