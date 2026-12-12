"""Token accounting shared by every generation and grading backend.

Output counts come from provider usage or generated token IDs, never from
re-tokenizing visible text. Provider output totals already include reasoning.
"""

from __future__ import annotations

import fcntl
import json
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

TOKEN_FIELDS = ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")


def _get(value: Any, key: str, default: Any = None) -> Any:
    return (
        value.get(key, default)
        if isinstance(value, Mapping)
        else getattr(value, key, default)
    )


def _count(value: Any) -> int | None:
    return (
        int(value)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else None
    )


def normalize_token_usage(usage: Any = None) -> dict[str, int | None]:
    counts = {field: _count(_get(usage, field)) for field in TOKEN_FIELDS}
    if counts["input_tokens"] is not None and counts["output_tokens"] is not None:
        counts["total_tokens"] = counts["input_tokens"] + counts["output_tokens"]
    return counts


class LLMResponse(str):
    """A text response that preserves usage through existing string interfaces.

    JSON serializes this as text. Output writers must explicitly save
    ``response_token_usage(response)`` alongside it.
    """

    def __new__(cls, text: str, token_usage: Any = None) -> LLMResponse:
        response = super().__new__(cls, text)
        response.token_usage = normalize_token_usage(token_usage)
        return response


def response_token_usage(response: Any) -> dict[str, int | None]:
    return normalize_token_usage(getattr(response, "token_usage", None))


def api_token_usage(response: Any, *, anthropic: bool = False) -> dict[str, int | None]:
    """Read provider-reported totals and the separate reasoning breakdown.

    Output totals include reasoning and may include unitemized formatting
    tokens. Read reasoning only from the provider's explicit breakdown;
    neither visible text nor logprobs can identify that count. Preserve a
    reported zero, and leave an unavailable breakdown unknown.
    """
    usage = _get(response, "usage")
    input_tokens = _count(_get(usage, "input_tokens", _get(usage, "prompt_tokens")))
    output_tokens = _count(
        _get(usage, "output_tokens", _get(usage, "completion_tokens"))
    )
    details = _get(usage, "output_tokens_details") or _get(
        usage, "completion_tokens_details"
    )
    reasoning_tokens = _count(
        _get(details, "reasoning_tokens", _get(details, "thinking_tokens"))
    )
    if anthropic and input_tokens is not None:
        # Anthropic reports cached reads/writes separately from uncached input.
        input_tokens += _count(_get(usage, "cache_read_input_tokens")) or 0
        input_tokens += _count(_get(usage, "cache_creation_input_tokens")) or 0
    return normalize_token_usage(
        {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": _get(usage, "total_tokens"),
        }
    )


def offline_token_usage(
    request_output: Any, completion: Any = None
) -> dict[str, int | None]:
    """Count the complete vLLM output sequence, including thinking and EOS."""
    if completion is None:
        completion = request_output.outputs[0]
    prompt_ids = getattr(request_output, "prompt_token_ids", None)
    output_ids = getattr(completion, "token_ids", None)
    return normalize_token_usage(
        {
            "input_tokens": len(prompt_ids) if prompt_ids is not None else None,
            "output_tokens": len(output_ids) if output_ids is not None else None,
        }
    )


def transformers_token_usage(
    input_tokens: int, output_ids: Any, eos_token_id: Any = None
) -> dict[str, int | None]:
    """Count generated IDs through the first EOS, excluding batch padding."""
    ids = output_ids.tolist() if hasattr(output_ids, "tolist") else list(output_ids)
    eos_ids = set(
        eos_token_id if isinstance(eos_token_id, (list, tuple, set)) else [eos_token_id]
    )
    count = next(
        (index + 1 for index, token in enumerate(ids) if token in eos_ids), len(ids)
    )
    return normalize_token_usage(
        {"input_tokens": int(input_tokens), "output_tokens": count}
    )


def _empty_summary() -> dict[str, Any]:
    return {
        "request_count": 0,
        **dict.fromkeys(TOKEN_FIELDS, 0),
        "known_input_tokens": 0,
        "known_output_tokens": 0,
        "requests_with_missing_usage": 0,
    }


def _add_usage(summary: dict[str, Any], usage: Any) -> None:
    counts = normalize_token_usage(usage)
    summary["request_count"] += 1
    for field in TOKEN_FIELDS:
        previous, current = summary[field], counts[field]
        summary[field] = (
            previous + current if previous is not None and current is not None else None
        )
    for field in ("input_tokens", "output_tokens"):
        summary[f"known_{field}"] += counts[field] or 0
    summary["requests_with_missing_usage"] += int(
        counts["input_tokens"] is None or counts["output_tokens"] is None
    )


def summarize_token_usage(usages: Iterable[Any]) -> dict[str, Any]:
    """Summarize saved results with input, output, and reasoning kept separate.

    Exact counts are null when any contributing response lacks that count.
    Metrics omit the combined input-plus-output ``total_tokens`` field;
    per-call usage and the actual-call recorder retain their original schema.
    """
    summary = _empty_summary()
    for usage in usages:
        _add_usage(summary, usage)
    summary.pop("total_tokens")
    return summary


def submission_token_usage(submissions: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize usage of saved results, including reused generation/grades."""
    phases: dict[str, list[Any]] = {"generation": [], "grading": []}
    for submission in submissions:
        for phase in phases:
            key = f"llm_{phase}_token_usage"
            raw_key = (
                "llm_raw_generation" if phase == "generation" else "llm_raw_grading"
            )
            has_result = (
                "generated_code" in submission
                if phase == "generation"
                else "llm_grading" in submission or "llm_grading_error" in submission
            )
            if key in submission or raw_key in submission or has_result:
                phases[phase].append(submission.get(key))
    return {
        **{phase: summarize_token_usage(usages) for phase, usages in phases.items()},
        "total": summarize_token_usage(
            usage for usages in phases.values() for usage in usages
        ),
    }


class TokenUsageRecorder:
    """Persist actual calls separately from cached/reused output summaries.

    One recorder is shared by the request threads of a client. The call log
    retains usage even if another request in the batch fails and is retried.
    No prompts, responses, or credentials are written to this log.
    """

    def __init__(self, output_dir: str | Path, *, phase: str, model: str) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.phase = phase
        self.model = model
        self._lock = threading.Lock()

    def record(self, usage: Any) -> None:
        counts = normalize_token_usage(usage)
        # Grading caches can be shared by simultaneous experiment processes.
        with self._lock, (self.output_dir / ".llm_token_usage.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with (self.output_dir / "llm_calls.jsonl").open(
                "a", encoding="utf-8"
            ) as file:
                file.write(
                    json.dumps({"phase": self.phase, "model": self.model, **counts})
                    + "\n"
                )
            path = self.output_dir / "llm_token_usage.json"
            summaries = (
                json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            )
            phase_summary = summaries.setdefault(self.phase, _empty_summary())
            _add_usage(phase_summary, counts)
            total = summaries.setdefault("total", _empty_summary())
            _add_usage(total, counts)
            temporary_path = path.with_name(f".{path.name}.tmp")
            temporary_path.write_text(
                json.dumps(summaries, indent=2) + "\n", encoding="utf-8"
            )
            temporary_path.replace(path)


def configure_token_usage_logging(
    client: Any, output_dir: str | Path, *, phase: str
) -> None:
    client._token_usage_recorder = TokenUsageRecorder(
        output_dir,
        phase=phase,
        model=str(
            getattr(
                client,
                "model_name",
                getattr(
                    client,
                    "model",
                    getattr(getattr(client, "config", None), "model_name", ""),
                ),
            )
        ),
    )


def record_token_usage(client: Any, usage: Any) -> None:
    recorder = getattr(client, "_token_usage_recorder", None)
    if recorder is not None:
        recorder.record(usage)


def recorded_response(client: Any, text: str, usage: Any = None) -> LLMResponse:
    response = LLMResponse(text, usage)
    record_token_usage(client, response.token_usage)
    return response


def tracked_api_call(
    client: Any, create: Any, *, anthropic: bool = False, **request: Any
) -> tuple[Any, dict[str, int | None]]:
    """Persist usage before parsing text, including unknown counts on errors."""
    try:
        response = create(**request)
    except Exception:
        record_token_usage(client, None)
        raise
    usage = api_token_usage(response, anthropic=anthropic)
    record_token_usage(client, usage)
    return response, usage
