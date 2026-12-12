"""Shared semantic code-grading utilities.

This module owns the language-aware grading prompt, grading-client lifecycle,
and solution-aware train/validation grading cache. Generated-code evaluation
and dataset preparation use the same implementation so their parsing and
backend behavior cannot drift apart.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .usage import (
    LLMResponse,
    configure_token_usage_logging,
    response_token_usage,
    tracked_api_call,
)

logger = logging.getLogger(__name__)

GRADING_PROMPT = """You are an expert code evaluator, evaluating code submissions for a {language_name} programming question.
You will be provided with the question, a rubric that describes the criteria for evaluation, the code submission and the response from the {execution_tool} that runs this code.
You are to evaluate the code based only on logical correctness. You are to ignore any syntax errors that the {execution_tool} may have reported. Treat syntax errors as though the syntax were corrected, and infer the student's intended logical flow from the code.
You are to return your response as a JSON dictionary containing which solution the submission is using and scores for each rubric criterion belonging to that solution. The score should be a binary score of 0 or 1 for each criterion, where 1 indicates that the criterion is satisfied and 0 indicates that it is not satisfied. The solution index should be an integer starting from 1, indicating which solution the submission is closest to. The scores should be a dictionary where the keys are the rubric criteria for only the selected solution and the values are the corresponding scores. Use each criterion name exactly as shown in the rubric (for example, "Criterion 1") without adding a solution suffix. If the submission does not match any solution, the solution index should be 0 and the scores should be empty dictionary. The JSON dictionary should be in the following format:
```
{{
    "solution": <solution_index>,
    "scores": {{
        "<criterion_1>": <score_1>,
        "<criterion_2>": <score_2>,
        ...
    }}
}}
```

Question:
{question}

Rubric:
{rubric}

Code Submission:
{code_submission}

{response_heading}:
{compiler_response}

Only return the JSON dictionary as specified above. Do not include any additional text or explanation.
"""

GRADING_FIELDS = (
    "llm_raw_response",
    "llm_grading",
    "llm_parse_error",
    "llm_grading_token_usage",
)
DEFAULT_SEMANTIC_GRADING_FIELDS = (
    "semantic_rubric_solution",
    "semantic_rubric_scores",
)
TRAIN_VALID_SPLITS = ("train", "valid")


def normalize_code_language(language: str | None) -> str:
    """Return the supported canonical language name used by code graders."""
    normalized = str(language or "java").strip().casefold()
    aliases = {
        "java": "java",
        "py": "python",
        "python": "python",
        "python3": "python",
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported code language {language!r}; expected 'java' or 'python'."
        ) from exc


def infer_dataset_code_language(dataset_path: str | Path) -> str:
    """Infer the language for the repository's named programming datasets."""
    normalized = re.sub(r"[^a-z0-9]+", "", str(dataset_path).casefold())
    return "python" if "falconcode" in normalized else "java"


def safe_model_name(model_name: str) -> str:
    """Return a filesystem-safe model tag used by grading artifacts."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(model_name)).strip("_") or "model"


def llm_model_name(llm_config: Any | None) -> str | None:
    """Return a configured model name, or ``None`` when it is empty."""
    model_name = str(getattr(llm_config, "model_name", "") or "")
    return model_name or None


def format_semantic_rubric(rubrics: Sequence[Mapping[str, Any]]) -> str:
    """Format flattened solution-specific criteria for the grading prompt."""
    grouped: dict[int, list[Mapping[str, Any]]] = {}
    for rubric in rubrics:
        solution_index = rubric.get("solution_index", rubric.get("solution", 0))
        grouped.setdefault(int(solution_index or 0), []).append(rubric)

    solution_blocks: list[str] = []
    for solution_index in sorted(grouped):
        criteria = [f"Solution {solution_index}:"]
        for criterion_index, rubric in enumerate(
            grouped[solution_index],
            start=1,
        ):
            criterion = str(rubric.get("criterion", "") or "").strip()
            if not criterion:
                criterion = f"Criterion {criterion_index}"
            raw_mark = rubric.get("max_score")
            mark_suffix = ""
            if raw_mark is not None:
                try:
                    numeric_mark = float(raw_mark)
                except (TypeError, ValueError):
                    numeric_mark = math.nan
                if math.isfinite(numeric_mark) and numeric_mark >= 0:
                    mark = (
                        str(int(numeric_mark))
                        if numeric_mark.is_integer()
                        else str(numeric_mark)
                    )
                    mark_suffix = f" [{mark} mark{'s' if numeric_mark != 1 else ''}]"
            criteria.append(
                f"  {criterion}: {rubric.get('description', '')}{mark_suffix}"
            )
        solution_blocks.append("\n".join(criteria))
    return "\n\n".join(solution_blocks)


def build_grading_prompt(
    *,
    question: str,
    semantic_rubrics: Sequence[Mapping[str, Any]],
    code_submission: str,
    compiler_response: str,
    language: str = "java",
) -> str:
    """Build a semantic-grading prompt for Java or Python submissions."""
    normalized_language = normalize_code_language(language)
    is_python = normalized_language == "python"
    return GRADING_PROMPT.format(
        language_name="Python" if is_python else "Java",
        execution_tool="Python interpreter" if is_python else "Java compiler",
        response_heading="Interpreter Response" if is_python else "Compiler Response",
        question=str(question),
        rubric=format_semantic_rubric(semantic_rubrics),
        code_submission=str(code_submission),
        compiler_response=str(compiler_response),
    )


def _rubric_steps_for_solution(
    rubric: Any,
    solution: int,
) -> list[Any]:
    """Return ordered rubric-step text for one nested or flattened rubric."""
    if isinstance(rubric, Mapping):
        solutions = rubric.get("solutions")
        if not isinstance(solutions, list):
            raise ValueError("Cannot validate the grade against an invalid rubric.")
        if solution > len(solutions):
            raise ValueError(
                f"Grade selected solution {solution}, but the rubric has "
                f"{len(solutions)} solution(s)."
            )
        selected_solution = solutions[solution - 1]
        steps = (
            selected_solution.get("steps")
            if isinstance(selected_solution, Mapping)
            else None
        )
        if not isinstance(steps, list):
            raise ValueError(f"Rubric solution {solution} has no valid steps list.")
        return steps

    if not isinstance(rubric, Sequence) or isinstance(rubric, (str, bytes)):
        raise ValueError("Cannot validate the grade against an invalid rubric.")

    selected_rubrics: list[Mapping[str, Any]] = []
    for criterion in rubric:
        if not isinstance(criterion, Mapping):
            raise ValueError("Cannot validate the grade against an invalid rubric.")
        try:
            criterion_solution = int(
                criterion.get("solution_index", criterion.get("solution", 0)) or 0
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Cannot validate the grade against an invalid rubric."
            ) from exc
        if criterion_solution == solution:
            selected_rubrics.append(criterion)

    if not selected_rubrics:
        raise ValueError(f"Rubric has no criteria for solution {solution}.")
    return [criterion.get("description", "") for criterion in selected_rubrics]


def normalize_rubric_text(text: str) -> str:
    """Normalize inconsequential formatting when matching a rubric step."""
    return re.sub(r"\s+", " ", text).strip().rstrip(".").casefold()


def normalize_score_keys(
    scores: dict[Any, Any],
    rubric_steps: list[Any] | None = None,
) -> dict[Any, Any]:
    """Canonicalize verbose grading keys when their mapping is unambiguous."""
    step_lookup: dict[str, list[int]] = {}
    normalized_steps: list[tuple[int, str]] = []
    if rubric_steps is not None:
        for index, step in enumerate(rubric_steps, start=1):
            if not isinstance(step, str):
                continue
            normalized_step = normalize_rubric_text(step)
            normalized_steps.append((index, normalized_step))
            step_lookup.setdefault(normalized_step, []).append(index)

    normalized_scores: dict[Any, Any] = {}
    for key, score in scores.items():
        normalized_key: Any = key
        if isinstance(key, str):
            criterion_match = re.fullmatch(
                r"\s*Criterion\s+([1-9]\d*)" r"(?:\s*[:.\-–—]\s*.*)?\s*",
                key,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if criterion_match:
                normalized_key = f"Criterion {int(criterion_match.group(1))}"
            elif rubric_steps is not None:
                rubric_text_key = normalize_rubric_text(key)
                matching_indices = step_lookup.get(rubric_text_key, [])
                if not matching_indices:
                    # Gemma sometimes returns only the first sentence of a
                    # longer rubric step. It is safe only when the prefix is
                    # unique within the selected solution.
                    sentence_prefix = f"{rubric_text_key}. "
                    matching_indices = [
                        index
                        for index, normalized_step in normalized_steps
                        if normalized_step.startswith(sentence_prefix)
                    ]
                if len(matching_indices) == 1:
                    normalized_key = f"Criterion {matching_indices[0]}"

        if normalized_key in normalized_scores:
            raise ValueError(f"Multiple grade score keys map to {normalized_key!r}.")
        normalized_scores[normalized_key] = score
    return normalized_scores


def validate_llm_grade(
    grade: Any,
    rubric: Any | None = None,
) -> dict[str, Any]:
    """Validate and normalize one parsed LLM grading response."""
    if not isinstance(grade, dict) or set(grade) != {"solution", "scores"}:
        raise ValueError("Grade must contain only 'solution' and 'scores'.")

    solution = grade["solution"]
    scores = grade["scores"]
    if isinstance(solution, bool) or not isinstance(solution, int) or solution < 0:
        raise ValueError("Grade solution must be a non-negative integer.")
    if not isinstance(scores, dict):
        raise ValueError("Grade scores must be a JSON object.")

    if solution == 0:
        if scores:
            raise ValueError(
                "A grade with solution 0 must have an empty scores object."
            )
        return {"solution": 0, "scores": {}}

    rubric_steps = (
        _rubric_steps_for_solution(rubric, solution) if rubric is not None else None
    )
    scores = normalize_score_keys(scores, rubric_steps)
    for criterion, score in scores.items():
        if not isinstance(criterion, str) or not re.fullmatch(
            r"Criterion [1-9]\d*", criterion
        ):
            raise ValueError(
                "Grade score keys must use the form 'Criterion 1', "
                "'Criterion 2', etc."
            )
        if isinstance(score, bool) or not isinstance(score, int) or score not in (0, 1):
            raise ValueError("Every criterion score must be the integer 0 or 1.")

    if rubric_steps is not None:
        expected_criteria = {
            f"Criterion {index}" for index in range(1, len(rubric_steps) + 1)
        }
        actual_criteria = set(scores)
        if actual_criteria != expected_criteria:
            missing = sorted(expected_criteria - actual_criteria)
            extra = sorted(actual_criteria - expected_criteria)
            details: list[str] = []
            if missing:
                details.append(f"missing {missing}")
            if extra:
                details.append(f"unexpected {extra}")
            raise ValueError(
                f"Grade criteria do not match rubric solution {solution}: "
                + "; ".join(details)
            )

    return {"solution": solution, "scores": dict(scores)}


def parse_grading_json(
    response_text: str,
    rubric: Any | None = None,
) -> dict[str, Any]:
    """Parse, validate, and normalize a plain or Markdown-wrapped grade."""
    decoder = json.JSONDecoder()
    text = str(response_text).strip()
    candidates = [text]
    candidates.extend(
        match.group(1).strip()
        for match in re.finditer(
            r"```(?:json)?\s*(.*?)```",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
    )
    candidates = list(dict.fromkeys(candidates))

    last_validation_error: ValueError | None = None
    last_json_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                try:
                    return validate_llm_grade(parsed, rubric)
                except ValueError as exc:
                    last_validation_error = exc
                if "solution" in parsed or "scores" in parsed:
                    # The nested scores object is not another grade and scanning
                    # it would replace the useful validation error above.
                    continue
        except json.JSONDecodeError as exc:
            last_json_error = exc
        for match in re.finditer(r"{", candidate):
            try:
                parsed, _ = decoder.raw_decode(candidate[match.start() :])
                if isinstance(parsed, dict) and (
                    "solution" in parsed or "scores" in parsed
                ):
                    try:
                        return validate_llm_grade(parsed, rubric)
                    except ValueError as exc:
                        last_validation_error = exc
            except json.JSONDecodeError as exc:
                last_json_error = exc

    if last_validation_error is not None:
        raise ValueError(
            "Could not parse a valid grade from LLM response: "
            f"{last_validation_error}"
        )
    if last_json_error is not None:
        raise ValueError(
            "Could not parse a valid grade from LLM response: " f"{last_json_error}"
        )
    raise ValueError("LLM response did not contain a JSON object.")


def extract_openai_response_text(response: Any) -> str:
    """Extract text from an OpenAI Responses API result."""
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text).strip()

    parts: list[str] = []
    for item in getattr(response, "output", None) or []:
        for content in getattr(item, "content", None) or []:
            response_text = getattr(content, "text", None)
            if response_text:
                parts.append(str(response_text))
    if parts:
        return "".join(parts).strip()
    if hasattr(response, "model_dump_json"):
        return str(response.model_dump_json())
    return str(response)


class OpenAIResponsesClient:
    """OpenAI Responses adapter matching LIBKT's batch LLM interface."""

    def __init__(self, llm_config: Any) -> None:
        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "The OpenAI backend requires the 'openai' package."
            ) from exc

        api_key_env = str(getattr(llm_config, "openai_api_key_env", "OPENAI_API_KEY"))
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise OSError(
                "The OpenAI backend requires the environment variable "
                f"{api_key_env} to be set."
            )

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": float(getattr(llm_config, "openai_timeout", 120.0)),
            "max_retries": int(getattr(llm_config, "openai_max_retries", 3)),
        }
        base_url = str(getattr(llm_config, "llm_base_url", "") or "")
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = OpenAI(**client_kwargs)
        self.config = llm_config
        self.model = str(llm_config.model_name)

    def generate(
        self,
        prompts: list[str],
        *,
        max_tokens: int | None = None,
        **_: Any,
    ) -> list[str]:
        with ThreadPoolExecutor(max_workers=len(prompts)) as executor:
            return list(
                executor.map(
                    lambda prompt: self._create_response(prompt, max_tokens),
                    prompts,
                )
            )

    def prepare_runner(self, mode: str = "generate") -> None:
        """Match the construction-client interface for prompt generation."""
        if mode != "generate":
            raise RuntimeError(
                "The OpenAI Responses client does not support embedding extraction."
            )

    def chat_template(
        self,
        prompts: str | list[str],
        **kwargs: Any,
    ) -> str | list[str]:
        """Generate from plain prompts used by prerequisite constructors."""
        is_single = isinstance(prompts, str)
        prompt_batch = [prompts] if is_single else list(prompts)
        max_tokens = kwargs.pop("max_tokens", None)
        if max_tokens is None:
            max_tokens = getattr(self.config, "max_tokens", None)
        responses = self.generate(
            prompt_batch,
            max_tokens=max_tokens,
            **kwargs,
        )
        return responses[0] if is_single else responses

    def _create_response(self, prompt: str, max_tokens: int | None) -> str:
        request: dict[str, Any] = {
            "model": self.model,
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt}],
                }
            ],
            "text": {
                "format": {"type": "text"},
                "verbosity": str(getattr(self.config, "openai_text_verbosity", "low")),
            },
            "reasoning": {
                "effort": str(getattr(self.config, "openai_reasoning_effort", "high")),
                "mode": str(getattr(self.config, "openai_reasoning_mode", "pro")),
                "summary": str(
                    getattr(self.config, "openai_reasoning_summary", "auto")
                ),
            },
            "tools": [],
            "store": bool(getattr(self.config, "openai_store", True)),
        }
        include = list(getattr(self.config, "openai_include", []) or [])
        if include:
            request["include"] = include
        if max_tokens is not None:
            request["max_output_tokens"] = int(max_tokens)
        response, usage = tracked_api_call(
            self, self.client.responses.create, **request
        )
        return LLMResponse(extract_openai_response_text(response), usage)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.client.close()


def build_llm_client(
    llm_config: Any,
    *,
    purpose: str = "grading",
    openai_client_class: type[OpenAIResponsesClient] = OpenAIResponsesClient,
) -> Any:
    """Load an API-backed or in-process LLM client for one phase."""
    if llm_config is None:
        raise ValueError(f"{purpose} LLM configuration is required.")
    if bool(getattr(llm_config, "cache_only", False)):
        raise ValueError(
            f"{purpose.capitalize()} requires a generative LLM; "
            "cache_only cannot be enabled."
        )
    if not llm_model_name(llm_config):
        raise ValueError(f"{purpose.capitalize()} requires an LLM model_name.")

    backend = str(getattr(llm_config, "backend", "vllm") or "vllm").lower()
    if backend == "openai":
        return openai_client_class(llm_config)
    if backend in {"anthropic", "claude"}:
        from .anthropic_client import AnthropicMessagesClient

        return AnthropicMessagesClient(llm_config)
    if backend != "vllm":
        raise ValueError(f"Unsupported {purpose} LLM backend: {backend!r}.")

    if str(getattr(llm_config, "llm_base_url", "") or ""):
        from . import VLLMClient

        llm_client = VLLMClient(llm_config)
    else:
        from . import VLLMOfflineClient

        llm_client = VLLMOfflineClient(llm_config)

    try:
        llm_client.prepare_runner(mode="generate")
    except Exception:
        close_llm_client(llm_client)
        raise
    return llm_client


def close_llm_client(llm_client: Any | None) -> None:
    """Close an LLM client when it exposes a close method."""
    close = getattr(llm_client, "close", None)
    if callable(close):
        close()


def supports_generation(llm_client: Any | None) -> bool:
    """Whether a LIBKT LLM client can generate text."""
    if llm_client is None:
        return False
    return any(
        callable(getattr(llm_client, method_name, None))
        for method_name in ("chat_template", "chat", "generate")
    )


def llm_call_config(
    llm_config: Any,
    submission_count: int,
) -> tuple[int, int | None, float | None]:
    """Resolve batch size and sampling options for grading calls."""
    configured_batch_size = getattr(llm_config, "batch_size", None)
    batch_size = int(configured_batch_size or submission_count)
    if batch_size <= 0:
        raise ValueError(f"LLM batch size must be positive; got {batch_size}.")
    max_tokens = getattr(llm_config, "max_tokens", None)
    temperature = getattr(llm_config, "temperature", None)
    return batch_size, max_tokens, temperature


def normalize_outputs(outputs: Any, expected: int) -> list[str]:
    """Normalize one backend response into one string per prompt."""
    if isinstance(outputs, str):
        normalized = [outputs]
    else:
        normalized = [
            output if isinstance(output, LLMResponse) else str(output)
            for output in outputs
        ]
    if len(normalized) != expected:
        raise ValueError(
            f"The LLM returned {len(normalized)} outputs for {expected} prompts."
        )
    return normalized


def call_llm(
    llm_client: Any,
    prompts: list[str],
    *,
    max_tokens: int | None,
    temperature: float | None,
) -> list[str]:
    """Call online/offline LIBKT clients through one batch interface."""
    kwargs: dict[str, Any] = {}
    if max_tokens is not None:
        kwargs["max_tokens"] = int(max_tokens)
    if temperature is not None:
        kwargs["temperature"] = float(temperature)

    chat_template = getattr(llm_client, "chat_template", None)
    if callable(chat_template):
        return normalize_outputs(chat_template(prompts, **kwargs), len(prompts))

    chat = getattr(llm_client, "chat", None)
    if callable(chat):
        conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
        return normalize_outputs(chat(conversations, **kwargs), len(prompts))

    generate = getattr(llm_client, "generate", None)
    if callable(generate):
        return normalize_outputs(generate(prompts, **kwargs), len(prompts))
    raise TypeError("The LLM client does not support generation.")


def batched_llm_call(
    llm_client: Any,
    prompts: Sequence[str],
    *,
    batch_size: int,
    max_tokens: int | None,
    temperature: float | None,
    description: str = "LLM calls",
) -> list[str]:
    """Generate responses for prompts in bounded batches."""
    outputs: list[str] = []
    for start in tqdm(range(0, len(prompts), batch_size), desc=description):
        prompt_batch = list(prompts[start : start + batch_size])
        outputs.extend(
            call_llm(
                llm_client,
                prompt_batch,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        )
    return outputs


def _student_id(student: Mapping[str, Any]) -> str:
    return str(student.get("student_id", student.get("SubjectID", ""))).strip()


def _load_split_ids(dataset_dir: Path, split_name: str) -> set[str]:
    candidates = (
        ("trainset.json", "train.json")
        if split_name == "train"
        else (
            "validset.json",
            "valset.json",
            "validation.json",
            "valid.json",
            "devset.json",
        )
    )
    for filename in candidates:
        path = dataset_dir / filename
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as file:
            raw = json.load(file)
        if isinstance(raw, Mapping):
            raw = next(
                (
                    raw[key]
                    for key in ("student_ids", "students", "ids")
                    if isinstance(raw.get(key), list)
                ),
                None,
            )
        if not isinstance(raw, list):
            raise ValueError(f"Unsupported {split_name} split format in {path}.")
        return {
            str(
                item.get("student_id", item.get("SubjectID", ""))
                if isinstance(item, Mapping)
                else item
            ).strip()
            for item in raw
        }
    raise FileNotFoundError(
        f"Could not find a {split_name} split file in {dataset_dir}."
    )


ResponseKey = tuple[str, str, int]


def _iter_response_refs(
    student: Mapping[str, Any],
) -> Iterable[tuple[ResponseKey, dict[str, Any]]]:
    occurrences: dict[tuple[str, str], int] = {}
    for time_step in student.get("time_steps", []):
        for response in time_step.get("responses", []):
            timestamp = str(response.get("timestamp", "")).strip()
            question_id = str(response.get("question_id", ""))
            identity = (timestamp, question_id)
            occurrence = occurrences.get(identity, 0)
            occurrences[identity] = occurrence + 1
            yield (timestamp, question_id, occurrence), response


def _has_grading_result(response: Mapping[str, Any]) -> bool:
    return (
        isinstance(response.get("llm_grading"), Mapping)
        or "llm_raw_response" in response
        or response.get("llm_parse_error") is not None
    )


def _copy_cached_grades(
    selected_students: Sequence[dict[str, Any]],
    cached_students: Any,
    *,
    source: Path,
) -> int:
    if not isinstance(cached_students, list):
        raise ValueError(f"Expected a list of students in {source}.")
    cached_by_id = {
        _student_id(student): student
        for student in cached_students
        if isinstance(student, Mapping) and _student_id(student)
    }
    copied = 0
    for student in selected_students:
        cached_student = cached_by_id.get(_student_id(student))
        if cached_student is None:
            continue
        cached_responses = dict(_iter_response_refs(cached_student))
        for key, response in _iter_response_refs(student):
            cached_response = cached_responses.get(key)
            if cached_response is None or not _has_grading_result(cached_response):
                continue
            if str(response.get("answer_text", "")) != str(
                cached_response.get("answer_text", "")
            ):
                raise ValueError(
                    f"Cached grading response mismatch for student "
                    f"{_student_id(student)!r}, key={key!r} in {source}."
                )
            for field in GRADING_FIELDS:
                if field in cached_response:
                    response[field] = copy.deepcopy(cached_response[field])
            copied += 1
    return copied


def _reparse_failed_grades(
    selected_students: Sequence[dict[str, Any]],
    questions_by_id: Mapping[str, Mapping[str, Any]],
) -> int:
    """Retry cached parse failures using the current rubric-aware parser."""
    reparsed = 0
    for student in selected_students:
        for _, response in _iter_response_refs(student):
            if isinstance(response.get("llm_grading"), Mapping):
                continue
            raw_response = response.get("llm_raw_response")
            if not isinstance(raw_response, str):
                continue

            question_id = str(response.get("question_id", ""))
            question = questions_by_id.get(question_id)
            if question is None:
                continue
            semantic_rubrics = question.get(
                "semantic_rurbrics",
                question.get("semantic_rubrics", []),
            )
            try:
                response["llm_grading"] = parse_grading_json(
                    raw_response,
                    semantic_rubrics,
                )
                response["llm_parse_error"] = None
                reparsed += 1
            except ValueError as exc:
                response["llm_parse_error"] = str(exc)
    return reparsed


def _compiler_response(
    response: Mapping[str, Any],
    *,
    language: str = "java",
) -> str:
    errors = response.get("errors", [])
    if not errors:
        return (
            "No interpreter or autograder errors."
            if normalize_code_language(language) == "python"
            else "No compiler errors."
        )
    if isinstance(errors, list):
        return "\n".join(str(error) for error in errors)
    return str(errors)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False)
        file.write("\n")
    os.replace(temporary_path, path)


def _write_grading_results(
    path: Path,
    selected_students: Sequence[dict[str, Any]],
) -> None:
    """Save LLM grades without the dataset's default semantic grades."""
    artifact_students = copy.deepcopy(selected_students)
    for student in artifact_students:
        for _, response in _iter_response_refs(student):
            for field in DEFAULT_SEMANTIC_GRADING_FIELDS:
                response.pop(field, None)
    _write_json(path, artifact_students)


def grading_result_path(dataset_path: str | Path, model_name: str) -> Path:
    """Return the colocated CodeWorkout grading artifact path."""
    return Path(dataset_path).parent / f"llm_grading_{safe_model_name(model_name)}.json"


def _normalise_grade(
    grade: Any,
    semantic_rubrics: Sequence[Mapping[str, Any]],
    *,
    context: str,
) -> tuple[int, dict[str, int]]:
    """Normalise common grader variants or discard an unusable grade."""
    if not isinstance(grade, Mapping):
        return 0, {}
    try:
        solution_value = float(grade.get("solution", 0) or 0)
    except (TypeError, ValueError):
        logger.debug("Ignoring invalid solution in %s: %r.", context, grade)
        return 0, {}
    if (
        not math.isfinite(solution_value)
        or not solution_value.is_integer()
        or solution_value < 0
    ):
        logger.debug("Ignoring invalid solution in %s: %r.", context, solution_value)
        return 0, {}
    solution_index = int(solution_value)

    expected_rubrics = [
        rubric
        for rubric in semantic_rubrics
        if int(rubric.get("solution", rubric.get("solution_index", 0)) or 0)
        == solution_index
    ]
    expected = [
        str(rubric.get("criterion", "") or f"Criterion {index}")
        for index, rubric in enumerate(expected_rubrics, start=1)
    ]
    raw_scores = grade.get("scores", {})
    if not isinstance(raw_scores, Mapping):
        logger.debug("Ignoring invalid scores object in %s: %r.", context, raw_scores)
        return 0, {}
    if solution_index == 0:
        return 0, {}
    if not expected:
        logger.debug("Ignoring unknown solution %d in %s.", solution_index, context)
        return 0, {}

    try:
        raw_scores = normalize_score_keys(
            dict(raw_scores),
            [str(rubric.get("description", "")) for rubric in expected_rubrics],
        )
    except ValueError as exc:
        logger.debug("Ignoring ambiguous score keys in %s: %s.", context, exc)
        return 0, {}

    expected_key_numbers: dict[str, int] = {}
    for criterion_number, (criterion, rubric) in enumerate(
        zip(expected, expected_rubrics),
        start=1,
    ):
        expected_key_numbers[criterion.strip().casefold()] = criterion_number
        description = str(rubric.get("description", "")).strip()
        if description:
            expected_key_numbers[description.casefold()] = criterion_number

    qualified_scores: dict[int, Any] = {}
    unqualified_scores: dict[int, Any] = {}
    conflicting_duplicate = False

    def record_score(
        scores_by_number: dict[int, Any],
        criterion_number: int,
        raw_value: Any,
    ) -> None:
        nonlocal conflicting_duplicate
        if (
            criterion_number in scores_by_number
            and scores_by_number[criterion_number] != raw_value
        ):
            conflicting_duplicate = True
        scores_by_number[criterion_number] = raw_value

    for raw_criterion, raw_value in raw_scores.items():
        criterion_name = str(raw_criterion)
        qualified_match = re.fullmatch(
            r"\s*criterion[\s_-]*(\d+)\s*[_\s-]*"
            r"(?:\(\s*)?(?:solution[\s_-]*|s[\s_-]*)(\d+)"
            r"\s*\)?(?:\s*:.*)?\s*",
            criterion_name,
            flags=re.IGNORECASE,
        )
        if qualified_match is not None:
            criterion_number = int(qualified_match.group(1))
            criterion_solution = int(qualified_match.group(2))
            if (
                criterion_solution != solution_index
                or not 1 <= criterion_number <= len(expected)
            ):
                continue
            record_score(qualified_scores, criterion_number, raw_value)
            continue

        unqualified_match = re.fullmatch(
            r"\s*criterion[\s_-]*(\d+)(?:(?:\s*:|\s+).*)?\s*",
            criterion_name,
            flags=re.IGNORECASE,
        )
        if unqualified_match is not None:
            criterion_number = int(unqualified_match.group(1))
        else:
            criterion_number = expected_key_numbers.get(
                criterion_name.strip().casefold(),
                0,
            )
        if not 1 <= criterion_number <= len(expected):
            continue
        record_score(unqualified_scores, criterion_number, raw_value)

    scores_by_number = dict(unqualified_scores)
    for criterion_number, raw_value in qualified_scores.items():
        record_score(scores_by_number, criterion_number, raw_value)

    expected_numbers = set(range(1, len(expected) + 1))
    actual_numbers = set(scores_by_number)
    missing = sorted(expected_numbers - actual_numbers)
    if missing or conflicting_duplicate:
        logger.debug(
            "Ignoring incomplete semantic grade for solution %d in %s; "
            "missing=%s, conflicting_duplicate=%s.",
            solution_index,
            context,
            missing,
            conflicting_duplicate,
        )
        return 0, {}

    scores: dict[str, int] = {}
    for criterion_number, criterion in enumerate(expected, start=1):
        value = scores_by_number[criterion_number]
        if isinstance(value, bool):
            scores[criterion] = int(value)
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            logger.debug(
                "Ignoring non-binary score for %s in %s: %r.",
                criterion,
                context,
                value,
            )
            return 0, {}
        if not math.isfinite(numeric) or numeric not in (0.0, 1.0):
            logger.debug(
                "Ignoring non-binary score for %s in %s: %r.",
                criterion,
                context,
                value,
            )
            return 0, {}
        scores[criterion] = int(numeric)
    return solution_index, scores


def _apply_grades_and_filter(
    selected_students: Sequence[dict[str, Any]],
    questions_by_id: Mapping[str, Mapping[str, Any]],
) -> None:
    for student in selected_students:
        retained_questions: set[str] = set()
        compacted_steps: list[dict[str, Any]] = []
        for time_step in student.get("time_steps", []):
            retained_responses: list[dict[str, Any]] = []
            for response in time_step.get("responses", []):
                question_id = str(response.get("question_id", ""))
                question = questions_by_id.get(question_id)
                if question is None:
                    raise ValueError(
                        f"Unknown CodeWorkout question {question_id!r} for student "
                        f"{_student_id(student)!r}."
                    )
                semantic_rubrics = question.get(
                    "semantic_rurbrics",
                    question.get("semantic_rubrics", []),
                )
                context = (
                    f"student={_student_id(student)!r}, " f"question={question_id!r}"
                )
                solution, scores = _normalise_grade(
                    response.get("llm_grading"),
                    semantic_rubrics,
                    context=context,
                )
                response["semantic_rubric_solution"] = solution
                response["semantic_rubric_scores"] = scores
                if solution != 0 and question_id not in retained_questions:
                    retained_responses.append(response)
                    retained_questions.add(question_id)
            if retained_responses:
                compacted_steps.append(
                    {"t": len(compacted_steps), "responses": retained_responses}
                )
        student["time_steps"] = compacted_steps


def prepare_codeworkout_train_valid_grades(
    raw_dataset: dict[str, Any],
    *,
    dataset_path: str | Path,
    grading_llm_config: Any,
    client_factory: Callable[..., Any] | None = None,
    code_language: str | None = None,
) -> Path:
    """Load or create train/valid grades, apply them, and filter trajectories.

    The saved artifact mirrors the original student/time-step/response layout.
    Only train and validation students are changed in ``raw_dataset``; test
    trajectories retain the fixed grades and filtering produced by the data
    conversion script.
    """
    model_name = llm_model_name(grading_llm_config)
    if model_name is None:
        raise ValueError(
            "grading_llm.model_name is required to prepare CodeWorkout "
            "train/validation grades."
        )

    dataset_path = Path(dataset_path)
    dataset_dir = dataset_path.parent
    code_language = normalize_code_language(
        code_language or infer_dataset_code_language(dataset_path)
    )
    included_ids = set().union(
        *(_load_split_ids(dataset_dir, split_name) for split_name in TRAIN_VALID_SPLITS)
    )
    selected_students = [
        student
        for student in raw_dataset.get("students", [])
        if _student_id(student) in included_ids
    ]
    selected_ids = {_student_id(student) for student in selected_students}
    missing_ids = included_ids - selected_ids
    if missing_ids:
        preview = ", ".join(repr(value) for value in sorted(missing_ids)[:5])
        raise ValueError(
            f"Dataset {dataset_path} is missing {len(missing_ids)} train/valid "
            f"student(s): {preview}."
        )

    questions_by_id = {
        str(question.get("id", "")): question
        for question in raw_dataset.get("questions", [])
    }
    result_path = grading_result_path(dataset_path, model_name)
    if result_path.is_file():
        with result_path.open(encoding="utf-8") as file:
            cached_students = json.load(file)
        copied = _copy_cached_grades(
            selected_students,
            cached_students,
            source=result_path,
        )
        logger.info("Loaded %d cached grading results from %s.", copied, result_path)
        reparsed = _reparse_failed_grades(selected_students, questions_by_id)
        if reparsed:
            _write_grading_results(result_path, selected_students)
            logger.info(
                "Reparsed and saved %d cached grading responses from %s.",
                reparsed,
                result_path,
            )

    pending_responses = [
        response
        for student in selected_students
        for _, response in _iter_response_refs(student)
        if not _has_grading_result(response)
    ]

    if pending_responses:
        logger.info(
            "Grading %d uncached CodeWorkout train/validation submissions with %s.",
            len(pending_responses),
            model_name,
        )
        batch_size, max_tokens, temperature = llm_call_config(
            grading_llm_config,
            len(pending_responses),
        )
        factory = client_factory or build_llm_client
        client = factory(grading_llm_config, purpose="grading")
        configure_token_usage_logging(
            client, result_path.with_suffix(".llm_usage"), phase="grading"
        )
        completed = 0
        try:
            if not supports_generation(client):
                raise TypeError("The grading LLM client cannot generate text.")
            starts = range(0, len(pending_responses), batch_size)
            for start in tqdm(starts, desc="Grading train/valid submissions"):
                batch_responses = pending_responses[start : start + batch_size]
                prompts: list[str] = []
                for response in batch_responses:
                    question_id = str(response.get("question_id", ""))
                    question = questions_by_id.get(question_id)
                    if question is None:
                        raise ValueError(
                            f"Unknown CodeWorkout question {question_id!r}."
                        )
                    semantic_rubrics = question.get(
                        "semantic_rurbrics",
                        question.get("semantic_rubrics", []),
                    )
                    prompts.append(
                        build_grading_prompt(
                            question=str(question.get("content", "")),
                            semantic_rubrics=semantic_rubrics,
                            code_submission=str(response.get("answer_text", "")),
                            compiler_response=_compiler_response(
                                response,
                                language=code_language,
                            ),
                            language=code_language,
                        )
                    )
                raw_grades = call_llm(
                    client,
                    prompts,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                for response, raw_grade in zip(batch_responses, raw_grades):
                    response["llm_raw_response"] = raw_grade
                    response["llm_grading_token_usage"] = response_token_usage(
                        raw_grade
                    )
                    question_id = str(response.get("question_id", ""))
                    question = questions_by_id[question_id]
                    semantic_rubrics = question.get(
                        "semantic_rurbrics",
                        question.get("semantic_rubrics", []),
                    )
                    try:
                        response["llm_grading"] = parse_grading_json(
                            raw_grade,
                            semantic_rubrics,
                        )
                        response["llm_parse_error"] = None
                    except ValueError as exc:
                        response["llm_grading"] = None
                        response["llm_parse_error"] = str(exc)
                    completed += 1
        finally:
            close_llm_client(client)
            if completed:
                _write_grading_results(result_path, selected_students)
                logger.info("Saved CodeWorkout grading results to %s.", result_path)
    elif not result_path.is_file():
        _write_grading_results(result_path, selected_students)

    _apply_grades_and_filter(selected_students, questions_by_id)
    logger.info(
        "Prepared %d CodeWorkout train/validation students using grader %s.",
        len(selected_students),
        model_name,
    )
    return result_path


__all__ = [
    "GRADING_PROMPT",
    "OpenAIResponsesClient",
    "batched_llm_call",
    "build_grading_prompt",
    "build_llm_client",
    "call_llm",
    "close_llm_client",
    "extract_openai_response_text",
    "format_semantic_rubric",
    "grading_result_path",
    "infer_dataset_code_language",
    "llm_call_config",
    "llm_model_name",
    "normalize_code_language",
    "normalize_rubric_text",
    "normalize_score_keys",
    "parse_grading_json",
    "prepare_codeworkout_train_valid_grades",
    "safe_model_name",
    "supports_generation",
    "validate_llm_grade",
]
