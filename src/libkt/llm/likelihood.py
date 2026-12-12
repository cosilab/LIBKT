"""LLM answer likelihood utilities.

This module estimates

    p(answer | question, current skill states, observed rubric scores)

by asking vLLM for prompt-token log-probabilities of the answer text after a
conditioning prompt.  The raw probability is often extremely small for normal
answers, so the result keeps the summed and per-token log-likelihoods.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Tuple

import torch

from ..config import LLMConfig
from ..data.schema import Question, Skill
from .vllm_client import VLLMClient

EPS = 1e-300
CONTINUATION_CACHE_FILENAME = "score_continuations.sqlite"
CONTINUATION_CACHE_SCHEMA_VERSION = 1

logger = logging.getLogger(__name__)


class CacheOnlyLikelihoodClient:
    """Tokenizer-only client used when answer likelihoods must come from cache."""

    def __init__(self, config: LLMConfig, tokenizer: Any | None = None) -> None:
        self.config = config
        self.model = (
            getattr(config, "active_lora_model_name", None) or config.model_name
        )
        self.tokenizer = (
            tokenizer if tokenizer is not None else self._load_tokenizer(config)
        )

    @staticmethod
    def _load_tokenizer(config: LLMConfig) -> Any:
        if not config.model_name:
            raise ValueError(
                "likelihood_llm.model_name is required for cache-only likelihood "
                "mode because prompt cache keys depend on the model tokenizer."
            )

        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            config.model_name,
            local_files_only=True,
        )

    def prepare_runner(self, mode: str = "generate") -> None:
        """No-op compatibility hook for vLLM clients."""

    def score_continuations(
        self,
        prefixes: Sequence[str],
        continuations: Sequence[str],
    ) -> list[Mapping[str, Any]]:
        raise RuntimeError(
            "Cache-only answer likelihood mode encountered a cache miss. "
            "Populate the likelihood cache before running with --offline."
        )

    def close(self) -> None:
        """No resources to release."""


@dataclass
class LLMLikelihood:
    """Likelihood of one answer under an LLM scoring prompt."""

    likelihood: float
    log_likelihood: float | None = None
    num_tokens: int = 0
    token_logprobs: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.log_likelihood is None:
            self.log_likelihood = math.log(max(self.likelihood, EPS))

    def __repr__(self) -> str:
        return (
            "LLMLikelihood("
            f"likelihood={self.likelihood}, "
            f"log_likelihood={self.log_likelihood}, "
            f"num_tokens={self.num_tokens}"
            ")"
        )


SkillStates = Mapping[Any, Any] | Sequence[Any] | torch.Tensor
RubricScores = Sequence[int | float | bool | None] | torch.Tensor
BatchedSkillStates = Sequence[SkillStates] | torch.Tensor
BatchedRubricScores = Sequence[RubricScores] | torch.Tensor


class AnswerLikelihoodScorer:
    """Score answer likelihood with vLLM prompt log-probabilities."""

    def __init__(
        self,
        config: LLMConfig,
        client: VLLMClient | None = None,
        *,
        dataset_name: str | None = None,
        cache_dir: str | Path | None = "cache",
    ) -> None:
        self.config = config
        self._cache_only = bool(getattr(config, "cache_only", False))
        self._continuation_stats_cache: dict[tuple[str, str], dict[str, Any]] = {}
        llm_cache_name = (
            getattr(config, "active_lora_model_name", None) or config.model_name
        )
        self._continuation_cache_path = self._build_continuation_cache_path(
            cache_dir=cache_dir,
            dataset_name=dataset_name,
            llm_name=llm_cache_name,
            mode=config.mode,
        )
        self._continuation_cache_db: Any | None = None
        self._sqlite3: Any | None = None
        if self._cache_only:
            self._require_existing_continuation_cache()
        self._owns_client = client is None
        if client is None:
            client = (
                CacheOnlyLikelihoodClient(config)
                if self._cache_only
                else VLLMClient(config)
            )
        self.client = client
        if (
            not self._cache_only
            and self._continuation_cache_path is not None
            and getattr(client, "_token_usage_recorder", None) is None
        ):
            from .usage import configure_token_usage_logging

            configure_token_usage_logging(
                client, self._continuation_cache_path.parent, phase="likelihood"
            )
        self._open_continuation_cache()

    def likelihood(
        self,
        questions: Sequence[Question],
        answer_texts: Sequence[str],
        skills: Sequence[Skill],
        skill_states: BatchedSkillStates,
        observed_rubric_scores: BatchedRubricScores,
        *,
        batch_size: int | None = None,
        **kwargs: Any,
    ) -> list[LLMLikelihood]:
        """Return answer likelihoods for a batch of question/answer examples.

        ``skills`` is the full skill catalog for every example.  Question and
        rubric ``skill_ids`` are resolved directly against this list by
        ``Skill.id``.

        Each batch element may have a different number of skills or rubrics:
        pass ``skill_states`` and ``observed_rubric_scores`` as sequences whose
        i-th item belongs to the i-th question.  You may also pass one shared
        skill state mapping/vector, such as ``{0: True, 1: False}``, and it will
        be reused for every question.  Rectangular tensors are also accepted and
        are sliced on the first dimension.
        """
        questions_list = list(questions)
        answer_texts_list = list(answer_texts)
        batch_len = len(questions_list)

        self._validate_batch_length("answer_texts", answer_texts_list, batch_len)
        skill_states_list = self._normalize_skill_states_for_batch(
            "skill_states",
            skill_states,
            batch_len,
        )
        rubric_scores_list = self._normalize_rubric_scores_for_batch(
            "observed_rubric_scores",
            observed_rubric_scores,
            questions_list,
            batch_len,
        )
        skills_by_id = self._skills_by_id(skills)

        prefixes = [
            self.build_prompt_prefix(
                question=question,
                answer_text=answer_text,
                skills_by_id=skills_by_id,
                skill_states=per_question_skill_states,
                observed_rubric_scores=per_question_rubric_scores,
            )
            for question, answer_text, per_question_skill_states, per_question_rubric_scores in zip(
                questions_list,
                answer_texts_list,
                skill_states_list,
                rubric_scores_list,
            )
        ]
        continuations = [
            self.build_answer_continuation(answer_text)
            for answer_text in answer_texts_list
        ]

        stats_batch = self._score_continuations_cached(
            prefixes,
            continuations,
            batch_size=batch_size,
        )

        self._validate_batch_length("likelihood stats", stats_batch, batch_len)
        return [self._likelihood_from_stats(stats) for stats in stats_batch]

    def clear_cache(self) -> None:
        """Clear cached LLM continuation scores for this scorer instance."""
        self._continuation_stats_cache.clear()
        self._clear_continuation_cache_db()

    def close_cache(self) -> None:
        """Close the offline SQLite cache connection, if one is open."""
        self._close_continuation_cache()

    def close(self, *, close_client: bool | None = None) -> None:
        """Close cache resources and optionally the client owned by this scorer."""
        self._close_continuation_cache()
        self._continuation_stats_cache.clear()
        if close_client is None:
            close_client = getattr(self, "_owns_client", False)
        if not close_client:
            return

        client = getattr(self, "client", None)
        if client is not None and hasattr(client, "close"):
            client.close()
        self.client = None  # type: ignore[assignment]

    def __del__(self) -> None:
        if hasattr(self, "_continuation_cache_db"):
            self.close()

    def _score_continuations_cached(
        self,
        prefixes: Sequence[str],
        continuations: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> list[Mapping[str, Any]]:
        """Score continuations, reusing exact prompt/continuation cache hits."""
        prefixes_list = list(prefixes)
        continuations_list = list(continuations)
        batch_len = len(prefixes_list)
        self._validate_batch_length("continuations", continuations_list, batch_len)

        if batch_len == 0:
            return []
        if batch_size is None:
            batch_size = batch_len
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive; got {batch_size}.")

        stats_batch: list[dict[str, Any] | None] = [None] * batch_len
        missing_keys: set[tuple[str, str]] = set()
        pending_positions_by_key: dict[tuple[str, str], list[int]] = {}

        for idx, (prefix, continuation) in enumerate(
            zip(prefixes_list, continuations_list)
        ):
            key = (prefix, continuation)
            cached = self._continuation_stats_cache.get(key)
            if cached is not None:
                stats_batch[idx] = self._copy_stats(cached)
                continue
            if key in missing_keys:
                pending_positions_by_key[key].append(idx)
                continue

            missing_keys.add(key)
            pending_positions_by_key[key] = [idx]

        list_missing_keys = list(missing_keys)
        num_missing_keys = len(list_missing_keys)
        if self._cache_only and num_missing_keys:
            raise RuntimeError(
                "Cache-only answer likelihood mode found "
                f"{num_missing_keys} missing continuation score(s) in "
                f"{self._continuation_cache_path}. Populate the cache before "
                "running with --offline."
            )

        for start in range(0, num_missing_keys, batch_size):
            batch_keys = list_missing_keys[
                start : min(start + batch_size, num_missing_keys)
            ]
            batch_stats = self.client.score_continuations(
                [prefix for prefix, _ in batch_keys],
                [continuation for _, continuation in batch_keys],
            )
            self._validate_batch_length(
                "likelihood stats",
                batch_stats,
                len(batch_keys),
            )

            for key, stats in zip(
                batch_keys,
                batch_stats,
            ):
                stats_copy = self._copy_stats(stats)
                self._continuation_stats_cache[key] = stats_copy
                self._sync_continuation_cache_entry(key, stats_copy)
                for pending_position in pending_positions_by_key[key]:
                    stats_batch[pending_position] = self._copy_stats(stats_copy)

        if any(stats is None for stats in stats_batch):
            raise RuntimeError("Internal error: missing likelihood stats.")

        return [stats for stats in stats_batch if stats is not None]

    @property
    def continuation_cache_path(self) -> Path | None:
        """SQLite cache path for prompt/continuation stats, if enabled."""
        return self._continuation_cache_path

    @staticmethod
    def dataset_name_from_path(
        data_path: str | Path | None,
        *,
        fallback: str = "dataset",
    ) -> str:
        """Return a compact dataset cache name from an experiment data path."""
        if data_path is None:
            return fallback

        path = Path(data_path)
        if path.name == "dataset.json" and path.parent.name:
            return path.parent.name
        return path.stem or path.name or fallback

    @classmethod
    def _build_continuation_cache_path(
        cls,
        *,
        cache_dir: str | Path | None,
        dataset_name: str | None,
        llm_name: str,
        mode: str,
    ) -> Path | None:
        if cache_dir is None or dataset_name is None:
            return None

        dataset_tag = cls._safe_cache_part(dataset_name, fallback="dataset")
        llm_tag = cls._safe_cache_part(llm_name, fallback="llm")
        mode_tag = cls._safe_cache_part(mode, fallback="mode")
        return (
            Path(cache_dir)
            / dataset_tag
            / llm_tag
            / mode_tag
            / CONTINUATION_CACHE_FILENAME
        )

    def _require_existing_continuation_cache(self) -> None:
        cache_path = self._continuation_cache_path
        if cache_path is None:
            raise ValueError(
                "Cache-only answer likelihood mode requires a likelihood cache path."
            )
        if not cache_path.exists():
            raise FileNotFoundError(
                "Cache-only answer likelihood mode requested, but the cache file "
                f"does not exist: {cache_path}"
            )

    def _open_continuation_cache(self) -> None:
        cache_path = self._continuation_cache_path
        if cache_path is None:
            return

        try:
            import sqlite3

            self._sqlite3 = sqlite3
            if self._cache_only:
                cache_uri = cache_path.resolve().as_uri()
                self._continuation_cache_db = sqlite3.connect(
                    f"{cache_uri}?mode=ro",
                    timeout=30.0,
                    uri=True,
                )
            else:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                self._continuation_cache_db = sqlite3.connect(
                    cache_path,
                    timeout=30.0,
                )
                self._continuation_cache_db.execute("PRAGMA journal_mode=WAL")
                self._continuation_cache_db.execute("PRAGMA synchronous=NORMAL")
                self._ensure_continuation_cache_schema()
            self._load_continuation_cache_db()
        except (ImportError, OSError) as exc:
            if self._cache_only:
                raise RuntimeError(
                    f"Could not open answer likelihood cache at {cache_path}: {exc}"
                ) from exc
            logger.warning(
                "Offline answer likelihood cache at %s is disabled: %s",
                cache_path,
                exc,
            )
            self._close_continuation_cache()
        except self._sqlite3.Error as exc:
            if self._cache_only:
                raise RuntimeError(
                    f"Could not open answer likelihood cache at {cache_path}: {exc}"
                ) from exc
            logger.warning(
                "Could not open answer likelihood cache at %s: %s",
                cache_path,
                exc,
            )
            self._close_continuation_cache()

    def _ensure_continuation_cache_schema(self) -> None:
        if self._continuation_cache_db is None:
            return

        self._continuation_cache_db.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """)
        self._continuation_cache_db.execute("""
            CREATE TABLE IF NOT EXISTS continuation_stats (
                key_hash TEXT PRIMARY KEY,
                prefix TEXT NOT NULL,
                continuation TEXT NOT NULL,
                stats_json TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """)
        self._continuation_cache_db.execute(
            """
            INSERT OR REPLACE INTO metadata (key, value)
            VALUES ('schema_version', ?)
            """,
            (str(CONTINUATION_CACHE_SCHEMA_VERSION),),
        )
        self._continuation_cache_db.commit()

    def _load_continuation_cache_db(self) -> None:
        if self._continuation_cache_db is None:
            return

        loaded = 0
        skipped = 0
        cursor = self._continuation_cache_db.execute(
            "SELECT prefix, continuation, stats_json FROM continuation_stats"
        )
        for prefix, continuation, stats_json in cursor:
            try:
                stats = json.loads(stats_json)
                stats_copy = self._stats_for_storage(stats)
            except (TypeError, ValueError, KeyError) as exc:
                skipped += 1
                logger.debug("Skipping invalid likelihood cache row: %s", exc)
                continue

            self._continuation_stats_cache[(prefix, continuation)] = stats_copy
            loaded += 1

        if loaded or skipped:
            logger.info(
                "Loaded %d cached answer likelihood continuation scores from %s.",
                loaded,
                self._continuation_cache_path,
            )
        if skipped:
            logger.warning(
                "Skipped %d invalid answer likelihood cache rows from %s.",
                skipped,
                self._continuation_cache_path,
            )

    def _sync_continuation_cache_entry(
        self,
        key: tuple[str, str],
        stats: Mapping[str, Any],
    ) -> None:
        if self._continuation_cache_db is None:
            return

        prefix, continuation = key
        try:
            stats_json = json.dumps(self._stats_for_storage(stats), sort_keys=True)
            self._continuation_cache_db.execute(
                """
                INSERT OR REPLACE INTO continuation_stats
                    (key_hash, prefix, continuation, stats_json, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (
                    self._continuation_cache_key_hash(prefix, continuation),
                    prefix,
                    continuation,
                    stats_json,
                ),
            )
            self._continuation_cache_db.commit()
        except self._sqlite3.Error as exc:
            logger.warning(
                "Could not write answer likelihood cache at %s: %s",
                self._continuation_cache_path,
                exc,
            )
            self._close_continuation_cache()

    def _clear_continuation_cache_db(self) -> None:
        if self._continuation_cache_db is None:
            return

        try:
            self._continuation_cache_db.execute("DELETE FROM continuation_stats")
            self._continuation_cache_db.commit()
        except self._sqlite3.Error as exc:
            logger.warning(
                "Could not clear answer likelihood cache at %s: %s",
                self._continuation_cache_path,
                exc,
            )
            self._close_continuation_cache()

    def _close_continuation_cache(self) -> None:
        if self._continuation_cache_db is None:
            self._sqlite3 = None
            return

        try:
            self._continuation_cache_db.close()
        finally:
            self._continuation_cache_db = None
            self._sqlite3 = None

    @staticmethod
    def _continuation_cache_key_hash(prefix: str, continuation: str) -> str:
        key_bytes = prefix.encode("utf-8") + b"\x1f" + continuation.encode("utf-8")
        return hashlib.sha256(key_bytes).hexdigest()

    @staticmethod
    def _safe_cache_part(value: str, *, fallback: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")
        return safe or fallback

    @staticmethod
    def _stats_for_storage(stats: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "likelihood": float(stats["likelihood"]),
            "log_likelihood": float(stats["log_likelihood"]),
            "num_tokens": int(stats["num_tokens"]),
            "token_logprobs": [float(logprob) for logprob in stats["token_logprobs"]],
            "tokens": list(stats["tokens"]),
        }

    @staticmethod
    def _copy_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
        copied = dict(stats)
        if "token_logprobs" in copied:
            copied["token_logprobs"] = list(copied["token_logprobs"])
        return copied

    @staticmethod
    def _likelihood_from_stats(stats: Mapping[str, Any]) -> LLMLikelihood:
        return LLMLikelihood(
            likelihood=float(stats["likelihood"]),
            log_likelihood=float(stats["log_likelihood"]),
            num_tokens=int(stats["num_tokens"]),
            token_logprobs=list(stats["token_logprobs"]),
        )

    def build_user_prompt_content(
        self,
        question: Question,
        skills_by_id: Mapping[Any, Skill],
        skill_states: SkillStates,
        observed_rubric_scores: RubricScores,
        **kwargs: Any,
    ) -> str:
        skill_block = self._format_skill_states(
            skill_states,
            question=question,
            skills_by_id=skills_by_id,
        )
        # rubric_block = self._format_rubric_scores(
        #     question,
        #     observed_rubric_scores,
        #     skills_by_id=skills_by_id,
        #     skill_states=skill_states,
        # )
        return (
            "Write the exact answer a student would provide to the following question. "
            "Base the answer on the student's current skill levels provided below. "
            # "Each rubric score also lists the skills required by that rubric. "
            "Provide only the student's written answer without any additional commentary.\n\n"
            f"Question:\n{question.content}\n\n"
            f"Student's skill levels:\n{skill_block}\n\n"
            # f"Student's rubric scores:\n{rubric_block}\n\n"
            "Student answer:\n"
        )

    def build_prompt_prefix(
        self,
        question: Question,
        skills_by_id: Mapping[Any, Skill],
        skill_states: SkillStates,
        observed_rubric_scores: RubricScores,
        **kwargs: Any,
    ) -> str:
        prompt_prefix = self.build_user_prompt_content(
            question=question,
            skills_by_id=skills_by_id,
            skill_states=skill_states,
            observed_rubric_scores=observed_rubric_scores,
            **kwargs,
        )
        chat_template = getattr(self.client.tokenizer, "chat_template", None)
        if chat_template is not None:
            prompt_prefix = self.client.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_prefix}],
                tokenize=False,
                add_generation_prompt=True,
            )
            bos_token = getattr(self.client.tokenizer, "bos_token", None)
            if bos_token:
                prompt_prefix = prompt_prefix.replace(bos_token, "", 1)

        return prompt_prefix

    def build_answer_continuation(self, answer_text: str) -> str:
        eos_token = self.client.tokenizer.eos_token or ""
        return answer_text + eos_token

    def build_finetuning_pairs(
        self,
        question: Question,
        answer_text: str,
        skills_by_id: Mapping[Any, Skill],
        skill_states: SkillStates,
        observed_rubric_scores: RubricScores,
        **kwargs: Any,
    ) -> List[Tuple[str, str]]:
        prompt = self.build_user_prompt_content(
            question=question,
            skills_by_id=skills_by_id,
            skill_states=skill_states,
            observed_rubric_scores=observed_rubric_scores,
            **kwargs,
        )
        return [(prompt, answer_text)]

    @classmethod
    def _normalize_skill_states_for_batch(
        cls,
        name: str,
        values: SkillStates | BatchedSkillStates,
        batch_len: int,
    ) -> list[Any]:
        if isinstance(values, Mapping):
            return [values] * batch_len

        if isinstance(values, torch.Tensor):
            if values.ndim == 0:
                raise ValueError(
                    f"{name} must have a skill or batch dimension; got scalar tensor."
                )
            if values.ndim == 1:
                return [values] * batch_len
            cls._validate_batch_length(name, values, batch_len)
            return [values[i] for i in range(batch_len)]

        values_list = list(values)
        if (
            len(values_list) == batch_len
            and values_list
            and all(cls._is_context_container(item) for item in values_list)
        ):
            return values_list
        return [values_list] * batch_len

    @classmethod
    def _normalize_rubric_scores_for_batch(
        cls,
        name: str,
        values: RubricScores | BatchedRubricScores,
        questions: Sequence[Question],
        batch_len: int,
    ) -> list[Any]:
        if isinstance(values, torch.Tensor):
            if values.ndim == 0:
                if batch_len == 1:
                    return [values.reshape(1)]
                raise ValueError(
                    f"{name} must have a rubric or batch dimension; got scalar tensor."
                )
            if values.ndim == 1:
                if batch_len == 1:
                    return [values]
                if len(values) == batch_len and all(
                    q.num_rubrics <= 1 for q in questions
                ):
                    return [values[i].reshape(1) for i in range(batch_len)]
                return [values] * batch_len
            cls._validate_batch_length(name, values, batch_len)
            return [values[i] for i in range(batch_len)]

        values_list = list(values)
        if len(values_list) == batch_len and all(
            cls._is_context_container(item) for item in values_list
        ):
            return values_list
        if (
            len(values_list) == batch_len
            and all(not cls._is_context_container(item) for item in values_list)
            and all(q.num_rubrics <= 1 for q in questions)
        ):
            return [[item] for item in values_list]
        if len(values_list) == batch_len and batch_len == 1:
            return [values_list]
        return [values_list] * batch_len

    @staticmethod
    def _validate_batch_length(name: str, values: Any, expected_len: int) -> None:
        actual_len = len(values)
        if actual_len != expected_len:
            raise ValueError(
                f"{name} must have length {expected_len}; got {actual_len}."
            )

    @classmethod
    def _format_skill_states(
        cls,
        skill_states: SkillStates,
        *,
        question: Question,
        skills_by_id: Mapping[Any, Skill],
    ) -> str:
        relevant_ids = cls._question_skill_ids(question)

        if relevant_ids:
            items = []
            for skill_id in relevant_ids:
                skill = skills_by_id.get(skill_id)
                value = cls._skill_state_value(
                    skill_states,
                    skill_id,
                    skill,
                    relevant_ids,
                )
                items.append((skill_id, value, skill))
        else:
            items = [
                (key, value, skills_by_id.get(key))
                for key, value in cls._skill_state_items(skill_states)
            ]

        if not items:
            return "  (No skill data provided)"

        lines = []
        for key, value, skill in items:
            label = cls._skill_label(key, skill)
            details = cls._skill_details(skill)
            line = f'  - Skill "{label}": {cls._format_state_value(value)}\n'
            if details:
                line += f"    {details}"
            lines.append(line)
        return "\n".join(lines)

    @classmethod
    def _format_rubric_scores(
        cls,
        question: Question,
        observed_rubric_scores: RubricScores,
        *,
        skills_by_id: Mapping[Any, Skill],
        skill_states: SkillStates | None = None,
    ) -> str:
        if isinstance(observed_rubric_scores, torch.Tensor):
            scores = observed_rubric_scores.detach().cpu().flatten().tolist()
        else:
            scores = list(observed_rubric_scores)

        lines = []
        # relevant_ids = cls._question_skill_ids(question)
        for i, rubric in enumerate(question.rubrics):
            score = scores[i] if i < len(scores) else None
            lines.append(f"  - {rubric.description}: {cls._format_score_value(score)}")
        #     lines.extend(
        #         cls._format_rubric_skill_requirements(
        #             rubric.skill_ids,
        #             skills_by_id=skills_by_id,
        #             skill_states=skill_states,
        #             relevant_ids=relevant_ids,
        #         )
        #     )
        return "\n".join(lines) if lines else "  (No rubrics evaluated)"

    @classmethod
    def _format_rubric_skill_requirements(
        cls,
        skill_ids: Sequence[Any],
        *,
        skills_by_id: Mapping[Any, Skill],
        skill_states: SkillStates | None,
        relevant_ids: Sequence[Any],
    ) -> list[str]:
        if not skill_ids:
            return ["    Required mastery of skills: none specified"]

        lines = ["    Required mastery of the following skills:"]
        for skill_id in skill_ids:
            skill = skills_by_id.get(skill_id)
            label = cls._skill_label(skill_id, skill)
            line = f'      * Skill "{label}"'
            lines.append(line)
        return lines

    @staticmethod
    def _format_state_value(value: Any) -> str:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        if value is None:
            return "unknown"
        if isinstance(value, bool):
            return "MASTERED" if value else "NOT MASTERED"
        if isinstance(value, (int, float)):
            value_f = float(value)
            if value_f == 0.0:
                return "NOT MASTERED"
            if value_f == 1.0:
                return "MASTERED"
            # Translates probabilities into a natural percentage
            return f"{value_f * 100:.0f}% chance of mastery"
        return str(value)

    @staticmethod
    def _format_score_value(value: Any) -> str:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        if value is None:
            return "Not evaluated yet"
        if isinstance(value, bool):
            return "PASSED" if value else "FAILED"
        if isinstance(value, (int, float)):
            value_f = float(value)
            if value_f == 0.0:
                return "FAILED"
            if value_f == 1.0:
                return "PASSED"
            # Translates soft scores into natural partial credit
            return f"Partial credit ({value_f * 100:.0f}%)"
        return str(value)

    @staticmethod
    def _is_context_container(value: Any) -> bool:
        if isinstance(value, (str, bytes)):
            return False
        return isinstance(value, (Mapping, Sequence, torch.Tensor))

    @staticmethod
    def _skills_by_id(skills: Sequence[Skill]) -> dict[Any, Skill]:
        return {skill.id: skill for skill in skills}

    @classmethod
    def _skill_state_items(cls, skill_states: SkillStates) -> list[tuple[Any, Any]]:
        if isinstance(skill_states, torch.Tensor):
            values = skill_states.detach().cpu().flatten().tolist()
            return list(enumerate(values))
        if isinstance(skill_states, Mapping):
            items = list(skill_states.items())
            try:
                return sorted(items, key=lambda item: item[0])
            except TypeError:
                return items
        return list(enumerate(skill_states))

    @classmethod
    def _question_skill_ids(cls, question: Question | None) -> list[Any]:
        if question is None:
            return []

        seen = set()
        ids = []
        for skill_id in list(question.skill_ids) + [
            rubric_skill_id
            for rubric in question.rubrics
            for rubric_skill_id in rubric.skill_ids
        ]:
            if skill_id in seen:
                continue
            seen.add(skill_id)
            ids.append(skill_id)
        return ids

    @classmethod
    def _skill_state_value(
        cls,
        skill_states: SkillStates,
        skill_id: Any,
        skill: Skill | None,
        relevant_ids: Sequence[Any],
    ) -> Any:
        if isinstance(skill_states, torch.Tensor):
            values = skill_states.detach().cpu().flatten().tolist()
            return cls._skill_state_value_from_sequence(
                values,
                skill_id,
                relevant_ids,
            )

        if isinstance(skill_states, Mapping):
            candidate_keys = [skill_id, str(skill_id)]
            if skill is not None:
                candidate_keys.extend([skill.name, skill.description])
            for key in candidate_keys:
                if key in skill_states:
                    return skill_states[key]
            return None

        return cls._skill_state_value_from_sequence(
            list(skill_states),
            skill_id,
            relevant_ids,
        )

    @staticmethod
    def _skill_state_value_from_sequence(
        values: Sequence[Any],
        skill_id: Any,
        relevant_ids: Sequence[Any],
    ) -> Any:
        if (
            relevant_ids
            and len(values) == len(relevant_ids)
            and skill_id in relevant_ids
        ):
            return values[list(relevant_ids).index(skill_id)]

        if isinstance(skill_id, int) and 0 <= skill_id < len(values):
            return values[skill_id]

        return None

    @staticmethod
    def _skill_label(skill_id: Any, skill: Skill | None) -> str:
        if skill is not None and skill.name:
            return skill.name
        return str(skill_id)

    @staticmethod
    def _skill_details(
        skill: Skill | None,
    ) -> str:
        if skill is None:
            return ""

        if skill.description:
            return f"Description: {skill.description}"

        return ""
