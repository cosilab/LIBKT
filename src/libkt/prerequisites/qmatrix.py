"""
Automated Skill–Rubric Q-matrix construction (Step 1)
=====================================================

The **Q-matrix** maps rubrics to skills.  It can be:

1. **Predefined** — loaded from a CSV / JSON file.
2. **Prompt-constructed** — built by asking an LLM whether each rubric
   assesses each target skill.
3. **Embedding-constructed** — built from LLM embeddings of skill descriptions
   and rubric descriptions.

Embedding construction procedure
--------------------------------

1. Use the LLM to obtain embedding vectors for all N skills from their
   natural-language descriptions:  :math:`\\mathbf{e}_{S} \\in \\mathbb{R}^{N \\times d}`.
2. For each rubric *r* of question *q_j*, encode ``(question_content, rubric_description)``
   with the LLM to get :math:`\\mathbf{e}_{j,r} \\in \\mathbb{R}^d`.
3. Compute the loading / affinity vector:

   .. math::

       \\mathbf{l}_{j,r} = \\mathbf{e}_{S} \\cdot \\mathbf{e}_{j,r}

   The resulting matrix of shape ``(total_rubrics, N)`` is the soft Q-matrix.
   It can be binarised with a threshold or kept as-is.

This module is agnostic to the specific LLM backend; it expects either a
``prompting_fn`` callable that maps prompts to responses or an ``embedding_fn``
callable that converts text → tensor.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, List, Mapping, Optional, Sequence

import torch

from ..config import LLMConfig, QMatrixConfig
from ..data.schema import Dataset

logger = logging.getLogger(__name__)


class QMatrixConstructor:
    """Builds or loads a Q-matrix linking rubrics to skills.

    Parameters:
        config:       Q-matrix configuration.
        llm_config:   LLM configuration for prompt or embedding construction.
        dataset:      Parsed dataset (provides skill & question definitions).
        dataset_dir:  Optional dataset folder for LLM-constructed cache files.
    """

    def __init__(
        self,
        config: QMatrixConfig,
        llm_config: LLMConfig,
        dataset: Dataset,
        dataset_dir: str | Path | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.config = config
        self.llm_config = llm_config
        self.dataset = dataset
        self.dataset_dir = Path(dataset_dir) if dataset_dir is not None else None
        self.num_skills = dataset.num_skills
        self.total_rubrics = sum(q.num_rubrics for q in dataset.questions)
        self.device = device

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def construct(
        self,
        llm_client: Optional[object] = None,
    ) -> torch.Tensor | None:
        """Return the Q-matrix of shape ``(total_rubrics, num_skills)``.

        Dispatches to :meth:`load_predefined`, :meth:`build_from_prompts`, or
        :meth:`build_from_embeddings` depending on configuration.

        Parameters:
            llm_client:  An LLM client instance that can generate text or embeddings.
                         Required when ``config.construction_method`` is ``"prompts"``
                         or ``"embeddings"`` and no cache exists.

        Returns:
            Soft or binary Q-matrix tensor.
        """
        method = self.config.construction_method

        if method == "predefined":
            if self.config.predefined_path is None:
                logger.warning(
                    "No predefined Q-matrix path provided; using default uniform Q-matrix."
                )
                return None
            return self.load_predefined(self.config.predefined_path)

        elif method == "prompts":
            cached_path = self.cached_path
            if cached_path is not None:
                return self.load_cached(cached_path)

            if llm_client is None:
                raise ValueError(
                    "llm_client must be provided when " 'construction_method="prompts".'
                )

            llm_client.prepare_runner(mode="generate")
            qmatrix = self.build_from_prompts(llm_client.chat_template)
            cache_path = self.cache_path
            if cache_path is not None:
                self.save_cached(qmatrix, cache_path)
            return qmatrix

        elif method == "embeddings":
            cached_path = self.cached_path
            if cached_path is not None:
                return self.load_cached(cached_path)

            if llm_client is None:
                raise ValueError(
                    "llm_client must be provided when "
                    'construction_method="embeddings".'
                )

            llm_client.prepare_runner(mode="pooling")
            qmatrix = self.build_from_embeddings(llm_client.embed)
            cache_path = self.cache_path
            if cache_path is not None:
                self.save_cached(qmatrix, cache_path)
            return qmatrix

        raise ValueError(
            f"Unknown Q-matrix construction method: {method!r}. "
            'Expected one of "predefined", "prompts", "embeddings".'
        )

    @property
    def cache_path(self) -> Path | None:
        """Path for an LLM-constructed Q-matrix cache, if caching is enabled."""
        if self.dataset_dir is None:
            return None
        target_tag = (
            "_with_testcases"
            if any(
                str(getattr(rubric, "rubric_type", "semantic")).lower() == "testcase"
                for question in self.dataset.questions
                for rubric in question.rubrics
            )
            else ""
        )
        layout_tag = ""
        if hasattr(self.dataset, "incorub_source_rows"):
            layout = [(q.id, r.id) for q in self.dataset.questions for r in q.rubrics]
            digest = hashlib.sha256(json.dumps(layout).encode()).hexdigest()[:16]
            layout_tag = f"_incorub_{digest}"
        return self.dataset_dir / (
            f"qmatrix_{self.config.construction_method}{target_tag}_"
            f"{self.llm_model_tag}{layout_tag}.json"
        )

    @property
    def llm_model_tag(self) -> str:
        """Filesystem-safe LLM identifier used in constructed cache filenames."""
        return _safe_filename_part(self.llm_config.model_name)

    @property
    def source_cache_path(self) -> Path | None:
        """Standard cache whose rows an incremental rubric view selects."""
        source = getattr(self.dataset, "incorub_source_layout", None)
        if source is None:
            return None
        return QMatrixConstructor(
            self.config,
            self.llm_config,
            source,
            dataset_dir=self.dataset_dir,
            device=self.device,
        ).cache_path

    @property
    def cached_path(self) -> Path | None:
        """Existing cache to load, preferring the original dataset's matrix."""
        for path in (self.source_cache_path, self.cache_path):
            if path is not None and path.exists():
                return path
        return None

    def has_cached(self) -> bool:
        """Return whether an LLM-constructed Q-matrix cache exists."""
        return self.cached_path is not None

    # ------------------------------------------------------------------
    # Loading a predefined Q-matrix
    # ------------------------------------------------------------------

    def load_predefined(self, path: str | Path, beta: float = 1.0) -> torch.Tensor:
        """Load a Q-matrix from a file (CSV or JSON).

        CSV format: ``total_rubrics`` rows × ``num_skills`` columns, no header.
        JSON format: nested list of the same shape.
        If the matrix was saved for the original unfiltered dataset, rows for
        questions removed by ``load_dataset(..., filter_uninformative=True)`` are
        dropped so the returned matrix aligns with ``dataset.questions``.

        Returns:
            FloatTensor of shape ``(total_rubrics, num_skills)``.
        """
        path = Path(path)
        logger.info("Loading predefined Q-matrix from %s", path)

        if path.suffix == ".csv":
            rows = []
            with open(path) as f:
                reader = csv.reader(f)
                for row in reader:
                    rows.append([float(x) for x in row])
            qmatrix = torch.tensor(rows, dtype=torch.float, device=self.device)
        elif path.suffix == ".json":
            with open(path) as f:
                data = json.load(f)
            qmatrix = torch.tensor(data, dtype=torch.float, device=self.device)
        else:
            raise ValueError(f"Unsupported Q-matrix file format: {path.suffix}")

        qmatrix = beta * qmatrix.float()
        return self._align_predefined_to_dataset(qmatrix)

    def load_cached(self, path: str | Path) -> torch.Tensor:
        """Load a previously LLM-constructed Q-matrix cache."""
        logger.info("Loading cached LLM Q-matrix from %s", path)
        source_path = self.source_cache_path
        if source_path is not None and Path(path).resolve() == source_path.resolve():
            return self.load_predefined(path)
        if hasattr(self.dataset, "incorub_source_rows"):
            matrix = torch.tensor(
                json.loads(Path(path).read_text()),
                dtype=torch.float,
                device=self.device,
            )
            if matrix.shape != (self.total_rubrics, self.num_skills):
                raise ValueError(
                    "Incremental Q-matrix cache has an incompatible layout."
                )
            return matrix
        return self.load_predefined(path)

    def save_cached(self, qmatrix: torch.Tensor, path: str | Path) -> None:
        """Save an LLM-constructed Q-matrix cache as JSON in the dataset folder."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(qmatrix.detach().cpu().tolist(), f, indent=2)
        logger.info("Saved LLM Q-matrix cache to %s", path)

    def _align_predefined_to_dataset(self, qmatrix: torch.Tensor) -> torch.Tensor:
        """Align a predefined Q-matrix with the possibly filtered dataset."""
        source = getattr(self.dataset, "incorub_source_layout", None)
        if source is not None:
            constructor = QMatrixConstructor(
                self.config, self.llm_config, source, device=self.device
            )
            original = constructor._align_predefined_to_dataset(qmatrix)
            return original[self.dataset.incorub_source_rows]
        expected_shape = (self.total_rubrics, self.num_skills)
        if tuple(qmatrix.shape) == expected_shape:
            return qmatrix

        non_testcase_rubrics = [
            rubric
            for question in self.dataset.questions
            for rubric in question.rubrics
            if str(getattr(rubric, "rubric_type", "semantic")).lower() != "testcase"
        ]
        if tuple(qmatrix.shape) == (len(non_testcase_rubrics), self.num_skills):
            # A semantic-only predefined matrix remains useful for a
            # testcase-enabled run. Insert deterministic rows from each
            # testcase rubric's declared skill IDs.
            skill_to_column = {
                int(skill.id): column
                for column, skill in enumerate(self.dataset.skills)
            }
            rows: list[torch.Tensor] = []
            semantic_row = 0
            for question in self.dataset.questions:
                for rubric in question.rubrics:
                    if (
                        str(getattr(rubric, "rubric_type", "semantic")).lower()
                        != "testcase"
                    ):
                        rows.append(qmatrix[semantic_row])
                        semantic_row += 1
                        continue
                    row = torch.zeros(
                        self.num_skills,
                        dtype=qmatrix.dtype,
                        device=qmatrix.device,
                    )
                    skill_ids = rubric.skill_ids or question.skill_ids
                    for skill_id in skill_ids:
                        column = skill_to_column.get(int(skill_id))
                        if column is not None:
                            row[column] = 1.0
                    if not bool(row.any()):
                        row.fill_(1.0 / float(self.num_skills))
                    rows.append(row)
            logger.info(
                "Expanded semantic-only Q-matrix with %d testcase row(s).",
                self.total_rubrics - len(non_testcase_rubrics),
            )
            return torch.stack(rows)

        if qmatrix.ndim != 2 or qmatrix.shape[1] != self.num_skills:
            raise ValueError(
                "Q-matrix shape mismatch: expected "
                f"{expected_shape}, got {tuple(qmatrix.shape)}"
            )

        original_question_ids = getattr(self.dataset, "original_question_ids", [])
        original_question_num_rubrics = getattr(
            self.dataset, "original_question_num_rubrics", {}
        )
        if not original_question_ids or not original_question_num_rubrics:
            raise ValueError(
                "Q-matrix shape mismatch: expected "
                f"{expected_shape}, got {tuple(qmatrix.shape)}. "
                "No original question layout is available to filter predefined rows."
            )

        original_total_rubrics = sum(
            original_question_num_rubrics[qid] for qid in original_question_ids
        )
        if qmatrix.shape[0] != original_total_rubrics:
            raise ValueError(
                "Q-matrix shape mismatch: expected either filtered shape "
                f"{expected_shape} or original shape "
                f"({original_total_rubrics}, {self.num_skills}), got "
                f"{tuple(qmatrix.shape)}"
            )

        current_question_ids = {q.id for q in self.dataset.questions}
        keep_rows: list[int] = []
        cursor = 0
        dropped_rows = 0
        dropped_questions = 0
        for qid in original_question_ids:
            num_rubrics = original_question_num_rubrics[qid]
            row_indices = range(cursor, cursor + num_rubrics)
            if qid in current_question_ids:
                keep_rows.extend(row_indices)
            else:
                dropped_rows += num_rubrics
                dropped_questions += 1
            cursor += num_rubrics

        aligned = qmatrix[keep_rows, :]
        if tuple(aligned.shape) != expected_shape:
            raise ValueError(
                "Filtered predefined Q-matrix shape mismatch: expected "
                f"{expected_shape}, got {tuple(aligned.shape)}"
            )

        logger.info(
            "Dropped %d predefined Q-matrix rows for %d filtered questions.",
            dropped_rows,
            dropped_questions,
        )
        return aligned

    # ------------------------------------------------------------------
    # LLM-prompt-based construction
    # ------------------------------------------------------------------

    def build_from_prompts(
        self, prompting_fn: Callable[[List[str]], List[str]]
    ) -> torch.Tensor:
        """Construct the Q-matrix by prompting the LLM for each rubric-skill pair.

        All ``R x N`` prompts are collected first, then sent to the LLM in
        batches of ``llm_config.batch_size`` via a single batch call per chunk.
        This mirrors :class:`SkillGraphConstructor` and avoids one round-trip
        per pair.

        Parameters:
            prompting_fn: Callable that accepts a **list** of prompt strings and
                          returns a **list** of response strings of the same
                          length, such as ``VLLMClient.chat``.

        Returns:
            Binary Q-matrix of shape ``(total_rubrics, num_skills)``.
        """
        skills = self.dataset.skills
        batch_size = self.llm_config.batch_size or max(1, self.total_rubrics)
        qmatrix = torch.zeros(
            (self.total_rubrics, self.num_skills),
            dtype=torch.float,
            device=self.device,
        )

        pairs: List[tuple] = (
            []
        )  # (rubric_idx, skill_idx, question, rubric, skill, prompt)
        rubric_idx = 0
        for question in self.dataset.questions:
            for rubric in question.rubrics:
                for skill_idx, skill in enumerate(skills):
                    prompt = (
                        "You are an expert in educational assessment and knowledge tracing.\n\n"
                        "Determine whether the semantic rubric assesses the target skill. "
                        "Answer True when a learner needs the target skill to satisfy this "
                        "rubric criterion, even if other skills are also involved.\n\n"
                        f"Question:\n{question.content}\n\n"
                        f"Semantic rubric: {rubric.description}\n\n"
                        f"Target skill:\n"
                        f"  Name: {skill.name}\n"
                        f"  Description: {skill.description}\n\n"
                        'Answer with exactly one word "True" or "False" and nothing else.'
                    )
                    pairs.append(
                        (rubric_idx, skill_idx, question, rubric, skill, prompt)
                    )
                rubric_idx += 1

        total_pairs = len(pairs)
        logger.info(
            "build_from_prompts: querying %d rubric-skill pairs " "(batch_size=%d) ...",
            total_pairs,
            batch_size,
        )

        all_responses: List[str] = []
        all_prompts = [p for *_, p in pairs]
        for start in range(0, total_pairs, batch_size):
            batch_prompts = all_prompts[start : start + batch_size]
            try:
                batch_responses = prompting_fn(batch_prompts)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Batch prompt %d-%d failed: %s. Defaulting to False.",
                    start,
                    start + len(batch_prompts),
                    exc,
                )
                batch_responses = ["False"] * len(batch_prompts)
            all_responses.extend(batch_responses)
            logger.debug(
                "build_from_prompts: processed pairs %d-%d / %d",
                start,
                start + len(batch_prompts),
                total_pairs,
            )

        if len(all_responses) != total_pairs:
            raise ValueError(
                "Prompting function returned an unexpected number of responses: "
                f"expected {total_pairs}, got {len(all_responses)}."
            )

        for (
            rubric_idx,
            skill_idx,
            question,
            rubric,
            skill,
            _,
        ), response in zip(pairs, all_responses):
            is_related = _parse_true_false(response)
            if is_related:
                qmatrix[rubric_idx, skill_idx] = 1.0

            logger.debug(
                "Rubric-skill pair (%s/%s -> %s): %s",
                question.id,
                rubric.id,
                skill.name,
                is_related,
            )

        nonzero_pct = qmatrix.mean().item() * 100 if qmatrix.numel() else 0.0
        logger.info(
            "build_from_prompts: binary Q-matrix computed — shape %s, "
            "%.1f%% non-zero entries.",
            tuple(qmatrix.shape),
            nonzero_pct,
        )
        return qmatrix

    def revise_from_correlations(
        self,
        qmatrix: torch.Tensor,
        rubric_correlations: Sequence[Mapping[str, Any]],
        llm_client: object,
    ) -> torch.Tensor:
        """Revise selected Q-matrix rows using validation correlations.

        ``rubric_correlations`` is expected to use the report format produced
        by :mod:`libkt.analysis.compute_skill_rubric_correlation`. Only rows
        present in that sequence are queried or changed. A malformed response
        preserves the corresponding existing cell.
        """
        if llm_client is None:
            raise ValueError("llm_client is required for correlation-based revision.")
        prepare_runner = getattr(llm_client, "prepare_runner", None)
        if callable(prepare_runner):
            prepare_runner(mode="generate")
        prompting_fn = getattr(llm_client, "chat_template", None)
        if not callable(prompting_fn):
            raise TypeError("llm_client must provide a callable chat_template method.")
        return self.build_revision_from_correlations(
            qmatrix,
            rubric_correlations,
            prompting_fn,
        )

    def build_revision_from_correlations(
        self,
        qmatrix: torch.Tensor,
        rubric_correlations: Sequence[Mapping[str, Any]],
        prompting_fn: Callable[[List[str]], List[str]],
    ) -> torch.Tensor:
        """Build a revised matrix from pairwise correlation-aware prompts."""
        expected_shape = (self.total_rubrics, self.num_skills)
        current = (
            torch.as_tensor(qmatrix)
            .detach()
            .to(
                device=self.device,
                dtype=torch.float,
            )
        )
        if tuple(current.shape) != expected_shape:
            raise ValueError(
                f"Q-matrix must have shape {expected_shape}, got "
                f"{tuple(current.shape)}."
            )
        revised = current.clone()
        if not rubric_correlations:
            return revised

        rubric_contexts = [
            (question, local_index, rubric)
            for question in self.dataset.questions
            for local_index, rubric in enumerate(question.rubrics)
        ]
        skill_by_index = list(self.dataset.skills)
        batch_size = int(self.llm_config.batch_size or max(1, self.num_skills))

        pairs: list[tuple[int, int, str]] = []
        seen_rows: set[int] = set()
        for record in rubric_correlations:
            rubric_idx = _optional_nonnegative_int(record.get("question_rubric_idx"))
            if rubric_idx is None:
                rubric_idx = _rubric_global_index(
                    self.dataset,
                    record.get("source_question_id"),
                    record.get("rubric_index"),
                )
            if (
                rubric_idx is None
                or rubric_idx >= self.total_rubrics
                or rubric_idx in seen_rows
            ):
                logger.warning(
                    "Skipping Q-matrix revision record with unresolved rubric row: %s",
                    record.get("rubric_key"),
                )
                continue
            seen_rows.add(rubric_idx)

            question, _, rubric = rubric_contexts[rubric_idx]
            correlations = record.get("correlations", [])
            correlation_by_index: dict[int, Mapping[str, Any]] = {}
            for item in correlations:
                if not isinstance(item, Mapping):
                    continue
                skill_index = _optional_nonnegative_int(item.get("skill_index"))
                if skill_index is not None and skill_index < self.num_skills:
                    correlation_by_index[skill_index] = item

            for skill_idx, skill in enumerate(skill_by_index):
                correlation = correlation_by_index.get(skill_idx, {})
                value = correlation.get("correlation")
                rendered = "undefined" if value is None else f"{float(value):+.4f}"
                prompt = (
                    "You are an expert in educational assessment and knowledge tracing.\n\n"
                    "Decide whether the semantic rubric should be tagged with the "
                    "target skill. Use the question and rubric meaning as the primary "
                    "evidence. Use the correlations as diagnostic evidence "
                    "about a potentially missing or spurious tag; correlation alone is "
                    "not proof of causation.\n\n"
                    f"Question:\n{question.content}\n\n"
                    f"Semantic rubric:\n{rubric.description}\n\n"
                    "Target skill:\n"
                    f"  Name: {skill.name}\n"
                    f"  Description: {skill.description}\n"
                    f"  Correlation with rubric: {rendered}\n"
                    f"  Currently tagged: {'Yes' if current[rubric_idx, skill_idx] > 0 else 'No'}\n\n"
                    "Should this rubric be tagged with the target skill? Answer with "
                    'exactly one word "True" or "False" and nothing else.'
                )
                pairs.append((rubric_idx, skill_idx, prompt))

        logger.info(
            "Revising %d Q-matrix rubric row(s) with %d LLM prompts.",
            len(seen_rows),
            len(pairs),
        )
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            try:
                responses = prompting_fn([prompt for _, _, prompt in chunk])
                if isinstance(responses, str):
                    responses = [responses]
                if len(responses) != len(chunk):
                    raise ValueError(
                        "Prompting function returned an unexpected number of "
                        f"responses: expected {len(chunk)}, got {len(responses)}."
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Q-matrix revision prompts %d-%d failed; preserving existing "
                    "tags: %s",
                    start,
                    start + len(chunk),
                    exc,
                )
                continue

            for (rubric_idx, skill_idx, _), response in zip(chunk, responses):
                parsed = _try_parse_true_false(str(response))
                if parsed is None:
                    logger.warning(
                        "Could not parse Q-matrix revision response for row %d, "
                        "skill %d; preserving the existing tag.",
                        rubric_idx,
                        skill_idx,
                    )
                    continue
                revised[rubric_idx, skill_idx] = float(parsed)

        changed_entries = int(revised.ne(current).sum().item())
        changed_rows = int(revised.ne(current).any(dim=1).sum().item())
        logger.info(
            "Correlation-aware Q-matrix revision changed %d entries across %d rows.",
            changed_entries,
            changed_rows,
        )
        return revised

    # ------------------------------------------------------------------
    # LLM-embedding-based construction
    # ------------------------------------------------------------------

    def build_from_embeddings(
        self, embedding_fn: Callable[[str], torch.Tensor]
    ) -> torch.Tensor:
        """Construct the Q-matrix from LLM embeddings.

        Steps:
          1. Embed every skill description → ``e_S`` of shape ``(N, d)``.
          2. Embed every rubric (with question context) → ``e_R`` of shape ``(R, d)``.
          3. Compute cosine similarity:  ``Q = norm(e_S) · norm(e_R)^T`` → ``(R, N)``.
          4. Optionally binarise with ``config.threshold``.

        Parameters:
            embedding_fn:  ``text → tensor(d,)``.

        Returns:
            Q-matrix of shape ``(total_rubrics, num_skills)``.
        """
        logger.info("Constructing Q-matrix from LLM embeddings …")

        # 1) Skill embeddings
        skill_embs = self._embed_skills(embedding_fn)  # (N, d)

        # 2) Rubric embeddings (with question context)
        rubric_embs = self._embed_rubrics(embedding_fn)  # (R, d)

        # 3) Cosine similarity → soft Q-matrix
        skill_norm = torch.nn.functional.normalize(skill_embs, dim=1)  # (N, d)
        rubric_norm = torch.nn.functional.normalize(rubric_embs, dim=1)  # (R, d)
        qmatrix = rubric_norm @ skill_norm.T  # (R, N)

        logger.info(
            "Soft Q-matrix computed — shape %s, " "min=%.3f, max=%.3f, mean=%.3f",
            tuple(qmatrix.shape),
            qmatrix.min().item(),
            qmatrix.max().item(),
            qmatrix.mean().item(),
        )

        # 4) Optional binarisation
        if self.config.threshold is not None:
            q_binary = (qmatrix >= self.config.threshold).float()
            logger.info(
                "Binarised Q-matrix at threshold=%.2f — " "%.1f%% non-zero entries.",
                self.config.threshold,
                q_binary.mean().item() * 100,
            )
            return q_binary

        return qmatrix

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------

    def _embed_skills(self, embedding_fn: Callable) -> torch.Tensor:
        """Embed all skill descriptions.

        Returns:
            Tensor of shape ``(N, d)``.
        """
        texts = [
            f"Skill: {skill.name}. {skill.description}" for skill in self.dataset.skills
        ]
        return _embed_texts(embedding_fn, texts, device=self.device)

    def _embed_rubrics(self, embedding_fn: Callable) -> torch.Tensor:
        """Embed all rubrics (with question context).

        Returns:
            Tensor of shape ``(total_rubrics, d)``.
        """
        texts = []
        for question in self.dataset.questions:
            for rubric in question.rubrics:
                text = f"Question: {question.content}\n" f"Rubric: {rubric.description}"
                texts.append(text)
        return _embed_texts(embedding_fn, texts, device=self.device)


def _safe_filename_part(value: str) -> str:
    """Return a compact filesystem-safe token for an LLM/model name."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    return safe or "llm"


def _optional_nonnegative_int(value: Any) -> int | None:
    """Convert an integral identifier, rejecting booleans and negatives."""
    if value is None or isinstance(value, bool):
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    if not converted.is_integer() or converted < 0:
        return None
    return int(converted)


def _rubric_global_index(
    dataset: Dataset,
    question_id: Any,
    rubric_index: Any,
) -> int | None:
    """Resolve a question/local-rubric pair to its flattened matrix row."""
    local_index = _optional_nonnegative_int(rubric_index)
    if question_id is None or local_index is None:
        return None
    cursor = 0
    for question in dataset.questions:
        if str(question.id) == str(question_id):
            if local_index < len(question.rubrics):
                return cursor + local_index
            return None
        cursor += len(question.rubrics)
    return None


def _try_parse_true_false(response: str) -> bool | None:
    """Parse the first boolean token, returning ``None`` when absent."""
    tokens = re.findall(r"\btrue\b|\bfalse\b", str(response).lower())
    if not tokens:
        return None
    return tokens[0] == "true"


def _parse_true_false(response: str) -> bool:
    """Parse a one-word True/False LLM response, tolerating small drift."""
    parsed = _try_parse_true_false(response)
    return bool(parsed) if parsed is not None else False


def _embed_texts(
    embedding_fn: Callable, texts: Sequence[str], device: torch.device | str
) -> torch.Tensor:
    """Embed texts with either a batch-capable or single-text embedding function."""
    if not texts:
        raise ValueError("Cannot build a Q-matrix with no texts to embed.")

    if isinstance(texts, list):
        result = embedding_fn(texts, device=device)
    else:
        raise ValueError(
            "Expected a sequence of texts to embed, got a non-list sequence."
        )

    if isinstance(result, torch.Tensor):
        emb_matrix = result
    else:
        emb_matrix = torch.stack([emb for emb in result], dim=0)

    if emb_matrix.ndim == 1:
        emb_matrix = emb_matrix.unsqueeze(0)

    if emb_matrix.shape[0] != len(texts):
        raise ValueError(
            "Embedding function returned an unexpected number of embeddings: "
            f"expected {len(texts)}, got {emb_matrix.shape[0]}."
        )

    return emb_matrix.float()
