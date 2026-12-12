from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch

from ..config import LLMConfig, SkillGraphConfig
from ..data.schema import Dataset

logger = logging.getLogger(__name__)


class SkillGraphConstructor:
    """Builds or loads a directed prerequisite graph over skills.

    Parameters:
        config:       Skill-graph configuration.
        llm_config:   LLM configuration (used only when constructing from embeddings).
        dataset:      Parsed dataset (provides skill definitions).
        dataset_dir:  Optional dataset folder for LLM-constructed cache files.
    """

    def __init__(
        self,
        config: SkillGraphConfig,
        llm_config: LLMConfig,
        dataset: Dataset,
        dataset_dir: str | Path | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.config = config
        self.llm_config = llm_config
        self.dataset = dataset
        self.dataset_dir = Path(dataset_dir) if dataset_dir is not None else None
        self.device = device

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def construct(
        self,
        llm_client: Optional[object] = None,
    ) -> Dict[int, List[int]]:
        """Return a prerequisite map ``{skill_id: [prereq_skill_id, ...]}``.

        Dispatches to one of three strategies based on
        ``config.construction_method``:

        * ``"predefined"``  — reads directly from dataset skill metadata.
        * ``"prompts"``     — queries the LLM pairwise via *llm_client*.
        * ``"embeddings"``  — embeds skills and thresholds cosine similarity
                              via *llm_client*.

        Parameters:
            llm_client:  An LLM client instance that can generate embeddings. Required when
                         ``config.construction_method`` is ``"embeddings"`` and no cache
                         exists.
        """
        method = self.config.construction_method

        if method == "predefined":
            return self.load_predefined()

        if method == "prompts":
            cache_path = self.cache_path
            if cache_path is not None and cache_path.exists():
                return self.load_cached(cache_path)
            if llm_client is None:
                raise ValueError(
                    "llm_client must be provided when "
                    'construction_method="prompts".',
                )
            llm_client.prepare_runner(mode="generate")
            skill_graph = self.build_from_prompts(llm_client.chat_template)
            if cache_path is not None:
                self.save_cached(skill_graph, cache_path)
            return skill_graph

        if method == "embeddings":
            cache_path = self.cache_path
            if cache_path is not None and cache_path.exists():
                return self.load_cached(cache_path)
            if llm_client is None:
                raise ValueError(
                    "llm_client must be provided when "
                    'construction_method="embeddings".',
                )
            llm_client.prepare_runner(mode="pooling")
            skill_graph = self.build_from_embeddings(llm_client.embed)
            if cache_path is not None:
                self.save_cached(skill_graph, cache_path)
            return skill_graph

        if method == "human":
            human_path = self.human_path
            if human_path is not None and human_path.exists():
                return self.load_cached(human_path)

        raise ValueError(
            f"Unknown skill-graph construction method: {method!r}. "
            'Expected one of "predefined", "prompts", "embeddings", "human".'
        )

    @property
    def cache_path(self) -> Path | None:
        """Path for an LLM-constructed skill graph cache, if caching is enabled."""
        if self.dataset_dir is None:
            return None
        return (
            self.dataset_dir
            / f"skill_graph_{self.config.construction_method}_{self.llm_model_tag}.json"
        )

    @property
    def human_path(self) -> Path | None:
        """Path for a human-annotated skill graph, if available."""
        if self.dataset_dir is None:
            return None
        if self.config.construction_method != "human":
            return None
        return self.dataset_dir / "skill_graph_human.json"

    @property
    def llm_model_tag(self) -> str:
        """Filesystem-safe LLM identifier used in constructed cache filenames."""
        return _safe_filename_part(self.llm_config.model_name)

    def has_cached(self) -> bool:
        """Return whether an LLM-constructed skill graph cache exists."""
        path = self.cache_path
        return path is not None and path.exists()

    # ------------------------------------------------------------------
    # Loading a predefined Skill Graph
    # ------------------------------------------------------------------

    def load_predefined(self) -> Dict[int, List[int]]:
        """Construct the prerequisite map directly from dataset metadata."""
        prerequisite_map: Dict[int, List[int]] = {}
        for skill in self.dataset.skills:
            if skill.prerequisites:
                prerequisite_map[skill.id] = skill.prerequisites
        return prerequisite_map

    def load_cached(self, path: str | Path) -> Dict[int, List[int]]:
        """Load a previously LLM-constructed skill graph cache."""
        path = Path(path)
        logger.info("Loading cached LLM skill graph from %s", path)
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)

        valid_skill_ids = {skill.id for skill in self.dataset.skills}
        prerequisite_map: Dict[int, List[int]] = {}
        for raw_skill_id, raw_prereqs in raw.items():
            skill_id = int(raw_skill_id)
            prereqs = [int(prereq_id) for prereq_id in raw_prereqs]
            unknown_ids = [
                sid for sid in [skill_id, *prereqs] if sid not in valid_skill_ids
            ]
            if unknown_ids:
                raise ValueError(
                    "Cached skill graph references unknown skill ids: "
                    f"{sorted(set(unknown_ids))}"
                )
            if prereqs:
                prerequisite_map[skill_id] = prereqs
        return prerequisite_map

    def save_cached(
        self,
        prerequisite_map: Dict[int, List[int]],
        path: str | Path,
    ) -> None:
        """Save an LLM-constructed skill graph cache as JSON in the dataset folder."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            str(skill_id): [int(prereq_id) for prereq_id in prereqs]
            for skill_id, prereqs in sorted(prerequisite_map.items())
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info("Saved LLM skill graph cache to %s", path)

    # ------------------------------------------------------------------
    # LLM-prompt-based construction
    # ------------------------------------------------------------------

    def build_from_prompts(
        self, prompting_fn: Callable[[List[str]], List[str]]
    ) -> Dict[int, List[int]]:
        """Build a skill prerequisite graph by querying the LLM for each skill pair.

        All Nx(N-1) prompts are collected first, then sent to the LLM in
        batches of ``llm_config.batch_size`` via a single batch call per chunk.
        This avoids one round-trip per pair and lets the server schedule them
        efficiently.

        Parameters:
            prompting_fn:  Callable that accepts a **list** of prompt strings and
                           returns a **list** of response strings of the same
                           length, such as ``VLLMClient.chat``.

        Returns:
            Prerequisite map ``{skill_id: [prereq_skill_id, ...]}``.
        """
        skills = self.dataset.skills
        n = len(skills)
        batch_size = self.llm_config.batch_size
        prerequisite_map: Dict[int, List[int]] = {}

        # --- Step 1: build all (skill_b, skill_a, prompt) triples ------------
        pairs: List[tuple] = []  # (skill_b, skill_a, prompt)
        for skill_b in skills:
            for skill_a in skills:
                if skill_a.id == skill_b.id:
                    continue
                prompt = (
                    "You are an expert in educational knowledge graphs.\n\n"
                    "Determine whether Skill A is a **prerequisite** of Skill B, "
                    "meaning a learner must master Skill A *before* they can learn "
                    "Skill B.\n\n"
                    f"Skill A:\n"
                    f"  Name: {skill_a.name}\n"
                    f"  Description: {skill_a.description}\n\n"
                    f"Skill B:\n"
                    f"  Name: {skill_b.name}\n"
                    f"  Description: {skill_b.description}\n\n"
                    'Answer with exactly one word "True" or "False" and nothing else.'
                )
                pairs.append((skill_b, skill_a, prompt))

        total_pairs = len(pairs)
        logger.info(
            "build_from_prompts: querying %d ordered skill pairs "
            "(batch_size=%d) ...",
            total_pairs,
            batch_size,
        )

        # --- Step 2: send prompts in batches ---------------------------------
        all_responses: List[str] = []
        all_prompts = [p for _, _, p in pairs]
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

        # --- Step 3: parse responses and build map ---------------------------
        for (skill_b, skill_a, _), response in zip(pairs, all_responses):
            try:
                list_tokens = response.strip().split()
                list_tokens = [t.lower() for t in list_tokens if t]
                if "true" in list_tokens:
                    true_token_idx = list_tokens.index("true")
                else:
                    true_token_idx = len(list_tokens)  # no "true" token
                if "false" in list_tokens:
                    false_token_idx = list_tokens.index("false")
                else:
                    false_token_idx = len(list_tokens)  # no "false" token

                if true_token_idx < false_token_idx:
                    is_prerequisite = True
                else:
                    is_prerequisite = False
            except Exception:  # noqa: BLE001
                is_prerequisite = False

            if is_prerequisite:
                prerequisite_map.setdefault(skill_b.id, []).append(skill_a.id)

            logger.debug(
                "Pair (%s -> %s): %s",
                skill_a.name,
                skill_b.name,
                is_prerequisite,
            )

        logger.info(
            "build_from_prompts: found prerequisites for %d / %d skills.",
            len(prerequisite_map),
            n,
        )
        return prerequisite_map

    # ------------------------------------------------------------------
    # LLM-embedding-based construction
    # ------------------------------------------------------------------

    def build_from_embeddings(
        self, embedding_fn: Callable[[List[str]], torch.Tensor]
    ) -> Dict[int, List[int]]:
        """Build a skill prerequisite graph via LLM embeddings and cosine similarity.

        All skill texts are embedded in a **single batched call** to
        *embedding_fn* (which delegates to :meth:`EmbeddingExtractor.embed_texts`
        internally and respects ``llm_config.batch_size``).  Two skills *A* and
        *B* are considered related when their cosine similarity exceeds
        ``config.threshold``; both directed edges are recorded.

        Parameters:
            embedding_fn:  Callable that accepts a **list** of strings and
                           returns a ``(n, embedding_dim)`` :class:`torch.Tensor`.
                           Compatible with an
                           :class:`~libkt.llm.EmbeddingExtractor` instance
                           (its ``__call__`` dispatches to
                           :meth:`~libkt.llm.EmbeddingExtractor.embed_texts`
                           when given a list).

        Returns:
            Prerequisite map ``{skill_id: [prereq_skill_id, ...]}``.
        """
        skills = self.dataset.skills
        n = len(skills)
        threshold = self.config.threshold

        logger.info(
            "build_from_embeddings: embedding %d skills "
            "(threshold=%.2f, batch_size=%d) ...",
            n,
            threshold,
            self.llm_config.batch_size,
        )

        # --- Step 1: embed all skills in one batched call --------------------
        # Combine name + description so the embedding captures both label and
        # semantic meaning.  EmbeddingExtractor.__call__ dispatches a list to
        # embed_texts, which chunks internally by llm_config.batch_size.
        skill_texts = [f"Name: {s.name}\nDescription: {s.description}" for s in skills]
        emb_matrix = embedding_fn(skill_texts, device=self.device)  # (n, d)

        # L2-normalise rows for cosine similarity
        norms = emb_matrix.norm(dim=1, keepdim=True).clamp(min=1e-8)
        emb_norm = emb_matrix / norms  # (n, d)

        # --- Step 2: compute all-pairs cosine similarity ---------------------
        sim_matrix = emb_norm @ emb_norm.T  # (n, n)

        # --- Step 3: threshold and build prerequisite map --------------------
        prerequisite_map: Dict[int, List[int]] = {}
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                sim = sim_matrix[i, j].item()
                if sim >= threshold:
                    # skill j is treated as a prerequisite of skill i
                    prerequisite_map.setdefault(skills[i].id, []).append(skills[j].id)
                    logger.debug(
                        "Edge %s -> %s (cosine=%.4f)",
                        skills[j].name,
                        skills[i].name,
                        sim,
                    )

        logger.info(
            "build_from_embeddings: found prerequisites for %d / %d skills.",
            len(prerequisite_map),
            n,
        )
        return prerequisite_map


def _safe_filename_part(value: str) -> str:
    """Return a compact filesystem-safe token for an LLM/model name."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    return safe or "llm"
