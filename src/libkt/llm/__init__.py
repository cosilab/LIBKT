"""LLM integration sub-package — vLLM serving, embeddings, rubric scoring."""

from __future__ import annotations

from importlib import import_module

__all__ = [
    "LLMSFTFinetuner",
    "AnswerLikelihoodScorer",
    "BySkillAnswerLikelihoodScorer",
    "BySkillAnswerLikelihoodScorerV2",
    "CacheOnlyLikelihoodClient",
    "LLMLikelihood",
    "PredefinedScorer",
    "RubricScorer",
    "VerboseAnswerLikelihoodScorer",
    "VLLMClient",
    "VLLMOfflineClient",
]

_EXPORT_MODULES = {
    "LLMSFTFinetuner": ".finetuner",
    "AnswerLikelihoodScorer": ".likelihood",
    "BySkillAnswerLikelihoodScorer": ".likelihood_byskill",
    "BySkillAnswerLikelihoodScorerV2": ".likelihood_byskillv2",
    "CacheOnlyLikelihoodClient": ".likelihood",
    "LLMLikelihood": ".likelihood",
    "VerboseAnswerLikelihoodScorer": ".likelihood_verbose",
    "PredefinedScorer": ".scoring",
    "RubricScorer": ".scoring",
    "VLLMClient": ".vllm_client",
    "VLLMOfflineClient": ".vllm_offline_client",
}


def __getattr__(name: str):
    """Lazy-load LLM helpers so optional backends are imported only when used."""
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
