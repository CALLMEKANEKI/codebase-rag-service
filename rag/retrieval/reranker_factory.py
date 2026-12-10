from __future__ import annotations

from rag.config import Settings
from rag.retrieval.openrouter_reranker import OpenRouterReranker
from rag.retrieval.reranker import CrossEncoderReranker, Reranker

MAX_OPENROUTER_RERANK_TIMEOUT_SECONDS = 10.0


def build_reranker(settings: Settings) -> Reranker:
    """Build the configured API reranker, preserving the local default."""
    provider = settings.reranker_provider.strip().lower()
    if provider == "local":
        return CrossEncoderReranker(model_name=settings.reranker_model)
    if provider == "openrouter":
        if not settings.openrouter_api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is required when RERANKER_PROVIDER=openrouter"
            )
        timeout = min(
            settings.openrouter_reranker_timeout_seconds,
            MAX_OPENROUTER_RERANK_TIMEOUT_SECONDS,
        )
        return OpenRouterReranker(
            settings.openrouter_reranker_model,
            api_key=settings.openrouter_api_key,
            timeout=timeout,
            total_timeout=timeout,
        )
    raise ValueError("RERANKER_PROVIDER must be either 'local' or 'openrouter'")
