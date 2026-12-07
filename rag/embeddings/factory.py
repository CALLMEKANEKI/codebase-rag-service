from __future__ import annotations

from typing import Any

from rag.embeddings.openrouter import OpenRouterEmbedder
from rag.embeddings.sentence_transformer import SentenceTransformerEmbedder


def build_embedder(settings: Any):
    """Build the configured embedding provider for indexing and query runtime."""
    provider = settings.embedding_provider.strip().lower()
    if provider == "local":
        return SentenceTransformerEmbedder(
            model_name=settings.embedding_model,
            device=settings.embedding_device,
        )
    if provider == "openrouter":
        return OpenRouterEmbedder(
            settings.openrouter_embedding_model,
            api_key=settings.openrouter_api_key,
            timeout=settings.llm_timeout_ms / 1000,
            dimension=settings.openrouter_embedding_dimension,
        )
    raise ValueError(
        "EMBEDDING_PROVIDER must be either 'local' or 'openrouter'"
    )
