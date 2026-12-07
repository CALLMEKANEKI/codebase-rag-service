from __future__ import annotations

import pytest

import rag.embeddings.factory as factory
from rag.config import Settings


def test_embedding_provider_defaults_to_local():
    settings = Settings()
    assert settings.embedding_provider == "local"


def test_build_embedder_uses_configured_openrouter_model(monkeypatch):
    captured = {}

    class FakeOpenRouterEmbedder:
        def __init__(self, model_name, **kwargs):
            captured["model_name"] = model_name
            captured.update(kwargs)

    monkeypatch.setattr(factory, "OpenRouterEmbedder", FakeOpenRouterEmbedder)
    settings = Settings(
        embedding_provider="openrouter",
        openrouter_api_key="test-key",
        openrouter_embedding_model="qwen/qwen3-embedding-8b",
        openrouter_embedding_dimension=4096,
        llm_timeout_ms=30000,
    )

    result = factory.build_embedder(settings)

    assert isinstance(result, FakeOpenRouterEmbedder)
    assert captured == {
        "model_name": "qwen/qwen3-embedding-8b",
        "api_key": "test-key",
        "timeout": 30,
        "dimension": 4096,
    }


def test_build_embedder_rejects_unknown_provider():
    settings = Settings(embedding_provider="unknown")
    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER"):
        factory.build_embedder(settings)
