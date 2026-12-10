import pytest

from rag.config import Settings
from rag.retrieval import reranker_factory


def test_reranker_provider_defaults_to_local():
    settings = Settings()

    assert settings.reranker_provider == "local"
    assert settings.openrouter_reranker_model == "mongodb/rerank-2.5-lite"


def test_build_reranker_uses_configured_local_model(monkeypatch):
    captured = {}

    class FakeLocalReranker:
        def __init__(self, *, model_name):
            captured["model_name"] = model_name

    monkeypatch.setattr(reranker_factory, "CrossEncoderReranker", FakeLocalReranker)
    reranker_factory.build_reranker(
        Settings(reranker_provider="local", reranker_model="local/test-model")
    )

    assert captured == {"model_name": "local/test-model"}


def test_build_reranker_uses_openrouter_model_and_capped_timeout(monkeypatch):
    captured = {}

    class FakeOpenRouterReranker:
        def __init__(self, model_name, **kwargs):
            captured["model_name"] = model_name
            captured.update(kwargs)

    monkeypatch.setattr(reranker_factory, "OpenRouterReranker", FakeOpenRouterReranker)
    reranker_factory.build_reranker(
        Settings(
            reranker_provider="openrouter",
            openrouter_reranker_model="mongodb/rerank-2.5-lite",
            openrouter_api_key="test-key",
            openrouter_reranker_timeout_seconds=30,
        )
    )

    assert captured == {
        "model_name": "mongodb/rerank-2.5-lite",
        "api_key": "test-key",
        "timeout": 10,
        "total_timeout": 10,
    }


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (Settings(reranker_provider="unknown"), "RERANKER_PROVIDER"),
        (
            Settings(reranker_provider="openrouter", openrouter_api_key=""),
            "OPENROUTER_API_KEY",
        ),
    ],
)
def test_build_reranker_rejects_invalid_configuration(settings, message):
    with pytest.raises(ValueError, match=message):
        reranker_factory.build_reranker(settings)
