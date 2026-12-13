from __future__ import annotations

import pytest

from rag.config import Settings
from rag.generation.factory import build_language_model
from rag.generation.openrouter import OpenRouterLanguageModel


def test_factory_builds_openrouter_from_ordered_free_model_list():
    settings = Settings(
        llm_provider="openrouter",
        openrouter_api_key="test-key",
        openrouter_models="first/model:free, second/model:free",
    )

    model = build_language_model(settings)

    assert isinstance(model, OpenRouterLanguageModel)
    assert model.models == ["first/model:free", "second/model:free"]
    assert model.max_output_tokens == 6000
    model.close()


def test_factory_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Allowed providers: gemini, openrouter"):
        build_language_model(Settings(llm_provider="unknown"))


def test_factory_requires_provider_key():
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY is required"):
        build_language_model(Settings(_env_file=None, llm_provider="openrouter"))



def test_factory_passes_custom_output_budget_to_openrouter():
    settings = Settings(
        llm_provider="openrouter",
        openrouter_api_key="test-key",
        openrouter_models="test/model",
        llm_max_output_tokens=4096,
    )

    model = build_language_model(settings)

    assert model.max_output_tokens == 4096
    model.close()


def test_settings_reject_non_positive_output_budget():
    with pytest.raises(ValueError, match="LLM_MAX_OUTPUT_TOKENS must be positive"):
        Settings(_env_file=None, llm_max_output_tokens=0)
