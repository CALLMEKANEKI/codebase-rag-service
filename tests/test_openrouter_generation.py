import logging

import httpx
import pytest

from rag.generation import openrouter
from rag.generation.base import LLMError
from rag.generation.openrouter import OpenRouterLanguageModel


def test_generation_logs_http_error_provider_body_and_exception(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="rag.generation.openrouter")
    original_client = httpx.Client
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                503,
                json={
                    "error": {
                        "message": "upstream temporarily unavailable",
                        "metadata": {"provider_name": "provider-A"},
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "backup/model",
                "provider": "provider-B",
                "choices": [
                    {"message": {"content": "Answer"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    monkeypatch.setattr(
        openrouter.httpx,
        "Client",
        lambda **kwargs: original_client(
            transport=httpx.MockTransport(handler),
            **kwargs,
        ),
    )

    llm = OpenRouterLanguageModel(
        api_key="test-key",
        models=["primary/model", "backup/model"],
    )
    try:
        result = llm.generate(question="question", context="context")
    finally:
        llm.close()

    assert result.text == "Answer"
    assert attempts == 2
    assert "exception=HTTPStatusError" in caplog.text
    assert "provider=provider-A" in caplog.text
    assert "status=503" in caplog.text
    assert "upstream temporarily unavailable" in caplog.text
    assert "provider=provider-B" in caplog.text


def test_generation_logs_transport_exception_type(monkeypatch, caplog):
    class FailingClient:
        def __init__(self, **kwargs):
            self.calls = 0

        def post(self, *args, **kwargs):
            self.calls += 1
            raise httpx.ConnectError("connection reset")

        def close(self):
            pass

    client = FailingClient()
    monkeypatch.setattr(openrouter.httpx, "Client", lambda **kwargs: client)

    llm = OpenRouterLanguageModel(
        api_key="test-key",
        models=["primary/model"],
    )
    try:
        with pytest.raises(LLMError, match="All configured OpenRouter models failed"):
            llm.generate(question="question", context="context")
    finally:
        llm.close()

    assert client.calls == 1
    assert "exception=ConnectError" in caplog.text
    assert "provider=unknown" in caplog.text
    assert "connection reset" in caplog.text
