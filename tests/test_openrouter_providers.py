import httpx
import pytest

from rag.embeddings.openrouter import OpenRouterEmbedder
from rag.retrieval import openrouter_reranker
from rag.retrieval.dense import RetrievedChunk
from rag.retrieval.openrouter_reranker import OpenRouterReranker


def make_client(handler):
    return httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="https://openrouter.ai/api/v1/",
    )


def test_openrouter_embedder_batches_and_normalizes_vectors():
    calls = []

    def handler(request):
        calls.append(request)
        payload = __import__("json").loads(request.content)
        data = [
            {"index": index, "embedding": [3.0, 4.0]}
            for index, _ in enumerate(payload["input"])
        ]
        return httpx.Response(
            200,
            json={"data": data, "usage": {"prompt_tokens": 7, "total_tokens": 7}},
        )

    client = make_client(handler)
    embedder = OpenRouterEmbedder(
        "vendor/embedding-model",
        api_key="test-key",
        batch_size=2,
        client=client,
    )
    vectors = embedder.embed_documents(["one", "two", "three"])

    assert len(calls) == 2
    assert all(request.url.path == "/api/v1/embeddings" for request in calls)
    assert vectors == [[0.6, 0.8]] * 3
    assert embedder.dim == 2
    assert embedder.usage == {"requests": 2, "prompt_tokens": 14, "total_tokens": 14}
    client.close()


def test_openrouter_embedder_retries_rate_limit(monkeypatch):
    attempts = 0
    monkeypatch.setattr("rag.embeddings.openrouter.time.sleep", lambda _: None)

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]},
        )

    client = make_client(handler)
    embedder = OpenRouterEmbedder(
        "vendor/embedding-model", api_key="test-key", client=client
    )
    assert embedder.embed_query("query") == [1.0, 0.0]
    assert attempts == 2
    client.close()


def test_openrouter_reranker_maps_results_to_original_candidates():
    def handler(request):
        assert request.url.path == "/api/v1/rerank"
        payload = __import__("json").loads(request.content)
        assert payload["documents"] == [
            "a.py alpha def alpha(): pass",
            "b.py beta def beta(): pass",
        ]
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.91},
                    {"index": 0, "relevance_score": 0.12},
                ],
                "usage": {"total_tokens": 32, "search_units": 1},
            },
        )

    client = make_client(handler)
    reranker = OpenRouterReranker(
        "vendor/rerank-model", api_key="test-key", client=client
    )
    candidates = [
        RetrievedChunk(
            chunk={
                "file_path": "a.py",
                "qualname": "alpha",
                "text": "def alpha(): pass",
            },
            score=0.8,
            rank=1,
            relevance_score=0.82,
        ),
        RetrievedChunk(
            chunk={"file_path": "b.py", "qualname": "beta", "text": "def beta(): pass"},
            score=0.7,
            rank=2,
            relevance_score=0.73,
        ),
    ]

    ranked = reranker.rerank("find beta", candidates, top_k=1)

    assert len(ranked) == 1
    assert ranked[0].chunk["file_path"] == "b.py"
    assert ranked[0].score == pytest.approx(0.91)
    assert ranked[0].hybrid_score == pytest.approx(0.7)
    assert ranked[0].relevance_score == pytest.approx(0.91)
    assert ranked[0].rerank_provider == "openrouter"
    assert ranked[0].rerank_score == pytest.approx(0.91)
    assert reranker.usage == {"requests": 1, "total_tokens": 32, "search_units": 1}
    client.close()


@pytest.mark.parametrize("status", [408, 429, 503])
def test_openrouter_reranker_retries_rate_limit_and_server_error(status, monkeypatch):
    attempts = 0
    monkeypatch.setattr(openrouter_reranker.time, "sleep", lambda _: None)

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(status, json={"error": "temporary"})
        return httpx.Response(
            200,
            json={"results": [{"index": 0, "relevance_score": 0.8}]},
        )

    client = make_client(handler)
    reranker = OpenRouterReranker(
        "vendor/rerank-model",
        api_key="test-key",
        client=client,
        max_retries=2,
    )
    result = reranker.rerank(
        "query",
        [RetrievedChunk({"text": "candidate"}, 0.5, 1, relevance_score=0.7)],
        top_k=1,
    )

    assert attempts == 2
    assert result[0].rerank_score == pytest.approx(0.8)
    assert result[0].hybrid_score == pytest.approx(0.5)
    assert result[0].relevance_score == pytest.approx(0.8)
    client.close()


def test_openrouter_reranker_does_not_retry_non_retryable_client_error():
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, json={"error": "invalid request"})

    client = make_client(handler)
    reranker = OpenRouterReranker(
        "vendor/rerank-model",
        api_key="test-key",
        client=client,
        max_retries=3,
    )
    with pytest.raises(RuntimeError, match="OpenRouter rerank request failed"):
        reranker.rerank(
            "query", [RetrievedChunk({"text": "candidate"}, 0.5, 1)], top_k=1
        )
    assert attempts == 1
    client.close()


def test_openrouter_reranker_total_timeout_bounds_retries(monkeypatch):
    clock = [0.0]
    attempts = 0
    monkeypatch.setattr(openrouter_reranker.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        openrouter_reranker.time,
        "sleep",
        lambda delay: clock.__setitem__(0, clock[0] + delay),
    )

    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, json={"error": "rate limited"})

    client = make_client(handler)
    reranker = OpenRouterReranker(
        "vendor/rerank-model",
        api_key="test-key",
        client=client,
        timeout=10,
        total_timeout=2,
        max_retries=5,
    )
    with pytest.raises(TimeoutError, match="time budget"):
        reranker.rerank(
            "query", [RetrievedChunk({"text": "candidate"}, 0.5, 1)], top_k=1
        )

    assert attempts == 2
    assert clock[0] == 2
    client.close()


def test_openrouter_reranker_closes_only_a_client_it_owns(monkeypatch):
    class FakeClient:
        def __init__(self, **kwargs):
            self.closed = False

        def close(self):
            self.closed = True

    injected = make_client(lambda _request: httpx.Response(200, json={"results": []}))
    owned = FakeClient()
    monkeypatch.setattr(openrouter_reranker.httpx, "Client", lambda **kwargs: owned)
    OpenRouterReranker("vendor/rerank-model", api_key="test-key").close()
    assert owned.closed

    OpenRouterReranker(
        "vendor/rerank-model",
        api_key="test-key",
        client=injected,
    ).close()
    assert not injected.is_closed
    injected.close()


def test_openrouter_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        OpenRouterEmbedder("vendor/embedding-model")
