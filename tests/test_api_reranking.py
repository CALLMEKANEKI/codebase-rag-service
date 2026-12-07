from fastapi.testclient import TestClient

import api.main as api_main
from rag.config import Settings
from rag.generation.base import GenerationResult
from rag.generation.service import QueryService
from rag.retrieval.dense import RetrievedChunk


class FakeDenseRetriever:
    def retrieve(self, index_id, query, top_k=10):
        return [
            RetrievedChunk(
                {
                    "chunk_id": "first",
                    "text": "first candidate code",
                    "file_path": "src/first.py",
                    "start_line": 1,
                    "end_line": 1,
                },
                0.8,
                1,
                relevance_score=0.8,
            ),
            RetrievedChunk(
                {
                    "chunk_id": "second",
                    "text": "second candidate code",
                    "file_path": "src/second.py",
                    "start_line": 1,
                    "end_line": 1,
                },
                0.7,
                2,
                relevance_score=0.7,
            ),
        ][:top_k]


class FakeHybridRetriever:
    def __init__(self, dense, bm25):
        self.dense = dense

    def retrieve(self, index_id, query, top_k=10):
        return self.dense.retrieve(index_id, query, top_k=top_k)


class FakeLanguageModel:
    def generate(self, *, question, context):
        return GenerationResult("Answer [1].", 3, 1)


class FakeReranker:
    provider = "openrouter"
    model_name = "mongodb/rerank-2.5-lite"

    def __init__(self):
        self.calls = 0
        self.closed = False

    def rerank(self, query, candidates, *, top_k):
        self.calls += 1
        return [
            RetrievedChunk(
                item.chunk,
                score=0.9 - index / 10,
                rank=index + 1,
                relevance_score=item.relevance_score,
                hybrid_score=item.score,
                rerank_score=0.9 - index / 10,
            )
            for index, item in enumerate(reversed(candidates[:top_k]))
        ]

    def close(self):
        self.closed = True


def make_client(tmp_path, monkeypatch, reranker):
    settings = Settings(
        rag_api_key="test-key",
        reranker_provider="openrouter",
        openrouter_api_key="test-key",
        index_storage_path=tmp_path / "indexes",
        index_registry_path=tmp_path / "index_registry.sqlite",
    )
    index_root = tmp_path / "indexes" / "idx_demo"
    index_root.mkdir(parents=True)
    (index_root / "manifest.json").write_text("{}", encoding="utf-8")
    (index_root / "bm25.sqlite3").touch()
    monkeypatch.setattr(api_main, "BM25Retriever", lambda _path: object())
    monkeypatch.setattr(api_main, "HybridRetriever", FakeHybridRetriever)
    monkeypatch.setattr(api_main, "build_reranker", lambda _settings: reranker)
    service = QueryService(FakeDenseRetriever(), FakeLanguageModel())
    app = api_main.create_app(query_service=service, settings=settings)
    return TestClient(app), app


def test_query_rerank_true_uses_configured_provider_and_closes_it(
    tmp_path, monkeypatch
):
    reranker = FakeReranker()
    client, app = make_client(tmp_path, monkeypatch, reranker)

    with client:
        response = client.post(
            "/v1/query",
            headers={"X-API-Key": "test-key"},
            json={
                "index_id": "idx_demo",
                "question": "Which candidate is most relevant?",
                "top_k": 2,
                "debug": True,
                "options": {"mode": "hybrid", "rerank": True},
            },
        )
        assert response.status_code == 200
        assert reranker.calls == 1
        assert [item["chunk_id"] for item in response.json()["debug"]["retrieved"]] == [
            "second",
            "first",
        ]

    assert app.state.reranker is reranker
    assert reranker.closed


def test_query_rerank_false_does_not_construct_or_call_provider(tmp_path, monkeypatch):
    class UnusedReranker:
        def rerank(self, *args, **kwargs):
            raise AssertionError("reranker must not be called")

    reranker = UnusedReranker()
    client, app = make_client(tmp_path, monkeypatch, reranker)

    with client:
        response = client.post(
            "/v1/query",
            headers={"X-API-Key": "test-key"},
            json={
                "index_id": "idx_demo",
                "question": "Which candidate is most relevant?",
                "top_k": 2,
                "options": {"mode": "hybrid", "rerank": False},
            },
        )

    assert response.status_code == 200
    assert app.state.reranker is None


def test_multi_query_passes_configured_provider_to_each_retrieval(
    tmp_path, monkeypatch
):
    reranker = FakeReranker()
    client, _app = make_client(tmp_path, monkeypatch, reranker)
    captured = {}

    def fake_multi_query(**kwargs):
        captured.update(kwargs)
        return {"latency_ms": 1}

    monkeypatch.setattr(api_main, "run_multi_query", fake_multi_query)
    with client:
        response = client.post(
            "/v1/query/multi",
            headers={"X-API-Key": "test-key"},
            json={
                "question": "Compare these repositories",
                "scope": [
                    {
                        "repository_id": "repo-a",
                        "index_id": "idx_a",
                        "display_name": "A",
                    },
                    {
                        "repository_id": "repo-b",
                        "index_id": "idx_b",
                        "display_name": "B",
                    },
                ],
                "options": {"mode": "hybrid", "rerank": True},
            },
        )

    assert response.status_code == 200
    assert captured["rerank"] is True
    assert captured["reranker"] is reranker
