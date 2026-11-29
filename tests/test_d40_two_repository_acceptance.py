from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

from fastapi.testclient import TestClient

from api.main import create_app
from rag.config import Settings
from rag.generation.base import LLMError
from rag.generation.multi_query import run_multi_query
from rag.retrieval.dense import RetrievedChunk


class TwoRepositoryRetriever:
    """Deterministic two-repository fixture with intentionally similar symbols."""

    chunks: ClassVar[dict[str, list[dict[str, object]]]] = {
        "idx_api": [
            {
                "chunk_id": "api-orders-endpoint",
                "text": (
                    "@app.get('/api/orders/{order_id}')\n"
                    "def get_order(order_id: int):\n"
                    "    order = repository.get(order_id)\n"
                    "    return {'total_after_discount': order.total_after_discount}"
                ),
                "file_path": "api/main.py",
                "start_line": 10,
                "end_line": 13,
                "symbol_name": "get_order",
                "symbol_kind": "function",
            },
            {
                "chunk_id": "api-total-calculation",
                "text": (
                    "def calculate_total(order):\n"
                    "    return order.total_after_discount"
                ),
                "file_path": "api/orders.py",
                "start_line": 20,
                "end_line": 21,
                "symbol_name": "calculate_total",
                "symbol_kind": "function",
            },
        ],
        "idx_client": [
            {
                "chunk_id": "client-orders-call",
                "text": (
                    "def get_order(client, order_id):\n"
                    "    response = client.get(f'/api/orders/{order_id}')\n"
                    "    response.raise_for_status()\n"
                    "    return response.json()['total_after_discount']"
                ),
                "file_path": "client/orders.py",
                "start_line": 5,
                "end_line": 8,
                "symbol_name": "get_order",
                "symbol_kind": "function",
            },
            {
                "chunk_id": "client-total-consumer",
                "text": (
                    "def display_discounted_total(order_data):\n"
                    "    return order_data['total_after_discount']"
                ),
                "file_path": "client/display.py",
                "start_line": 30,
                "end_line": 31,
                "symbol_name": "display_discounted_total",
                "symbol_kind": "function",
            },
        ],
    }

    def retrieve(self, index_id, question, top_k=10):
        return [
            RetrievedChunk(chunk=chunk, score=0.9 - position / 100, rank=position)
            for position, chunk in enumerate(self.chunks[index_id][:top_k], start=1)
        ]


class RecordingLanguageModel:
    def __init__(self):
        self.calls = 0

    def generate(self, *, question, context):
        self.calls += 1
        assert "api/main.py" in context
        assert "client/orders.py" in context
        return SimpleNamespace(
            text=(
                "The API repository exposes the discounted total in its order "
                "response [1]. The client repository calls that endpoint and "
                "reads the same field from the JSON response [2]."
            ),
            input_tokens=20,
            output_tokens=30,
        )


class ReadyRegistry:
    rows: ClassVar[dict[str, dict[str, str]]] = {
        "idx_api": {"status": "ready", "commit_sha": "a" * 40},
        "idx_client": {"status": "ready", "commit_sha": "b" * 40},
    }

    def get(self, index_id):
        return self.rows.get(index_id)

    def mark_interrupted_jobs_failed(self):
        pass


def test_two_repository_query_keeps_duplicate_symbols_and_citation_provenance(
    tmp_path,
):
    for index_id in ("idx_api", "idx_client"):
        index_root = tmp_path / index_id
        index_root.mkdir()
        (index_root / "manifest.json").write_text("{}", encoding="utf-8")

    model = RecordingLanguageModel()
    query_service = SimpleNamespace(
        retriever=TwoRepositoryRetriever(),
        language_model=model,
    )

    result = run_multi_query(
        question=(
            "How does the API expose total_after_discount and how does the "
            "Python client consume it?"
        ),
        scope=[
            {
                "repository_id": "repo-api",
                "index_id": "idx_api",
                "display_name": "Orders API",
            },
            {
                "repository_id": "repo-client",
                "index_id": "idx_client",
                "display_name": "Python Client",
            },
        ],
        focus_repository_ids=[],
        top_k=4,
        mode="dense",
        rerank=False,
        query_service=query_service,
        registry=ReadyRegistry(),
        index_storage_path=tmp_path,
        debug=True,
    )

    assert result["execution_status"] == "completed"
    assert result["answer_status"] == "answered"
    assert [item["outcome"] for item in result["repository_outcomes"]] == [
        "searched_with_evidence",
        "searched_with_evidence",
    ]
    assert {item["repository_id"] for item in result["citations"]} == {
        "repo-api",
        "repo-client",
    }
    assert {item["index_id"] for item in result["citations"]} == {
        "idx_api",
        "idx_client",
    }
    assert {item["commit_sha"] for item in result["citations"]} == {
        "a" * 40,
        "b" * 40,
    }
    assert result["debug"]["context_source_count"] == 4
    assert model.calls == 1


def _make_api_client(tmp_path, language_model):
    settings = Settings(
        rag_api_key="test-key",
        index_storage_path=tmp_path,
        index_registry_path=tmp_path / "registry.sqlite",
    )
    service = SimpleNamespace(
        retriever=TwoRepositoryRetriever(),
        language_model=language_model,
    )
    app = create_app(query_service=service, settings=settings)
    app.state.registry = ReadyRegistry()
    index_root = tmp_path / "idx_api"
    index_root.mkdir(exist_ok=True)
    (index_root / "manifest.json").write_text("{}", encoding="utf-8")
    return TestClient(app)


def _single_repository_request(client):
    return client.post(
        "/v1/query/multi",
        headers={"X-API-Key": "test-key"},
        json={
            "question": "Explain total_after_discount",
            "scope": [
                {
                    "repository_id": "repo-api",
                    "index_id": "idx_api",
                    "display_name": "Orders API",
                }
            ],
            "focus_repository_ids": [],
        },
    )


def test_multi_query_endpoint_maps_generation_failure_to_502(tmp_path):
    class FailedLanguageModel:
        def generate(self, *, question, context):
            raise LLMError("provider unavailable")

    with _make_api_client(tmp_path, FailedLanguageModel()) as client:
        response = _single_repository_request(client)

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "LLM_ERROR"
    assert response.json()["error"]["details"] == {}


def test_multi_query_endpoint_maps_generation_timeout_to_504(tmp_path):
    class TimedOutLanguageModel:
        def generate(self, *, question, context):
            raise TimeoutError("provider timed out")

    with _make_api_client(tmp_path, TimedOutLanguageModel()) as client:
        response = _single_repository_request(client)

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "TIMEOUT"
    assert response.json()["error"]["details"] == {}
