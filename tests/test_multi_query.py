from __future__ import annotations

import threading
import time

from fastapi.testclient import TestClient

from api.main import create_app
from rag.config import Settings
from rag.generation import multi_query
from rag.generation.base import LLMError
from rag.generation.multi_query import AllIndexesUnavailable, run_multi_query


class FakeRetriever:
    def __init__(self, chunks_by_index):
        self.chunks_by_index = chunks_by_index

    def retrieve(self, index_id, question, top_k=10):
        return self.chunks_by_index.get(index_id, [])[:top_k]


class FakeLanguageModel:
    def __init__(self, text="Evidence found [1]."):
        self.text = text
        self.calls = 0

    def generate(self, *, question, context):
        self.calls += 1
        return type(
            "Generated",
            (),
            {"text": self.text, "input_tokens": 3, "output_tokens": 2},
        )()


class FakeRegistry:
    def __init__(self, rows):
        self.rows = rows

    def get(self, index_id):
        return self.rows.get(index_id)


def make_chunk(chunk_id, text):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "file_path": f"{chunk_id}.py",
        "start_line": 1,
        "end_line": 2,
        "symbol_name": "run",
    }


def make_result(chunk, score=0.9, rank=1, relevance_score=None):
    from rag.retrieval.dense import RetrievedChunk

    return RetrievedChunk(
        chunk=chunk,
        score=score,
        rank=rank,
        relevance_score=relevance_score,
    )


def setup(tmp_path, chunks, rows):
    root = tmp_path / "indexes"
    for index_id in rows:
        directory = root / index_id
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text("{}", encoding="utf-8")
    model = FakeLanguageModel()
    service = type(
        "Service",
        (),
        {
            "retriever": FakeRetriever(chunks),
            "language_model": model,
        },
    )()
    return root, service, model, FakeRegistry(rows)


def test_multi_query_uses_focused_evidence_without_searching_rest(tmp_path):
    rows = {
        "idx_a": {"status": "ready", "commit_sha": "a" * 40},
        "idx_b": {"status": "ready", "commit_sha": "b" * 40},
    }
    root, service, model, registry = setup(
        tmp_path,
        {
            "idx_a": [
                make_result(make_chunk("a1", "first")),
                make_result(make_chunk("a2", "second")),
            ]
        },
        rows,
    )
    result = run_multi_query(
        question="Explain this code",
        scope=[
            {"repository_id": "repo-a", "index_id": "idx_a", "display_name": "A"},
            {"repository_id": "repo-b", "index_id": "idx_b", "display_name": "B"},
        ],
        focus_repository_ids=["repo-a"],
        top_k=4,
        mode="dense",
        rerank=False,
        query_service=service,
        registry=registry,
        index_storage_path=root,
    )
    assert result["focus"]["fallback_triggered"] is False
    assert result["debug"] is None
    assert result["repository_outcomes"][1]["outcome"] == "not_searched"
    assert model.calls == 1


def test_multi_query_falls_back_inside_scope_and_keeps_citation_provenance(tmp_path):
    rows = {
        "idx_a": {"status": "ready", "commit_sha": "a" * 40},
        "idx_b": {"status": "ready", "commit_sha": "b" * 40},
    }
    root, service, model, registry = setup(
        tmp_path,
        {
            "idx_a": [
                make_result(
                    make_chunk("a1", "unrelated focused chunk"),
                    score=0.2,
                )
            ],
            "idx_b": [
                make_result(make_chunk("b1", "fallback one")),
                make_result(make_chunk("b2", "fallback two")),
            ],
        },
        rows,
    )
    model.text = "Fallback evidence found [2]."
    result = run_multi_query(
        question="Explain this code",
        scope=[
            {"repository_id": "repo-a", "index_id": "idx_a", "display_name": "A"},
            {"repository_id": "repo-b", "index_id": "idx_b", "display_name": "B"},
        ],
        focus_repository_ids=["repo-a"],
        top_k=4,
        mode="dense",
        rerank=False,
        query_service=service,
        registry=registry,
        index_storage_path=root,
    )
    assert result["focus"]["fallback_triggered"] is True
    assert result["focus"]["fallback_reason"] == "focused_evidence_insufficient"
    assert result["focus"]["fallback_repository_ids"] == ["repo-b"]
    assert all(
        "repository_id" in citation and "index_id" in citation
        for citation in result["citations"]
    )
    assert "fallback source" in result["answer"]
    assert model.calls == 1


def test_empty_retrieval_is_reported_as_no_evidence_not_failure(tmp_path):
    rows = {
        "idx_a": {"status": "ready", "commit_sha": "a" * 40},
    }
    root, service, _model, registry = setup(tmp_path, {}, rows)

    result = run_multi_query(
        question="Explain this code",
        scope=[{"repository_id": "repo-a", "index_id": "idx_a", "display_name": "A"}],
        focus_repository_ids=[],
        top_k=4,
        mode="dense",
        rerank=False,
        query_service=service,
        registry=registry,
        index_storage_path=root,
    )

    assert result["repository_outcomes"][0]["outcome"] == "searched_no_evidence"
    assert result["repository_outcomes"][0]["reason"] is None
    assert result["answer_status"] == "no_evidence"
    assert result["execution_status"] == "completed"


def test_multi_query_debug_returns_selected_context_provenance(tmp_path):
    rows = {
        "idx_a": {"status": "ready", "commit_sha": "a" * 40},
    }
    root, service, _model, registry = setup(
        tmp_path,
        {"idx_a": [make_result(make_chunk("a1", "focused evidence"))]},
        rows,
    )

    result = run_multi_query(
        question="Explain this code",
        scope=[{"repository_id": "repo-a", "index_id": "idx_a", "display_name": "A"}],
        focus_repository_ids=[],
        top_k=4,
        mode="dense",
        rerank=False,
        query_service=service,
        registry=registry,
        index_storage_path=root,
        debug=True,
    )

    assert result["debug"]["candidate_count"] == 1
    assert result["debug"]["fused_chunk_count"] == 1
    assert result["debug"]["context_source_count"] == 1
    selected = result["debug"]["selected_evidence"][0]
    assert selected["repository_id"] == "repo-a"
    assert selected["index_id"] == "idx_a"
    assert selected["commit_sha"] == "a" * 40
    assert selected["ref_id"] == 1
    assert selected["fused_rank"] == 1
    assert selected["score"] is not None


def test_multi_query_rejects_focus_outside_scope(tmp_path):
    root, service, _model, registry = setup(tmp_path, {}, {})
    try:
        run_multi_query(
            question="Explain this code",
            scope=[
                {"repository_id": "repo-a", "index_id": "idx_a", "display_name": "A"}
            ],
            focus_repository_ids=["repo-b"],
            top_k=4,
            mode="dense",
            rerank=False,
            query_service=service,
            registry=registry,
            index_storage_path=root,
        )
    except ValueError as exc:
        assert "subset" in str(exc)
    else:
        raise AssertionError("out-of-scope focus must be rejected")


def test_multi_query_reports_all_sources_unavailable(tmp_path):
    root, service, _model, registry = setup(tmp_path, {}, {})
    try:
        run_multi_query(
            question="Explain this code",
            scope=[
                {
                    "repository_id": "repo-a",
                    "index_id": "idx_missing",
                    "display_name": "A",
                }
            ],
            focus_repository_ids=[],
            top_k=4,
            mode="dense",
            rerank=False,
            query_service=service,
            registry=registry,
            index_storage_path=root,
        )
    except AllIndexesUnavailable as exc:
        assert exc.repository_outcomes[0]["reason"] == "index_not_found"
    else:
        raise AssertionError("all unavailable indexes must raise")


def test_multi_query_endpoint_rejects_focus_outside_scope(tmp_path):
    settings = Settings(
        rag_api_key="test-key",
        index_storage_path=tmp_path / "indexes",
        index_registry_path=tmp_path / "index_registry.sqlite",
    )
    service = type(
        "Service",
        (),
        {
            "retriever": FakeRetriever({}),
            "language_model": FakeLanguageModel(),
        },
    )()
    client = TestClient(create_app(query_service=service, settings=settings))
    response = client.post(
        "/v1/query/multi",
        headers={"X-API-Key": "test-key"},
        json={
            "question": "Explain this code",
            "scope": [
                {
                    "repository_id": "repo-a",
                    "index_id": "idx_a",
                    "display_name": "A",
                }
            ],
            "focus_repository_ids": ["repo-outside"],
        },
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_multi_query_endpoint_returns_503_when_all_indexes_are_unavailable(tmp_path):
    settings = Settings(
        rag_api_key="test-key",
        index_storage_path=tmp_path / "indexes",
        index_registry_path=tmp_path / "index_registry.sqlite",
    )
    service = type(
        "Service",
        (),
        {
            "retriever": FakeRetriever({}),
            "language_model": FakeLanguageModel(),
        },
    )()
    client = TestClient(create_app(query_service=service, settings=settings))
    response = client.post(
        "/v1/query/multi",
        headers={"X-API-Key": "test-key"},
        json={
            "question": "Explain this code",
            "scope": [
                {
                    "repository_id": "repo-a",
                    "index_id": "idx_missing",
                    "display_name": "A",
                }
            ],
            "focus_repository_ids": [],
        },
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "ALL_INDEXES_UNAVAILABLE"
    assert (
        response.json()["error"]["details"]["repository_outcomes"][0]["outcome"]
        == "unavailable"
    )


def test_multi_query_searches_scope_indexes_in_parallel(tmp_path):
    barrier = threading.Barrier(2)

    class ConcurrentRetriever:
        def retrieve(self, index_id, question, top_k=10):
            barrier.wait(timeout=2)
            return [make_result(make_chunk(index_id, f"evidence from {index_id}"))]

    rows = {
        "idx_a": {"status": "ready", "commit_sha": "a" * 40},
        "idx_b": {"status": "ready", "commit_sha": "b" * 40},
    }
    root, service, model, registry = setup(tmp_path, {}, rows)
    service.retriever = ConcurrentRetriever()

    result = run_multi_query(
        question="Explain this code",
        scope=[
            {"repository_id": "repo-a", "index_id": "idx_a", "display_name": "A"},
            {"repository_id": "repo-b", "index_id": "idx_b", "display_name": "B"},
        ],
        focus_repository_ids=[],
        top_k=4,
        mode="dense",
        rerank=False,
        query_service=service,
        registry=registry,
        index_storage_path=root,
    )

    assert [item["outcome"] for item in result["repository_outcomes"]] == [
        "searched_with_evidence",
        "searched_with_evidence",
    ]
    assert model.calls == 1


def test_timed_out_focus_source_does_not_block_in_scope_fallback(tmp_path, monkeypatch):
    from rag.generation import multi_query

    class SlowFocusRetriever:
        def retrieve(self, index_id, question, top_k=10):
            if index_id == "idx_a":
                time.sleep(0.08)
                return [make_result(make_chunk("a1", "late focus evidence"))]
            return [make_result(make_chunk("b1", "fallback evidence"))]

    monkeypatch.setattr(multi_query, "_PER_INDEX_TIMEOUT_SECONDS", 0.01)
    rows = {
        "idx_a": {"status": "ready", "commit_sha": "a" * 40},
        "idx_b": {"status": "ready", "commit_sha": "b" * 40},
    }
    root, service, model, registry = setup(tmp_path, {}, rows)
    service.retriever = SlowFocusRetriever()
    model.text = "Fallback evidence found [1]."

    result = run_multi_query(
        question="Explain this code",
        scope=[
            {"repository_id": "repo-a", "index_id": "idx_a", "display_name": "A"},
            {"repository_id": "repo-b", "index_id": "idx_b", "display_name": "B"},
        ],
        focus_repository_ids=["repo-a"],
        top_k=4,
        mode="dense",
        rerank=False,
        query_service=service,
        registry=registry,
        index_storage_path=root,
    )

    assert result["repository_outcomes"][0]["outcome"] == "failed"
    assert result["repository_outcomes"][0]["reason"] == "timeout"
    assert result["execution_status"] == "partial"
    assert result["repository_outcomes"][1]["outcome"] == "searched_with_evidence"
    assert result["focus"]["fallback_triggered"] is True
    assert result["focus"]["fallback_repository_ids"] == ["repo-b"]
    assert model.calls == 1


def test_timed_out_focus_preflight_does_not_block_in_scope_fallback(
    tmp_path, monkeypatch
):
    from rag.generation import multi_query

    class SlowFocusVectorStore:
        def collection_exists(self, index_id):
            if index_id == "idx_a":
                time.sleep(0.08)
            return True

    monkeypatch.setattr(multi_query, "_PER_INDEX_TIMEOUT_SECONDS", 0.01)
    rows = {
        "idx_a": {"status": "ready", "commit_sha": "a" * 40},
        "idx_b": {"status": "ready", "commit_sha": "b" * 40},
    }
    root, service, model, registry = setup(tmp_path, {}, rows)
    service.retriever = FakeRetriever(
        {"idx_b": [make_result(make_chunk("b1", "fallback evidence"))]}
    )
    model.text = "Fallback evidence found [1]."

    result = run_multi_query(
        question="Explain this code",
        scope=[
            {"repository_id": "repo-a", "index_id": "idx_a", "display_name": "A"},
            {"repository_id": "repo-b", "index_id": "idx_b", "display_name": "B"},
        ],
        focus_repository_ids=["repo-a"],
        top_k=4,
        mode="dense",
        rerank=False,
        query_service=service,
        registry=registry,
        index_storage_path=root,
        vector_store=SlowFocusVectorStore(),
    )

    assert result["repository_outcomes"][0]["outcome"] == "failed"
    assert result["repository_outcomes"][0]["reason"] == "timeout"
    assert result["repository_outcomes"][1]["outcome"] == "searched_with_evidence"
    assert result["focus"]["fallback_triggered"] is True
    assert model.calls == 1


def test_irrelevant_retrieved_chunks_are_reported_as_no_evidence(tmp_path):
    rows = {
        "idx_a": {"status": "ready", "commit_sha": "a" * 40},
    }
    root, service, _model, registry = setup(
        tmp_path,
        {
            "idx_a": [
                make_result(make_chunk("a1", "unrelated inventory UI"), score=0.21),
                make_result(
                    make_chunk("a2", "unrelated customer dashboard"), score=0.18
                ),
            ]
        },
        rows,
    )

    result = run_multi_query(
        question="Where is VAT tax calculated?",
        scope=[{"repository_id": "repo-a", "index_id": "idx_a", "display_name": "A"}],
        focus_repository_ids=[],
        top_k=8,
        mode="dense",
        rerank=False,
        query_service=service,
        registry=registry,
        index_storage_path=root,
    )

    source = result["repository_outcomes"][0]
    assert source["outcome"] == "searched_no_evidence"
    assert source["evidence_count"] == 0
    assert result["answer_status"] == "no_evidence"
    assert result["citations"] == []


def test_focus_falls_back_when_only_low_relevance_chunks_are_retrieved(tmp_path):
    rows = {
        "idx_a": {"status": "ready", "commit_sha": "a" * 40},
        "idx_b": {"status": "ready", "commit_sha": "b" * 40},
    }
    root, service, _model, registry = setup(
        tmp_path,
        {
            "idx_a": [
                make_result(
                    make_chunk(f"a{i}", "unrelated API endpoint documentation"),
                    score=0.2,
                )
                for i in range(1, 5)
            ],
            "idx_b": [
                make_result(
                    make_chunk(
                        "b1",
                        "client parses total_after_discount from API response",
                    ),
                    score=0.91,
                )
            ],
        },
        rows,
    )

    result = run_multi_query(
        question=(
            "How does the Python client read total_after_discount "
            "from the API response?"
        ),
        scope=[
            {"repository_id": "repo-a", "index_id": "idx_a", "display_name": "A"},
            {"repository_id": "repo-b", "index_id": "idx_b", "display_name": "B"},
        ],
        focus_repository_ids=["repo-a"],
        top_k=8,
        mode="dense",
        rerank=False,
        query_service=service,
        registry=registry,
        index_storage_path=root,
    )

    outcomes = {item["repository_id"]: item for item in result["repository_outcomes"]}
    assert result["focus"]["fallback_triggered"] is True
    assert outcomes["repo-a"]["outcome"] == "searched_no_evidence"
    assert outcomes["repo-a"]["evidence_count"] == 0
    assert outcomes["repo-b"]["outcome"] == "searched_with_evidence"
    assert outcomes["repo-b"]["evidence_count"] == 1
    assert result["answer_status"] == "answered"
    assert any(item["repository_id"] == "repo-b" for item in result["citations"])


def test_openrouter_rerank_uses_separate_provider_threshold_and_fails_closed():
    from rag.retrieval.dense import RetrievedChunk

    def item(chunk_id, score, *, provider="openrouter", relevance=None, rerank=None):
        return RetrievedChunk(
            make_chunk(chunk_id, "candidate text"),
            score=score,
            rank=1,
            relevance_score=relevance,
            rerank_score=rerank,
            rerank_provider=provider if rerank is not None else None,
        )

    # OpenRouter negatives from the Web VAT run: 0.25–0.29.
    negative = item("vat-negative", 0.27, relevance=0.27, rerank=0.27)
    # R03's unrelated repo-B chunk scored 0.43; it must stay below the gate.
    r03_false_positive = item("r03-b", 0.43, relevance=0.43, rerank=0.43)
    positive = item("positive", 0.77, relevance=0.77, rerank=0.77)
    boundary_below = item("below", 0.449, relevance=0.449, rerank=0.449)
    boundary_at = item("at", 0.45, relevance=0.45, rerank=0.45)
    # A reranker-only result without a usable relevance score must not pass.
    unscaled = item("unscaled", 0.99, relevance=None, rerank=0.99)
    # Legacy hybrid/dense scale keeps its own 0.45 threshold.
    legacy_keep = item("legacy-keep", 0.45, provider="hybrid", relevance=0.45)
    legacy_reject = item("legacy-reject", 0.449, provider="hybrid", relevance=0.449)

    assert multi_query._relevant_results(
        [
            negative,
            r03_false_positive,
            positive,
            boundary_below,
            boundary_at,
            unscaled,
            legacy_keep,
            legacy_reject,
        ]
    ) == [positive, boundary_at, legacy_keep]


def test_multi_repository_query_uses_injected_reranker_for_each_repository(
    tmp_path, monkeypatch
):
    class FakeHybridRetriever:
        def __init__(self, dense, bm25):
            self.dense = dense

        def retrieve(self, index_id, question, top_k):
            return self.dense.retrieve(index_id, question, top_k)

    class FakeReranker:
        provider = "openrouter"
        model_name = "mongodb/rerank-2.5-lite"

        def __init__(self):
            self.calls = []

        def rerank(self, query, candidates, *, top_k):
            self.calls.append([item.chunk["chunk_id"] for item in candidates])
            return [
                type(item)(
                    chunk=item.chunk,
                    score=0.9,
                    rank=rank,
                    relevance_score=0.9,
                    hybrid_score=item.score,
                    rerank_score=0.9,
                    rerank_provider=self.provider,
                )
                for rank, item in enumerate(candidates[:top_k], start=1)
            ]

    rows = {
        "idx_a": {"status": "ready", "commit_sha": "a" * 40},
        "idx_b": {"status": "ready", "commit_sha": "b" * 40},
    }
    root, service, model, registry = setup(
        tmp_path,
        {
            "idx_a": [
                make_result(
                    make_chunk("a1", "first source"), score=0.03, relevance_score=0.8
                )
            ],
            "idx_b": [
                make_result(
                    make_chunk("b1", "second source"), score=0.02, relevance_score=0.7
                )
            ],
        },
        rows,
    )
    for index_id in rows:
        (root / index_id / "bm25.sqlite3").touch()
    monkeypatch.setattr(multi_query, "BM25Retriever", lambda _root: object())
    monkeypatch.setattr(multi_query, "HybridRetriever", FakeHybridRetriever)
    reranker = FakeReranker()

    result = run_multi_query(
        question="Explain both sources",
        scope=[
            {"repository_id": "repo-a", "index_id": "idx_a", "display_name": "A"},
            {"repository_id": "repo-b", "index_id": "idx_b", "display_name": "B"},
        ],
        focus_repository_ids=[],
        top_k=4,
        mode="hybrid",
        rerank=True,
        query_service=service,
        registry=registry,
        index_storage_path=root,
        reranker=reranker,
    )

    assert sorted(reranker.calls) == [["a1"], ["b1"]]
    assert [item["outcome"] for item in result["repository_outcomes"]] == [
        "searched_with_evidence",
        "searched_with_evidence",
    ]
    assert model.calls == 1


def test_focus_generation_no_evidence_triggers_one_in_scope_fallback(tmp_path):
    class SequencedLanguageModel:
        def __init__(self):
            self.responses = ["NO_EVIDENCE", "Fallback evidence found [2]."]
            self.calls = 0

        def generate(self, *, question, context):
            self.calls += 1
            text = self.responses.pop(0)
            return type(
                "Generated",
                (),
                {"text": text, "input_tokens": 3, "output_tokens": 2},
            )()

    rows = {
        "idx_focus": {"status": "ready", "commit_sha": "a" * 40},
        "idx_scope": {"status": "ready", "commit_sha": "b" * 40},
    }
    root, service, _model, registry = setup(
        tmp_path,
        {
            "idx_focus": [
                make_result(
                    make_chunk("focus1", "Focus contains a relevant-looking chunk"),
                    score=0.91,
                )
            ],
            "idx_scope": [
                make_result(
                    make_chunk("scope1", "Scope contains the answer to the question"),
                    score=0.93,
                )
            ],
        },
        rows,
    )
    model = SequencedLanguageModel()
    service.language_model = model

    result = run_multi_query(
        question="Where is the requested behavior implemented?",
        scope=[
            {
                "repository_id": "repo-focus",
                "index_id": "idx_focus",
                "display_name": "Focused Repo",
            },
            {
                "repository_id": "repo-scope",
                "index_id": "idx_scope",
                "display_name": "Scope Repo",
            },
        ],
        focus_repository_ids=["repo-focus"],
        top_k=8,
        mode="dense",
        rerank=False,
        query_service=service,
        registry=registry,
        index_storage_path=root,
    )

    outcomes = {item["repository_id"]: item for item in result["repository_outcomes"]}
    assert model.calls == 2
    assert result["focus"]["fallback_triggered"] is True
    assert result["focus"]["fallback_reason"] == "focused_generation_no_evidence"
    assert result["focus"]["fallback_repository_ids"] == ["repo-scope"]
    assert outcomes["repo-focus"]["outcome"] == "searched_with_evidence"
    assert outcomes["repo-scope"]["outcome"] == "searched_with_evidence"
    assert result["answer_status"] == "answered"
    assert any(item["repository_id"] == "repo-scope" for item in result["citations"])
    assert "Scope Repo" in result["answer"]
    assert result["usage"] == {"input_tokens": 6, "output_tokens": 4}


def test_focus_fallback_timeout_preserves_no_evidence_and_first_usage(tmp_path):
    class FallbackTimeoutLanguageModel:
        def __init__(self):
            self.calls = 0

        def generate(self, *, question, context):
            self.calls += 1
            if self.calls == 1:
                return type(
                    "Generated",
                    (),
                    {"text": "NO_EVIDENCE", "input_tokens": 11, "output_tokens": 7},
                )()
            raise TimeoutError("fallback generation timed out")

    rows = {
        "idx_focus": {"status": "ready", "commit_sha": "a" * 40},
        "idx_scope": {"status": "ready", "commit_sha": "b" * 40},
    }
    root, service, _model, registry = setup(
        tmp_path,
        {
            "idx_focus": [make_result(make_chunk("focus1", "focused candidate"))],
            "idx_scope": [make_result(make_chunk("scope1", "fallback candidate"))],
        },
        rows,
    )
    model = FallbackTimeoutLanguageModel()
    service.language_model = model

    result = run_multi_query(
        question="Where is the behavior implemented?",
        scope=[
            {
                "repository_id": "repo-focus",
                "index_id": "idx_focus",
                "display_name": "Focus",
            },
            {
                "repository_id": "repo-scope",
                "index_id": "idx_scope",
                "display_name": "Scope",
            },
        ],
        focus_repository_ids=["repo-focus"],
        top_k=8,
        mode="dense",
        rerank=False,
        query_service=service,
        registry=registry,
        index_storage_path=root,
    )

    assert model.calls == 2
    assert result["focus"]["fallback_triggered"] is True
    assert result["focus"]["fallback_reason"] == "focused_generation_no_evidence"
    assert result["answer_status"] == "no_evidence"
    assert result["citations"] == []
    assert result["execution_status"] == "partial"
    assert result["usage"] == {"input_tokens": 11, "output_tokens": 7}


def test_focus_fallback_llm_error_preserves_no_evidence_and_first_usage(tmp_path):
    class FallbackErrorLanguageModel:
        def __init__(self):
            self.calls = 0

        def generate(self, *, question, context):
            self.calls += 1
            if self.calls == 1:
                return type(
                    "Generated",
                    (),
                    {"text": "NO_EVIDENCE", "input_tokens": 13, "output_tokens": 5},
                )()
            raise LLMError("provider failed")

    rows = {
        "idx_focus": {"status": "ready", "commit_sha": "a" * 40},
        "idx_scope": {"status": "ready", "commit_sha": "b" * 40},
    }
    root, service, _model, registry = setup(
        tmp_path,
        {
            "idx_focus": [make_result(make_chunk("focus1", "focused candidate"))],
            "idx_scope": [make_result(make_chunk("scope1", "fallback candidate"))],
        },
        rows,
    )
    model = FallbackErrorLanguageModel()
    service.language_model = model

    result = run_multi_query(
        question="Where is the behavior implemented?",
        scope=[
            {
                "repository_id": "repo-focus",
                "index_id": "idx_focus",
                "display_name": "Focus",
            },
            {
                "repository_id": "repo-scope",
                "index_id": "idx_scope",
                "display_name": "Scope",
            },
        ],
        focus_repository_ids=["repo-focus"],
        top_k=8,
        mode="dense",
        rerank=False,
        query_service=service,
        registry=registry,
        index_storage_path=root,
    )

    assert model.calls == 2
    assert result["answer_status"] == "no_evidence"
    assert result["citations"] == []
    assert result["execution_status"] == "partial"
    assert result["usage"] == {"input_tokens": 13, "output_tokens": 5}


def test_multi_query_endpoint_returns_200_when_fallback_generation_times_out(tmp_path):
    class FallbackTimeoutLanguageModel:
        def __init__(self):
            self.calls = 0

        def generate(self, *, question, context):
            self.calls += 1
            if self.calls == 1:
                return type(
                    "Generated",
                    (),
                    {"text": "NO_EVIDENCE", "input_tokens": 17, "output_tokens": 9},
                )()
            raise TimeoutError("fallback generation timed out")

    rows = {
        "idx_focus": {"status": "ready", "commit_sha": "a" * 40},
        "idx_scope": {"status": "ready", "commit_sha": "b" * 40},
    }
    root, service, _model, registry = setup(
        tmp_path,
        {
            "idx_focus": [make_result(make_chunk("focus1", "focused candidate"))],
            "idx_scope": [make_result(make_chunk("scope1", "fallback candidate"))],
        },
        rows,
    )
    model = FallbackTimeoutLanguageModel()
    service.language_model = model
    settings = Settings(
        rag_api_key="test-key",
        index_storage_path=root,
        index_registry_path=tmp_path / "index_registry.sqlite",
    )
    app = create_app(query_service=service, settings=settings)
    app.state.registry = registry

    client = TestClient(app)
    response = client.post(
        "/v1/query/multi",
        headers={"X-API-Key": "test-key"},
        json={
            "question": "Where is the behavior implemented?",
            "scope": [
                {
                    "repository_id": "repo-focus",
                    "index_id": "idx_focus",
                    "display_name": "Focus",
                },
                {
                    "repository_id": "repo-scope",
                    "index_id": "idx_scope",
                    "display_name": "Scope",
                },
            ],
            "focus_repository_ids": ["repo-focus"],
            "options": {"mode": "dense", "rerank": False},
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer_status"] == "no_evidence"
    assert payload["focus"]["fallback_reason"] == "focused_generation_no_evidence"
    assert payload["execution_status"] == "partial"
    assert payload["usage"] == {"input_tokens": 17, "output_tokens": 9}
