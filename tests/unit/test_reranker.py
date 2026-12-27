import logging

from rag.retrieval.dense import RetrievedChunk
from rag.retrieval.reranker import CrossEncoderReranker, RerankingRetriever


class FakeScorer:
    def predict(self, pairs):
        assert "dispatch_request" in pairs[0][1]
        return [0.1, 0.9]


def test_cross_encoder_reranker_reorders_candidates():
    candidates = [
        RetrievedChunk({"chunk_id": "a", "text": "dispatch_request"}, 0.9, 1),
        RetrievedChunk({"chunk_id": "b", "text": "other"}, 0.8, 2),
    ]
    reranker = CrossEncoderReranker(scorer=FakeScorer())
    results = reranker.rerank("how dispatch works", candidates, top_k=2)
    assert [item.chunk["chunk_id"] for item in results] == ["b", "a"]
    assert [item.rank for item in results] == [1, 2]
    assert results[0].hybrid_score == 0.8
    assert results[0].rerank_score == 0.9
    assert results[0].relevance_score > 0.5


def test_reranking_timeout_falls_back_to_original_order_and_logs(caplog):
    class BaseRetriever:
        def retrieve(self, index_id, query, top_k):
            return [
                RetrievedChunk({"chunk_id": "first"}, 0.8, 1, relevance_score=0.8),
                RetrievedChunk({"chunk_id": "second"}, 0.7, 2, relevance_score=0.7),
            ]

    class TimeoutReranker:
        provider = "openrouter"
        model_name = "mongodb/rerank-2.5-lite"

        def rerank(self, query, candidates, *, top_k):
            raise TimeoutError("deadline")

    caplog.set_level(logging.WARNING, logger="rag.retrieval.reranker")
    results = RerankingRetriever(BaseRetriever(), TimeoutReranker()).retrieve(
        "idx_test", "question", top_k=2
    )

    assert [item.chunk["chunk_id"] for item in results] == ["first", "second"]
    assert [item.score for item in results] == [0.8, 0.7]
    assert "status=timeout" in caplog.text
    assert "hybrid_scores=[0.8, 0.7]" in caplog.text
    assert "rerank_scores=[]" in caplog.text


def test_reranking_provider_error_falls_back_to_hybrid_order():
    class BaseRetriever:
        def retrieve(self, index_id, query, top_k):
            return [RetrievedChunk({"chunk_id": "hybrid"}, 0.8, 1)]

    class BrokenReranker:
        provider = "openrouter"
        model_name = "test/model"

        def rerank(self, query, candidates, *, top_k):
            raise RuntimeError("provider unavailable")

    results = RerankingRetriever(BaseRetriever(), BrokenReranker()).retrieve(
        "idx_test", "question", top_k=1
    )

    assert results[0].chunk["chunk_id"] == "hybrid"
    assert results[0].score == 0.8


def test_openrouter_score_is_preserved_as_relevance_score():
    class BaseRetriever:
        def retrieve(self, index_id, query, top_k):
            return [RetrievedChunk({"chunk_id": "candidate"}, 0.2, 1)]

    class OpenRouterReranker:
        provider = "openrouter"
        model_name = "mongodb/rerank-2.5-lite"

        def rerank(self, query, candidates, *, top_k):
            item = candidates[0]
            return [
                RetrievedChunk(
                    item.chunk,
                    score=0.95,
                    rank=1,
                    relevance_score=0.95,
                    hybrid_score=item.score,
                    rerank_score=0.95,
                )
            ]

    result = RerankingRetriever(BaseRetriever(), OpenRouterReranker()).retrieve(
        "idx_test", "question", top_k=1
    )[0]

    assert result.score == result.rerank_score == 0.95
    assert result.hybrid_score == 0.2
    assert result.relevance_score == 0.95
    assert result.rerank_provider == "openrouter"


def test_reranking_retriever_captures_candidate_pool_and_final_order():
    class BaseRetriever:
        def retrieve(self, index_id, query, top_k):
            return [
                RetrievedChunk({"chunk_id": "first", "file_path": "a.py"}, 0.8, 1),
                RetrievedChunk({"chunk_id": "second", "file_path": "b.py"}, 0.7, 2),
            ]

    class ReverseReranker:
        provider = "test"
        model_name = "test/reranker"

        def rerank(self, query, candidates, *, top_k):
            return [
                RetrievedChunk(
                    candidates[1].chunk,
                    0.95,
                    1,
                    hybrid_score=candidates[1].score,
                    rerank_score=0.95,
                ),
                RetrievedChunk(
                    candidates[0].chunk,
                    0.85,
                    2,
                    hybrid_score=candidates[0].score,
                    rerank_score=0.85,
                ),
            ][:top_k]

    retriever = RerankingRetriever(
        BaseRetriever(), ReverseReranker(), capture_trace=True
    )

    results = retriever.retrieve("idx", "question", top_k=1)

    assert [item.chunk["chunk_id"] for item in results] == ["second"]
    assert retriever.last_trace["status"] == "success"
    assert retriever.last_trace["candidate_count"] == 2
    assert [item["chunk_id"] for item in retriever.last_trace["candidate_pool"]] == [
        "first",
        "second",
    ]
    assert [item["chunk_id"] for item in retriever.last_trace["reranked"]] == ["second"]
