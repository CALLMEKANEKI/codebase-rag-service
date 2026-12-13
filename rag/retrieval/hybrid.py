from __future__ import annotations

from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.dense import DenseRetriever, RetrievedChunk


class HybridRetriever:
    """Fuse dense and BM25 rankings using Reciprocal Rank Fusion."""

    mode = "hybrid"

    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        *,
        rrf_k: int = 60,
        capture_trace: bool = False,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be positive")
        self.dense = dense
        self.bm25 = bm25
        self.rrf_k = rrf_k
        self.capture_trace = capture_trace
        self.last_trace: dict | None = None

    @staticmethod
    def _trace_item(result: RetrievedChunk) -> dict:
        chunk = result.chunk
        return {
            "chunk_id": str(chunk.get("chunk_id") or ""),
            "file_path": str(chunk.get("file_path") or ""),
            "symbol": chunk.get("qualname") or chunk.get("symbol_name"),
            "start_line": chunk.get("start_line"),
            "end_line": chunk.get("end_line"),
            "rank": result.rank,
            "score": result.score,
            "relevance_score": result.relevance_score,
        }

    def retrieve(
        self, index_id: str, query: str, top_k: int = 10
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        dense_results = self.dense.retrieve(index_id, query, top_k=top_k)
        lexical_results = self.bm25.retrieve(index_id, query, top_k=top_k)
        fused: dict[str, dict] = {}

        for result in dense_results:
            key = str(result.chunk.get("chunk_id") or id(result.chunk))
            item = fused.setdefault(
                key,
                {
                    "chunk": result.chunk,
                    "score": 0.0,
                    "dense_relevance": 0.0,
                    "lexical_relevance": 0.0,
                },
            )
            item["score"] += 1.0 / (self.rrf_k + result.rank)
            dense_relevance = (
                result.relevance_score
                if result.relevance_score is not None
                else result.score
            )
            item["dense_relevance"] = max(
                item["dense_relevance"],
                max(0.0, min(1.0, float(dense_relevance))),
            )

        for result in lexical_results:
            key = str(result.chunk.get("chunk_id") or id(result.chunk))
            item = fused.setdefault(
                key,
                {
                    "chunk": result.chunk,
                    "score": 0.0,
                    "dense_relevance": 0.0,
                    "lexical_relevance": 0.0,
                },
            )
            item["score"] += 1.0 / (self.rrf_k + result.rank)
            lexical_relevance = (
                result.relevance_score
                if result.relevance_score is not None
                else result.score / (result.score + 1.0)
            )
            item["lexical_relevance"] = max(
                item["lexical_relevance"],
                max(0.0, min(1.0, float(lexical_relevance))),
            )
        for item in fused.values():
            # Dense semantic similarity carries more weight; BM25 provides a
            # lexical boost without making a single shared token sufficient.
            item["relevance_score"] = (
                0.7 * item["dense_relevance"] + 0.3 * item["lexical_relevance"]
            )

        ordered = sorted(
            fused.values(),
            key=lambda item: (
                -item["score"],
                str(item["chunk"].get("chunk_id") or ""),
            ),
        )
        results = [
            RetrievedChunk(
                chunk=item["chunk"],
                score=item["score"],
                rank=rank,
                relevance_score=item["relevance_score"],
            )
            for rank, item in enumerate(ordered[:top_k], start=1)
        ]
        if self.capture_trace:
            self.last_trace = {
                "dense": [self._trace_item(item) for item in dense_results],
                "bm25": [self._trace_item(item) for item in lexical_results],
                "hybrid": [self._trace_item(item) for item in results],
            }
        return results
