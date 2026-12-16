from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import replace
from typing import Any, Protocol

import httpx

from rag.retrieval.dense import RetrievedChunk


logger = logging.getLogger(__name__)


class PairScorer(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> Any: ...


class Reranker(Protocol):
    provider: str
    model_name: str

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """Optional local cross-encoder reranker, loaded only when first requested."""

    provider = "local"

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device: str = "auto",
        scorer: PairScorer | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._scorer = scorer
        self._scorer_lock = threading.Lock()
        self._predict_lock = threading.Lock()

    def _get_scorer(self) -> PairScorer:
        if self._scorer is None:
            with self._scorer_lock:
                if self._scorer is None:
                    try:
                        from sentence_transformers import CrossEncoder
                    except ImportError as exc:
                        raise RuntimeError(
                            "Install requirements-ml.txt to enable cross-encoder reranking"
                        ) from exc
                    kwargs = {} if self.device == "auto" else {"device": self.device}
                    self._scorer = CrossEncoder(self.model_name, **kwargs)
        return self._scorer

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not candidates:
            return []
        pairs = [
            (
                query,
                " ".join(
                    part
                    for part in (
                        str(item.chunk.get("file_path") or ""),
                        str(
                            item.chunk.get("qualname")
                            or item.chunk.get("symbol_name")
                            or ""
                        ),
                        str(item.chunk.get("text") or ""),
                    )
                    if part
                ),
            )
            for item in candidates
        ]
        with self._predict_lock:
            raw_scores = self._get_scorer().predict(pairs)
        scores = [float(score) for score in raw_scores]
        if len(scores) != len(candidates):
            raise ValueError("Reranker returned an unexpected number of scores")
        ordered = sorted(
            zip(candidates, scores, strict=True),
            key=lambda pair: (-pair[1], pair[0].rank),
        )
        return [
            RetrievedChunk(
                chunk=item.chunk,
                score=score,
                rank=rank,
                relevance_score=(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, score))))),
                hybrid_score=(
                    item.hybrid_score if item.hybrid_score is not None else item.score
                ),
                rerank_score=score,
                rerank_provider=self.provider,
            )
            for rank, (item, score) in enumerate(ordered[:top_k], start=1)
        ]


class RerankingRetriever:
    """Apply a cross-encoder to a bounded candidate pool from another retriever."""

    mode = "hybrid_rerank"

    def __init__(
        self,
        retriever,
        reranker: Reranker,
        *,
        candidate_multiplier: int = 4,
        max_candidates: int = 50,
        capture_trace: bool = False,
    ):
        if candidate_multiplier < 1 or max_candidates < 1:
            raise ValueError("candidate limits must be positive")
        self.retriever = retriever
        self.reranker = reranker
        self.candidate_multiplier = candidate_multiplier
        self.max_candidates = max_candidates
        self.capture_trace = capture_trace
        self.last_trace: dict | None = None

    @staticmethod
    def _trace_items(items: list[RetrievedChunk]) -> list[dict]:
        traced = []
        for item in items:
            chunk = item.chunk
            traced.append(
                {
                    "chunk_id": str(chunk.get("chunk_id") or ""),
                    "file_path": str(chunk.get("file_path") or ""),
                    "symbol": chunk.get("qualname") or chunk.get("symbol_name"),
                    "start_line": chunk.get("start_line"),
                    "end_line": chunk.get("end_line"),
                    "rank": item.rank,
                    "score": item.score,
                    "hybrid_score": item.hybrid_score,
                    "rerank_score": item.rerank_score,
                }
            )
        return traced

    def retrieve(self, index_id: str, query: str, top_k: int = 10):
        candidates_k = min(top_k * self.candidate_multiplier, self.max_candidates)
        candidates = self.retriever.retrieve(index_id, query, top_k=candidates_k)
        if not candidates:
            return []

        provider = getattr(self.reranker, "provider", "unknown")
        model_name = getattr(self.reranker, "model_name", "unknown")
        hybrid_scores = [
            item.hybrid_score if item.hybrid_score is not None else item.score
            for item in candidates
        ]
        started = time.perf_counter()
        try:
            ranked = self.reranker.rerank(query, candidates, top_k=top_k)
            if not isinstance(ranked, list) or not ranked:
                raise ValueError("Reranker returned no candidates")
            if len(ranked) < min(top_k, len(candidates)) or any(
                not isinstance(item, RetrievedChunk)
                or not any(item.chunk is candidate.chunk for candidate in candidates)
                for item in ranked
            ):
                raise ValueError("Reranker returned an incomplete candidate set")
            ranked = [
                replace(item, rerank_provider=provider)
                if item.rerank_provider is None
                else item
                for item in ranked
            ]
        except Exception as exc:  # noqa: BLE001 - preserve Hybrid results on any failure.
            latency_ms = (time.perf_counter() - started) * 1000
            status = (
                "timeout"
                if isinstance(exc, (TimeoutError, httpx.TimeoutException))
                else "fallback"
            )
            logger.warning(
                "Reranking status=%s provider=%s model=%s candidates=%d "
                "latency_ms=%.1f hybrid_scores=%s rerank_scores=[]",
                status,
                provider,
                model_name,
                len(candidates),
                latency_ms,
                hybrid_scores,
            )
            if self.capture_trace:
                self.last_trace = {
                    "status": status,
                    "candidate_count": len(candidates),
                    "hybrid_trace": getattr(self.retriever, "last_trace", None),
                    "candidate_pool": self._trace_items(candidates),
                    "reranked": self._trace_items(candidates[:top_k]),
                }
            return candidates[:top_k]

        if self.capture_trace:
            self.last_trace = {
                "status": "success",
                "candidate_count": len(candidates),
                "hybrid_trace": getattr(self.retriever, "last_trace", None),
                "candidate_pool": self._trace_items(candidates),
                "reranked": self._trace_items(ranked[:top_k]),
            }

        logger.info(
            "Reranking status=success provider=%s model=%s candidates=%d "
            "latency_ms=%.1f hybrid_scores=%s rerank_scores=%s",
            provider,
            model_name,
            len(candidates),
            (time.perf_counter() - started) * 1000,
            hybrid_scores,
            [
                item.rerank_score if item.rerank_score is not None else item.score
                for item in ranked
            ],
        )
        return ranked[:top_k]
