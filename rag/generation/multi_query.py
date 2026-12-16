from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any

import httpx

from rag.generation.base import LLMError
from rag.generation.citations import no_evidence_answer, validate_citations
from rag.generation.context import build_context
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.dense import RetrievedChunk
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.reranker import CrossEncoderReranker, Reranker, RerankingRetriever

logger = logging.getLogger(__name__)

# Legacy dense/BM25/local-cross-encoder relevance scale.
_MIN_RELEVANCE_SCORE = 0.45
# OpenRouter MongoDB Rerank 2.5 Lite returns a provider-specific [0, 1] score.
# Initial fixture calibration: negatives 0.25–0.29, positives >= 0.43.
# Keep this threshold independent from the legacy dense/hybrid threshold.
_MIN_OPENROUTER_RERANK_SCORE = 0.45
_PER_INDEX_TIMEOUT_SECONDS = 15.0
_MAX_SCOPE = 5
_RETRIEVAL_EXECUTOR = ThreadPoolExecutor(
    max_workers=_MAX_SCOPE,
    thread_name_prefix="rag-multi-retrieve",
)
_ORCHESTRATION_EXECUTOR = ThreadPoolExecutor(
    max_workers=_MAX_SCOPE,
    thread_name_prefix="rag-multi-orchestrate",
)
# Keep timed-out running retrievals from allowing an unbounded queue to build up.
# A slot is released only when the underlying worker actually finishes.
_RETRIEVAL_CAPACITY = threading.BoundedSemaphore(_MAX_SCOPE)
_ORCHESTRATION_CAPACITY = threading.BoundedSemaphore(_MAX_SCOPE)


def _release_retrieval_capacity(_future: Any) -> None:
    _RETRIEVAL_CAPACITY.release()


def _release_orchestration_capacity(_future: Any) -> None:
    _ORCHESTRATION_CAPACITY.release()


def _relevant_results(results: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Apply the score gate matching the score's producer and scale."""
    relevant = []
    for item in results:
        if not str(item.chunk.get("text") or "").strip():
            continue

        # A rerank score without its provider relevance value is not evidence.
        # Never silently accept an uncalibrated reranker-only score.
        if item.rerank_score is not None and item.relevance_score is None:
            continue

        score = item.relevance_score
        if score is None:
            score = item.score

        threshold = (
            _MIN_OPENROUTER_RERANK_SCORE
            if item.rerank_provider == "openrouter"
            else _MIN_RELEVANCE_SCORE
        )
        if float(score) >= threshold:
            relevant.append(item)
    return relevant



def _retrieve_for_index(
    *,
    index_id: str,
    question: str,
    top_k: int,
    mode: str,
    rerank: bool,
    query_service: Any,
    index_storage_path: Path,
    reranker: Reranker | None = None,
) -> list[RetrievedChunk]:
    dense = query_service.retriever
    if mode == "dense":
        retriever = dense
    elif mode == "bm25":
        retriever = BM25Retriever(index_storage_path)
    else:
        retriever = HybridRetriever(
            dense,
            BM25Retriever(index_storage_path),
        )
        if rerank:
            retriever = RerankingRetriever(
                retriever,
                reranker if reranker is not None else CrossEncoderReranker(),
            )
    return retriever.retrieve(index_id, question, top_k=top_k)


def _fuse_by_repository(
    results_by_repository: list[tuple[dict[str, str], list[RetrievedChunk]]],
    *,
    top_k: int,
) -> list[RetrievedChunk]:
    """Apply reciprocal-rank scoring and reserve one top candidate per repository."""
    fused_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    per_repository: list[list[dict[str, Any]]] = []

    for repository, results in results_by_repository:
        ranked: list[dict[str, Any]] = []
        for result in results:
            chunk = dict(result.chunk)
            chunk["repository_id"] = repository["repository_id"]
            chunk["index_id"] = repository["index_id"]
            chunk["display_name"] = repository["display_name"]
            chunk["commit_sha"] = repository.get("commit_sha")
            chunk["focused"] = repository.get("focused") == "true"
            chunk["used_as_fallback"] = repository.get("used_as_fallback") == "true"
            chunk_id = str(chunk.get("chunk_id") or "")
            key = (repository["index_id"], chunk_id or str(id(result.chunk)))
            item = fused_by_key.setdefault(
                key,
                {"chunk": chunk, "score": 0.0},
            )
            item["score"] += 1.0 / (60 + result.rank)
            if item not in ranked:
                ranked.append(item)
        ranked.sort(
            key=lambda item: (-item["score"], str(item["chunk"].get("chunk_id") or ""))
        )
        per_repository.append(ranked)

    # Reserve one high-ranked candidate per repository first, then fill the
    # remaining global budget by fused score. This balances sources without
    # discarding relevance ordering for the rest of the context.
    ordered: list[dict[str, Any]] = []
    for ranked in per_repository:
        if ranked and ranked[0] not in ordered:
            ordered.append(ranked[0])
            if len(ordered) == top_k:
                break

    remaining = [
        item for ranked in per_repository for item in ranked if item not in ordered
    ]
    remaining.sort(
        key=lambda item: (
            -item["score"],
            str(item["chunk"].get("repository_id") or ""),
            str(item["chunk"].get("chunk_id") or ""),
        )
    )
    ordered.extend(remaining[: max(0, top_k - len(ordered))])

    return [
        RetrievedChunk(chunk=item["chunk"], score=item["score"], rank=rank)
        for rank, item in enumerate(ordered[:top_k], start=1)
    ]


def run_multi_query(
    *,
    question: str,
    scope: list[dict[str, str]],
    focus_repository_ids: list[str],
    top_k: int,
    mode: str,
    rerank: bool,
    query_service: Any,
    registry: Any,
    index_storage_path: str | Path,
    vector_store: Any = None,
    reranker: Reranker | None = None,
    timeout_seconds: float = 60.0,
    debug: bool = False,
) -> dict[str, Any]:
    """Retrieve within the authorized Scope, expand soft Focus, and generate once."""
    started = time.monotonic()
    deadline = started + timeout_seconds
    storage_root = Path(index_storage_path)

    if not 1 <= len(scope) <= _MAX_SCOPE:
        raise ValueError("scope must contain between 1 and 5 repositories")
    repository_ids = [item["repository_id"] for item in scope]
    index_ids = [item["index_id"] for item in scope]
    if len(set(repository_ids)) != len(repository_ids) or len(set(index_ids)) != len(
        index_ids
    ):
        raise ValueError("scope repository_id and index_id values must be unique")
    if len(set(focus_repository_ids)) != len(focus_repository_ids):
        raise ValueError("focus_repository_ids must be unique")
    if not set(focus_repository_ids).issubset(repository_ids):
        raise ValueError("focus_repository_ids must be a subset of Scope")
    if mode not in {"dense", "bm25", "hybrid"}:
        raise ValueError("mode must be dense, bm25, or hybrid")
    if rerank and mode != "hybrid":
        raise ValueError("rerank requires hybrid mode")

    by_repository_id = {item["repository_id"]: item for item in scope}
    focused = (
        [by_repository_id[item] for item in focus_repository_ids]
        if focus_repository_ids
        else list(scope)
    )
    remaining = (
        [
            item
            for item in scope
            if item["repository_id"] not in set(focus_repository_ids)
        ]
        if focus_repository_ids
        else []
    )

    outcomes: dict[str, dict[str, Any]] = {}
    retrieved_groups: list[tuple[dict[str, str], list[RetrievedChunk]]] = []

    def search_repository(repository: dict[str, str], *, is_fallback: bool) -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("Multi-index request deadline elapsed")
        repository_id = repository["repository_id"]
        index_id = repository["index_id"]
        source_started = time.monotonic()
        source_deadline = min(deadline, source_started + _PER_INDEX_TIMEOUT_SECONDS)
        outcome = {
            "repository_id": repository_id,
            "index_id": index_id,
            "commit_sha": None,
            "outcome": "failed",
            "reason": "retrieval_error",
            "evidence_count": 0,
            "latency_ms": None,
        }
        outcomes[repository_id] = outcome

        row = registry.get(index_id)
        if time.monotonic() >= source_deadline:
            outcome.update(outcome="failed", reason="timeout")
            outcome["latency_ms"] = max(
                0, int((time.monotonic() - source_started) * 1000)
            )
            return
        if row is None:
            outcome.update(outcome="unavailable", reason="index_not_found")
            outcome["latency_ms"] = max(
                0, int((time.monotonic() - source_started) * 1000)
            )
            return
        outcome["commit_sha"] = row.get("commit_sha")
        if row.get("status") != "ready":
            outcome.update(outcome="unavailable", reason="index_not_ready")
            outcome["latency_ms"] = max(
                0, int((time.monotonic() - source_started) * 1000)
            )
            return

        index_root = storage_root / index_id
        if not (index_root / "manifest.json").is_file():
            outcome.update(outcome="unavailable", reason="index_not_found")
            outcome["latency_ms"] = max(
                0, int((time.monotonic() - source_started) * 1000)
            )
            return
        if mode in {"bm25", "hybrid"} and not (index_root / "bm25.sqlite3").is_file():
            outcome.update(outcome="unavailable", reason="storage_error")
            outcome["latency_ms"] = max(
                0, int((time.monotonic() - source_started) * 1000)
            )
            return
        if vector_store is not None and mode in {"dense", "hybrid"}:
            try:
                collection_exists = vector_store.collection_exists(index_id)
                if time.monotonic() >= source_deadline:
                    outcome.update(outcome="failed", reason="timeout")
                    outcome["latency_ms"] = max(
                        0, int((time.monotonic() - source_started) * 1000)
                    )
                    return
                if not collection_exists:
                    outcome.update(outcome="unavailable", reason="index_not_ready")
                    outcome["latency_ms"] = max(
                        0, int((time.monotonic() - source_started) * 1000)
                    )
                    return
            except (TimeoutError, httpx.TimeoutException):
                outcome.update(outcome="failed", reason="timeout")
                outcome["latency_ms"] = max(
                    0, int((time.monotonic() - source_started) * 1000)
                )
                return
            except Exception as exc:
                logger.warning(
                    "Vector-store availability check failed for %s",
                    index_id,
                    exc_info=exc,
                )
                outcome.update(outcome="unavailable", reason="storage_error")
                outcome["latency_ms"] = max(
                    0, int((time.monotonic() - source_started) * 1000)
                )
                return

        try:
            remaining_seconds = source_deadline - time.monotonic()
            if remaining_seconds <= 0:
                raise TimeoutError("Per-index request deadline elapsed")
            # Bound each source independently so a slow Focus index does not
            # consume the entire request budget and prevent in-Scope fallback.
            source_timeout = min(remaining_seconds, deadline - time.monotonic())
            if not _RETRIEVAL_CAPACITY.acquire(blocking=False):
                outcome.update(outcome="failed", reason="retrieval_capacity")
                outcome["latency_ms"] = max(
                    0, int((time.monotonic() - source_started) * 1000)
                )
                return
            try:
                retrieval = _RETRIEVAL_EXECUTOR.submit(
                    _retrieve_for_index,
                    index_id=index_id,
                    question=question,
                    top_k=min(20, max(top_k, 1)),
                    mode=mode,
                    rerank=rerank,
                    query_service=query_service,
                    index_storage_path=storage_root,
                    reranker=reranker,
                )
            except BaseException:
                _RETRIEVAL_CAPACITY.release()
                raise
            retrieval.add_done_callback(_release_retrieval_capacity)
            try:
                candidates = _relevant_results(retrieval.result(timeout=source_timeout))
            except FutureTimeoutError:
                retrieval.cancel()
                outcome.update(outcome="failed", reason="timeout")
                outcome["latency_ms"] = max(
                    0, int((time.monotonic() - source_started) * 1000)
                )
                return
        except (TimeoutError, httpx.TimeoutException):
            outcome.update(outcome="failed", reason="timeout")
            outcome["latency_ms"] = max(
                0, int((time.monotonic() - source_started) * 1000)
            )
            return
        except OSError:
            outcome.update(outcome="unavailable", reason="storage_error")
            outcome["latency_ms"] = max(
                0, int((time.monotonic() - source_started) * 1000)
            )
            return
        except Exception as exc:
            logger.warning("Retrieval failed for index %s", index_id, exc_info=exc)
            outcome.update(outcome="failed", reason="retrieval_error")
            outcome["latency_ms"] = max(
                0, int((time.monotonic() - source_started) * 1000)
            )
            return

        if time.monotonic() >= source_deadline:
            outcome.update(outcome="failed", reason="timeout")
            outcome["latency_ms"] = max(
                0, int((time.monotonic() - source_started) * 1000)
            )
            return
        outcome["evidence_count"] = len(candidates)
        outcome["outcome"] = (
            "searched_with_evidence" if candidates else "searched_no_evidence"
        )
        outcome["reason"] = None
        outcome["latency_ms"] = max(0, int((time.monotonic() - source_started) * 1000))
        if candidates:
            metadata = {
                "repository_id": repository_id,
                "index_id": index_id,
                "display_name": repository["display_name"],
                "commit_sha": row.get("commit_sha"),
                "focused": (
                    "true" if repository_id in set(focus_repository_ids) else "false"
                ),
                "used_as_fallback": "true" if is_fallback else "false",
            }
            retrieved_groups.append((metadata, candidates))

    def search_batch(repositories: list[dict[str, str]], *, is_fallback: bool) -> None:
        if not repositories:
            return
        futures = {}
        for repository in repositories:
            if not _ORCHESTRATION_CAPACITY.acquire(blocking=False):
                outcomes[repository["repository_id"]] = {
                    "repository_id": repository["repository_id"],
                    "index_id": repository["index_id"],
                    "commit_sha": None,
                    "outcome": "failed",
                    "reason": "retrieval_capacity",
                    "evidence_count": 0,
                    "latency_ms": None,
                }
                continue
            try:
                future = _ORCHESTRATION_EXECUTOR.submit(
                    search_repository, repository, is_fallback=is_fallback
                )
            except BaseException:
                _ORCHESTRATION_CAPACITY.release()
                raise
            future.add_done_callback(_release_orchestration_capacity)
            futures[future] = repository

        for future, repository in futures.items():
            repository_id = repository["repository_id"]
            remaining_seconds = deadline - time.monotonic()
            if remaining_seconds <= 0:
                future.cancel()
                existing = outcomes.get(repository_id)
                if existing is None:
                    existing = {
                        "repository_id": repository_id,
                        "index_id": repository["index_id"],
                        "commit_sha": None,
                        "evidence_count": 0,
                    }
                    outcomes[repository_id] = existing
                existing.update(outcome="failed", reason="timeout", latency_ms=None)
                continue
            try:
                future.result(
                    timeout=min(_PER_INDEX_TIMEOUT_SECONDS, remaining_seconds)
                )
            except FutureTimeoutError:
                future.cancel()
                existing = outcomes.get(repository_id)
                if existing is None:
                    existing = {
                        "repository_id": repository_id,
                        "index_id": repository["index_id"],
                        "commit_sha": None,
                        "evidence_count": 0,
                    }
                    outcomes[repository_id] = existing
                existing.update(outcome="failed", reason="timeout", latency_ms=None)
            except Exception as exc:
                logger.warning(
                    "Multi-index orchestration failed for repository %s",
                    repository_id,
                    exc_info=exc,
                )
                existing = outcomes.get(repository_id)
                if existing is None:
                    existing = {
                        "repository_id": repository_id,
                        "index_id": repository["index_id"],
                        "commit_sha": None,
                        "evidence_count": 0,
                    }
                    outcomes[repository_id] = existing
                existing.update(
                    outcome="failed", reason="retrieval_error", latency_ms=None
                )

    search_batch(focused, is_fallback=False)

    focused_outcomes = [outcomes[item["repository_id"]] for item in focused]
    focused_available = any(
        item["outcome"] in {"searched_with_evidence", "searched_no_evidence"}
        for item in focused_outcomes
    )
    # A Focus is sufficient only when at least one retrieved chunk clears the
    # relevance gate. Raw candidate count is not evidence: dense retrieval can
    # return top-k chunks even when none answers the question.
    focus_sufficient = not focus_repository_ids or any(
        item["outcome"] == "searched_with_evidence" for item in focused_outcomes
    )

    fallback_triggered = bool(
        focus_repository_ids and remaining and not focus_sufficient
    )
    fallback_reason = None
    if fallback_triggered:
        fallback_reason = (
            "focused_evidence_insufficient"
            if focused_available
            else "focused_sources_unavailable"
        )
        search_batch(remaining, is_fallback=True)
    elif remaining:
        for repository in remaining:
            existing_row = registry.get(repository["index_id"])
            outcomes[repository["repository_id"]] = {
                "repository_id": repository["repository_id"],
                "index_id": repository["index_id"],
                "commit_sha": existing_row.get("commit_sha") if existing_row else None,
                "outcome": "not_searched",
                "reason": "focus_evidence_sufficient",
                "evidence_count": 0,
                "latency_ms": None,
            }

    if time.monotonic() >= deadline:
        raise TimeoutError("Multi-index request deadline elapsed")

    # Scope order is preserved in the response regardless of retrieval order.
    repository_outcomes = [outcomes[item["repository_id"]] for item in scope]
    available_count = sum(
        item["outcome"]
        in {
            "searched_with_evidence",
            "searched_no_evidence",
        }
        for item in repository_outcomes
    )
    if available_count == 0:
        raise AllIndexesUnavailable(repository_outcomes)

    scope_order = {
        item["repository_id"]: position for position, item in enumerate(scope)
    }
    retrieved_groups.sort(
        key=lambda pair: scope_order.get(pair[0]["repository_id"], _MAX_SCOPE)
    )
    fused = _fuse_by_repository(retrieved_groups, top_k=top_k)
    context = build_context(fused)
    usage = None
    citations: list[dict[str, Any]] = []
    if no_evidence_answer(question).startswith("Tôi"):
        answer = (
            "Các repository trong Conversation Scope chưa cung cấp đủ bằng chứng. "
            "Hãy kiểm tra lại Scope/Focus hoặc làm rõ nếu câu hỏi liên quan "
            "đến mã nguồn "
            "nằm ngoài các repository đã lập chỉ mục."
        )
    else:
        answer = (
            "The indexed repositories in this conversation Scope did not "
            "provide enough "
            "evidence. Check the Scope/Focus selection or clarify if the "
            "question is about "
            "code outside the indexed repositories."
        )
    answer_status = "no_evidence"
    fallback_generation_failed = False

    if context.sources:
        if time.monotonic() >= deadline:
            raise TimeoutError("Multi-index request deadline elapsed")
        focus_names = [
            by_repository_id[item]["display_name"] for item in focus_repository_ids
        ]
        fallback_names = [
            item["display_name"]
            for item in remaining
            if outcomes[item["repository_id"]]["outcome"]
            in {
                "searched_with_evidence",
                "searched_no_evidence",
                "unavailable",
                "failed",
            }
        ]
        if no_evidence_answer(question).startswith("Tôi"):
            focus_label = (
                ", ".join(focus_names)
                if focus_names
                else "không có; tìm trong toàn bộ Scope"
            )
            guidance = (
                f"Repository được chọn làm Focus: {focus_label}. "
                "Các repository fallback đã được thử: "
                f"{', '.join(fallback_names) if fallback_names else 'không có'}. "
                "Chỉ sử dụng các đoạn mã được cung cấp. Nếu bằng chứng đến "
                "từ repository fallback, "
                "hãy nói rõ điều đó trong câu trả lời."
            )
        else:
            focus_label = (
                ", ".join(focus_names) if focus_names else "none; search the full Scope"
            )
            guidance = (
                f"User focus repositories: {focus_label}. "
                "Fallback repositories attempted: "
                f"{', '.join(fallback_names) if fallback_names else 'none'}. "
                "Use only the supplied excerpts. If evidence comes from a "
                "fallback repository, "
                "make that explicit in the answer."
            )
        model = query_service.language_model
        remaining_seconds = max(0.1, deadline - time.monotonic())
        if hasattr(model, "generate_with_timeout"):
            generated = model.generate_with_timeout(
                question=f"{guidance}\n\nQuestion: {question}",
                context=context.text,
                timeout_seconds=remaining_seconds,
            )
        else:
            generated = model.generate(
                question=f"{guidance}\n\nQuestion: {question}",
                context=context.text,
            )
        answer, citations = validate_citations(
            generated.text,
            context.sources,
            question=question,
        )
        generation_results = [generated]

        # A relevance-qualified Focus chunk can still be rejected by generation.
        # In that case, expand once to the remaining authorized Scope repositories
        # and ask the model again with the combined, provenance-preserving context.
        if (
            not citations
            and focus_repository_ids
            and remaining
            and any(
                outcomes[item["repository_id"]]["outcome"] == "not_searched"
                for item in remaining
            )
        ):
            fallback_triggered = True
            fallback_reason = "focused_generation_no_evidence"
            search_batch(remaining, is_fallback=True)
            repository_outcomes = [outcomes[item["repository_id"]] for item in scope]
            fallback_names = [
                item["display_name"]
                for item in remaining
                if outcomes[item["repository_id"]]["outcome"]
                in {
                    "searched_with_evidence",
                    "searched_no_evidence",
                    "unavailable",
                    "failed",
                }
            ]
            fused = _fuse_by_repository(retrieved_groups, top_k=top_k)
            context = build_context(fused)
            if context.sources and any(
                outcomes[item["repository_id"]]["evidence_count"] > 0
                for item in remaining
            ):
                if no_evidence_answer(question).startswith("Tôi"):
                    guidance = (
                        f"Repository được chọn làm Focus: {', '.join(focus_names)}. "
                        "Câu trả lời trước từ Focus chưa đủ bằng chứng. "
                        "Các repository fallback đã được thử: "
                        f"{', '.join(fallback_names) if fallback_names else 'không có'}. "
                        "Chỉ sử dụng các đoạn mã được cung cấp. Nếu bằng chứng đến "
                        "từ repository fallback, hãy nói rõ điều đó trong câu trả lời."
                    )
                else:
                    guidance = (
                        f"User focus repositories: {', '.join(focus_names)}. "
                        "The first generation from Focus returned no evidence. "
                        "Fallback repositories attempted: "
                        f"{', '.join(fallback_names) if fallback_names else 'none'}. "
                        "Use only the supplied excerpts. If evidence comes from a "
                        "fallback repository, make that explicit in the answer."
                    )
                remaining_seconds = deadline - time.monotonic()
                if remaining_seconds <= 0.1:
                    fallback_generation_failed = True
                    logger.warning(
                        "Skipping Focus fallback generation because the request "
                        "has insufficient time remaining"
                    )
                else:
                    try:
                        if hasattr(model, "generate_with_timeout"):
                            fallback_generated = model.generate_with_timeout(
                                question=f"{guidance}\n\nQuestion: {question}",
                                context=context.text,
                                timeout_seconds=remaining_seconds,
                            )
                        else:
                            fallback_generated = model.generate(
                                question=f"{guidance}\n\nQuestion: {question}",
                                context=context.text,
                            )
                        generation_results.append(fallback_generated)
                        answer, citations = validate_citations(
                            fallback_generated.text,
                            context.sources,
                            question=question,
                        )
                    except (TimeoutError, httpx.TimeoutException, LLMError) as exc:
                        fallback_generation_failed = True
                        logger.warning(
                            "Focus fallback generation failed; preserving the "
                            "initial no-evidence result",
                            exc_info=exc,
                        )
                    except Exception as exc:
                        fallback_generation_failed = True
                        logger.exception(
                            "Unexpected Focus fallback generation error; "
                            "preserving the initial no-evidence result: %s",
                            type(exc).__name__,
                        )

        if citations and fallback_triggered:
            cited_fallback_names = []
            sources_by_ref = {item.ref_id: item.chunk for item in context.sources}
            for citation in citations:
                source_chunk = sources_by_ref[citation["ref_id"]]
                if source_chunk.get("used_as_fallback"):
                    name = str(
                        source_chunk.get("display_name")
                        or "another in-Scope repository"
                    )
                    if name not in cited_fallback_names:
                        cited_fallback_names.append(name)
            if cited_fallback_names:
                fallback_label = ", ".join(cited_fallback_names)
                if no_evidence_answer(question).startswith("Tôi"):
                    disclosure = (
                        "Repository trong Focus chưa cung cấp đủ bằng chứng; "
                        "câu trả lời này có sử dụng thêm nguồn trong Scope: "
                        f"{fallback_label}.\n\n"
                    )
                else:
                    disclosure = (
                        "The selected Focus did not provide enough evidence; "
                        "this answer also uses in-Scope fallback source(s): "
                        f"{fallback_label}.\n\n"
                    )
                answer = disclosure + answer
        answer_status = "answered" if citations else "no_evidence"
        if not citations:
            if answer.startswith("Tôi") or no_evidence_answer(question).startswith(
                "Tôi"
            ):
                answer = (
                    "Các repository trong Conversation Scope chưa cung cấp "
                    "đủ bằng chứng. "
                    "Hãy kiểm tra lại Scope/Focus hoặc làm rõ nếu câu hỏi liên quan "
                    "đến mã nguồn "
                    "nằm ngoài các repository đã lập chỉ mục."
                )
            else:
                answer = (
                    "The indexed repositories in this conversation Scope did not "
                    "provide enough "
                    "evidence. Check the Scope/Focus selection or clarify if the "
                    "question is about "
                    "code outside the indexed repositories."
                )
        input_token_values = [item.input_tokens for item in generation_results]
        output_token_values = [item.output_tokens for item in generation_results]
        if any(value is not None for value in input_token_values + output_token_values):
            usage = {
                "input_tokens": (
                    sum(input_token_values)
                    if all(value is not None for value in input_token_values)
                    else None
                ),
                "output_tokens": (
                    sum(output_token_values)
                    if all(value is not None for value in output_token_values)
                    else None
                ),
            }
        for citation in citations:
            source = next(
                item for item in context.sources if item.ref_id == citation["ref_id"]
            )
            chunk = source.chunk
            citation.update(
                repository_id=chunk["repository_id"],
                index_id=chunk["index_id"],
                commit_sha=chunk.get("commit_sha"),
            )

    debug_info = None
    if debug:
        fused_by_key = {
            (
                str(item.chunk.get("index_id") or ""),
                str(item.chunk.get("chunk_id") or ""),
            ): item
            for item in fused
        }
        selected_evidence = []
        for source in context.sources:
            chunk = source.chunk
            fused_item = fused_by_key.get(
                (
                    str(chunk.get("index_id") or ""),
                    str(chunk.get("chunk_id") or ""),
                )
            )
            selected_evidence.append(
                {
                    "ref_id": source.ref_id,
                    "repository_id": chunk.get("repository_id"),
                    "index_id": chunk.get("index_id"),
                    "commit_sha": chunk.get("commit_sha"),
                    "chunk_id": chunk.get("chunk_id"),
                    "file_path": chunk.get("file_path"),
                    "start_line": chunk.get("start_line"),
                    "end_line": chunk.get("end_line"),
                    "fused_rank": fused_item.rank if fused_item else None,
                    "score": fused_item.score if fused_item else None,
                }
            )
        debug_info = {
            "candidate_count": sum(
                item["evidence_count"] for item in repository_outcomes
            ),
            "fused_chunk_count": len(fused),
            "context_source_count": len(context.sources),
            "selected_evidence": selected_evidence,
        }

    execution_status = (
        "partial"
        if fallback_generation_failed
        or any(
            item["outcome"] in {"unavailable", "failed"} for item in repository_outcomes
        )
        else "completed"
    )
    return {
        "execution_status": execution_status,
        "answer_status": answer_status,
        "answer": answer,
        "focus": {
            "requested_repository_ids": focus_repository_ids,
            "searched_focus_repository_ids": [
                repository_id
                for repository_id in focus_repository_ids
                if outcomes[repository_id]["outcome"]
                in {
                    "searched_with_evidence",
                    "searched_no_evidence",
                }
            ],
            "fallback_repository_ids": [
                item["repository_id"]
                for item in remaining
                if outcomes[item["repository_id"]]["outcome"] != "not_searched"
            ],
            "fallback_triggered": fallback_triggered,
            "fallback_reason": fallback_reason,
        },
        "repository_outcomes": repository_outcomes,
        "citations": citations,
        "usage": usage,
        "debug": debug_info,
        "latency_ms": max(0, int((time.monotonic() - started) * 1000)),
    }


class AllIndexesUnavailable(RuntimeError):
    def __init__(self, repository_outcomes: list[dict[str, Any]]) -> None:
        self.repository_outcomes = repository_outcomes
        super().__init__("No supplied index is available for querying")
