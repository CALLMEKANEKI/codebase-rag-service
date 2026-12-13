from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rag.generation.base import LanguageModel
from rag.generation.citations import no_evidence_answer, validate_citations
from rag.generation.context import build_context


@dataclass(frozen=True)
class QueryResult:
    answer: str
    citations: list[dict[str, Any]]
    usage: dict[str, int | None] | None
    debug: dict[str, Any] | None
    raw_answer: str | None = None
    context_sources: list[dict[str, Any]] | None = None
    finish_reason: str | None = None
    generation_truncated: bool = False


def _is_truncated(finish_reason: str | None) -> bool:
    if not finish_reason:
        return False
    normalized = finish_reason.strip().casefold().replace("-", "_")
    return normalized in {"length", "max_tokens", "max_output_tokens", "token_limit"}


class QueryService:
    def __init__(self, retriever: Any, language_model: LanguageModel) -> None:
        self.retriever = retriever
        self.language_model = language_model

    def query(
        self,
        index_id: str,
        question: str,
        *,
        top_k: int = 5,
        debug: bool = False,
    ) -> QueryResult:
        retrieved = self.retriever.retrieve(index_id, question, top_k=top_k)
        context = build_context(retrieved)
        if not context.sources:
            return QueryResult(
                answer=no_evidence_answer(question),
                citations=[],
                usage=None,
                debug={
                    "mode": getattr(self.retriever, "mode", "dense"),
                    "retrieved": [],
                }
                if debug
                else None,
                raw_answer=None,
                context_sources=[],
            )

        generated = self.language_model.generate(
            question=question,
            context=context.text,
        )
        generation_truncated = _is_truncated(generated.finish_reason)
        answer, citations = validate_citations(
            generated.text,
            context.sources,
            question=question,
        )
        if generation_truncated:
            # A length-limited partial completion is not a complete, citable answer.
            answer = no_evidence_answer(question)
            citations = []

        usage = None
        if generated.input_tokens is not None or generated.output_tokens is not None:
            usage = {
                "input_tokens": generated.input_tokens,
                "output_tokens": generated.output_tokens,
            }
        debug_info = None
        if debug:
            included_chunk_ids = {id(source.chunk) for source in context.sources}
            debug_info = {
                "mode": getattr(self.retriever, "mode", "dense"),
                "generation_finish_reason": generated.finish_reason,
                "generation_truncated": generation_truncated,
                "retrieved": [
                    {
                        "chunk_id": str(item.chunk.get("chunk_id") or ""),
                        "file_path": str(item.chunk.get("file_path") or ""),
                        "symbol": (
                            item.chunk.get("qualname") or item.chunk.get("symbol_name")
                        ),
                        "symbol_kind": item.chunk.get("symbol_kind"),
                        "start_line": int(item.chunk.get("start_line") or 1),
                        "end_line": int(
                            item.chunk.get("end_line")
                            or item.chunk.get("start_line")
                            or 1
                        ),
                        "score": float(item.score),
                        "used_in_context": id(item.chunk) in included_chunk_ids,
                    }
                    for item in retrieved
                ],
            }
        context_sources = [
            {
                "ref_id": source.ref_id,
                "chunk_id": str(source.chunk.get("chunk_id") or ""),
                "file_path": str(source.chunk.get("file_path") or ""),
                "start_line": int(source.chunk.get("start_line") or 1),
                "end_line": int(
                    source.chunk.get("end_line") or source.chunk.get("start_line") or 1
                ),
                "symbol": source.chunk.get("qualname")
                or source.chunk.get("symbol_name"),
                "score": source.score,
                "snippet": str(source.chunk.get("text") or ""),
            }
            for source in context.sources
        ]
        return QueryResult(
            answer,
            citations,
            usage,
            debug_info,
            raw_answer=generated.text,
            context_sources=context_sources,
            finish_reason=generated.finish_reason,
            generation_truncated=generation_truncated,
        )
