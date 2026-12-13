from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.runner import _build_chunks, _load_dataset
from eval.tools.corpus import (
    DEFAULT_PROFILES,
    ConfigurationError,
    load_profiles,
    verify_checkout,
)
from rag.config import get_settings
from rag.embeddings.cache import CachedEmbedder, SQLiteEmbeddingCache
from rag.embeddings.openrouter import OpenRouterEmbedder
from rag.embeddings.sentence_transformer import SentenceTransformerEmbedder
from rag.generation.factory import build_language_model
from rag.generation.service import QueryService
from rag.parsing.chunking import CHUNKER_VERSION
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.dense import DenseRetriever, RetrievedChunk
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.openrouter_reranker import OpenRouterReranker
from rag.retrieval.reranker import CrossEncoderReranker, RerankingRetriever
from rag.vectorstore.qdrant_store import QdrantVectorStore

_CITATION = re.compile(r"(?<!\[)\[(\d+)\](?!\])")
_NO_EVIDENCE = "[[NO_EVIDENCE]]"
_DEFAULT_DATASET = Path(__file__).parent / "datasets" / "dev" / "E2_Dev_24.jsonl"


class StaticRetriever:
    mode = "oracle"

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks

    def retrieve(
        self, index_id: str, query: str, top_k: int = 10
    ) -> list[RetrievedChunk]:
        return self.chunks[:top_k]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _primary_chunks(
    chunks: list[dict[str, Any]], relevant: list[dict[str, Any]]
) -> list[RetrievedChunk]:
    primary = [item for item in relevant if item.get("role") == "primary"]
    primary.sort(key=lambda item: item.get("order", 0))
    selected: list[RetrievedChunk] = []
    selected_ids: set[str] = set()
    for gt in primary:
        gt_start, gt_end = int(gt["start_line"]), int(gt["end_line"])
        matches: list[tuple[int, int, dict[str, Any]]] = []
        for chunk in chunks:
            if chunk.get("file_path") != gt["file_path"]:
                continue
            start = int(chunk.get("start_line") or 1)
            end = int(chunk.get("end_line") or start)
            if min(end, gt_end) >= max(start, gt_start):
                matches.append((max(start, gt_start), min(end, gt_end), chunk))

        intervals = sorted((start, end) for start, end, _ in matches)
        covered = 0
        merged_start: int | None = None
        merged_end: int | None = None
        for start, end in intervals:
            if merged_start is None:
                merged_start, merged_end = start, end
            elif start <= merged_end + 1:
                merged_end = max(merged_end, end)
            else:
                covered += merged_end - merged_start + 1
                merged_start, merged_end = start, end
        if merged_start is not None and merged_end is not None:
            covered += merged_end - merged_start + 1

        gt_length = gt_end - gt_start + 1
        if covered / gt_length < 0.5:
            raise ConfigurationError(
                "Oracle context could not match primary ground truth: "
                f"{gt['file_path']}:{gt_start}-{gt_end}"
            )

        matches.sort(key=lambda item: (item[0], item[1], str(item[2].get("chunk_id"))))
        for _, _, chunk in matches:
            chunk_id = str(chunk.get("chunk_id") or "")
            if chunk_id not in selected_ids:
                selected_ids.add(chunk_id)
                selected.append(RetrievedChunk(chunk, 1.0, len(selected) + 1))
    return selected


def _citation_stats(
    raw_answer: str | None, sources: list[dict[str, Any]]
) -> dict[str, Any]:
    markers = _CITATION.findall(raw_answer or "")
    valid_ids = {int(source["ref_id"]) for source in sources}
    valid = sum(int(marker) in valid_ids for marker in markers)
    return {
        "citation_marker_count": len(markers),
        "valid_citation_marker_count": valid,
        "citation_validity": valid / len(markers) if markers else None,
        "invalid_citation_ids": sorted(
            {int(marker) for marker in markers if int(marker) not in valid_ids}
        ),
    }


def _is_refusal(answer: str, raw_answer: str | None) -> bool:
    text = f"{answer}\n{raw_answer or ''}".casefold()
    phrases = (
        _NO_EVIDENCE.casefold(),
        "không tìm thấy đủ bằng chứng",
        "không đủ bằng chứng",
        "could not find enough evidence",
        "insufficient evidence",
        "i cannot answer",
    )
    return any(phrase in text for phrase in phrases)


def _record(
    record: dict[str, Any], variant: str, result: Any, elapsed_ms: float
) -> dict[str, Any]:
    sources = result.context_sources or []
    raw = result.raw_answer
    return {
        "question_id": record["id"],
        "repo": record["repo"],
        "category": record["category"],
        "answerable": bool(record["answerable"]),
        "question": record["question"],
        "variant": variant,
        "raw_answer": raw,
        "answer": result.answer,
        "refusal_detected": _is_refusal(result.answer, raw),
        "generation_finish_reason": result.finish_reason,
        "generation_truncated": result.generation_truncated,
        "citations": result.citations,
        "context_sources": sources,
        "context_chars": sum(len(source.get("snippet") or "") for source in sources),
        "citation_metrics": _citation_stats(raw, sources),
        "usage": result.usage,
        "latency_ms": round(elapsed_ms, 2),
        "debug": result.debug,
        "manual_review": {
            "key_point_coverage": None,
            "citation_support": None,
            "hallucination": None,
            "refusal_correct": None,
            "notes": "",
        },
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    latencies = [row["latency_ms"] for row in rows]
    marker_count = sum(row["citation_metrics"]["citation_marker_count"] for row in rows)
    valid_count = sum(
        row["citation_metrics"]["valid_citation_marker_count"] for row in rows
    )
    return {
        "questions": len(rows),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "generation_truncated_questions": sum(
            row["generation_truncated"] for row in rows
        ),
        "generation_finish_reasons": {
            reason: sum(row["generation_finish_reason"] == reason for row in rows)
            for reason in sorted(
                {
                    row["generation_finish_reason"]
                    for row in rows
                    if row["generation_finish_reason"]
                }
            )
        },
        "answerable_refusal_rate": (
            sum(row["refusal_detected"] for row in answerable) / len(answerable)
            if answerable
            else None
        ),
        "unanswerable_refusal_rate": (
            sum(row["refusal_detected"] for row in unanswerable) / len(unanswerable)
            if unanswerable
            else None
        ),
        "citation_validity": valid_count / marker_count if marker_count else None,
        "citation_markers": marker_count,
        "valid_citation_markers": valid_count,
        "mean_latency_ms": statistics.fmean(latencies) if latencies else None,
        "latency_p50_ms": _percentile(latencies, 0.50),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "manual_scoring_status": "pending",
        "manual_scoring_note": (
            "Key-point coverage, citation support and hallucination require human review; "
            "citation validity does not establish citation support."
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.output.mkdir(parents=True, exist_ok=True)
    expected_outputs = ["answer_raw.jsonl", "answer_summary.json", "manual_review.csv"]
    if args.retrieval_trace:
        expected_outputs.append("retrieval_trace.jsonl")
    existing_outputs = [
        name for name in expected_outputs if (args.output / name).exists()
    ]
    if existing_outputs:
        raise ConfigurationError(
            "Output artifacts already exist; choose a new output directory to avoid "
            f"overwriting evaluation or manual-review data: {existing_outputs}"
        )
    records = _load_dataset(args.dataset)
    split = records[0]["split"]
    if split == "test" and not args.allow_test_evaluation:
        raise ConfigurationError("Held-out Test is locked; use Dev during tuning.")
    if args.question_id:
        wanted = set(args.question_id)
        records = [row for row in records if row["id"] in wanted]
        missing = wanted - {row["id"] for row in records}
        if missing:
            raise ConfigurationError(f"question IDs not found: {sorted(missing)}")
    if args.smoke:
        records = [row for row in records if row["answerable"]][:4] + [
            row for row in records if not row["answerable"]
        ][:2]
    elif args.limit:
        records = records[: args.limit]
    if not records:
        raise ConfigurationError("No questions selected")

    profiles = load_profiles(args.profiles)
    roots = {"fastapi/fastapi": args.fastapi_root, "pallets/flask": args.flask_root}
    active_repos = sorted({row["repo"] for row in records})
    for repo_id in active_repos:
        if repo_id not in profiles or roots.get(repo_id) is None:
            raise ConfigurationError(f"Missing profile or checkout for {repo_id}")
        verify_checkout(roots[repo_id], profiles[repo_id].commit_sha, profiles[repo_id])

    retrieval_root = args.retrieval_output.resolve(strict=True)
    retrieval_summary_path = retrieval_root / "retrieval_summary.json"
    if not retrieval_summary_path.is_file():
        raise ConfigurationError(
            f"Missing WP8.2 retrieval summary: {retrieval_summary_path}"
        )
    retrieval_summary = json.loads(retrieval_summary_path.read_text(encoding="utf-8"))
    retrieval_meta = retrieval_summary.get("metadata", {})
    settings = get_settings()

    if args.embedding_provider == "openrouter":
        if not settings.openrouter_api_key:
            raise ConfigurationError(
                "OPENROUTER_API_KEY is required for OpenRouter embeddings"
            )
        embedder_base = OpenRouterEmbedder(
            args.embedding_model,
            api_key=settings.openrouter_api_key,
            timeout=args.embedding_timeout,
            dimension=args.embedding_dimension,
        )
    else:
        embedder_base = SentenceTransformerEmbedder(args.embedding_model, args.device)
    if embedder_base.model_name != retrieval_meta.get("embedding_model"):
        raise ConfigurationError(
            "Embedding model mismatch: "
            f"index={retrieval_meta.get('embedding_model')!r}, "
            f"requested={embedder_base.model_name!r}"
        )

    cache = SQLiteEmbeddingCache(
        retrieval_root / "embedding_cache.sqlite",
        chunker_version=CHUNKER_VERSION,
        header_enabled=bool(retrieval_meta.get("header_enabled", False)),
    )
    embedder = CachedEmbedder(embedder_base, cache)
    store = QdrantVectorStore(path=retrieval_root / "qdrant")
    dense = DenseRetriever(embedder, store)
    bm25 = BM25Retriever(retrieval_root / "indexes")
    hybrid = HybridRetriever(
        dense,
        bm25,
        rrf_k=int(retrieval_meta.get("rrf_k", 60)),
        capture_trace=args.retrieval_trace,
        source_balanced_reservation=args.source_balanced_reservation,
    )

    if args.reranker_provider == "openrouter":
        if not settings.openrouter_api_key:
            raise ConfigurationError(
                "OPENROUTER_API_KEY is required for OpenRouter reranking"
            )
        reranker = OpenRouterReranker(
            args.reranker_model,
            api_key=settings.openrouter_api_key,
            timeout=args.reranker_timeout,
            total_timeout=args.reranker_timeout,
        )
    else:
        reranker = CrossEncoderReranker(
            args.reranker_model, device=args.reranker_device
        )
    retriever = RerankingRetriever(
        hybrid,
        reranker,
        candidate_multiplier=args.candidate_multiplier,
        max_candidates=args.max_candidates,
        capture_trace=args.retrieval_trace,
    )
    language_model = build_language_model(settings)
    normal_service = QueryService(retriever, language_model)
    chunks_by_repo: dict[str, list[dict[str, Any]]] = {}

    try:
        if args.oracle:
            for repo_id in active_repos:
                profile = profiles[repo_id]
                chunks_by_repo[repo_id] = _build_chunks(
                    repo_id, roots[repo_id], profile, "eval_" + profile.id_prefix
                )[0]

        args.output.mkdir(parents=True, exist_ok=True)
        raw_path = args.output / "answer_raw.jsonl"
        rows: list[dict[str, Any]] = []
        retrieval_trace_rows: list[dict[str, Any]] = []
        with raw_path.open("w", encoding="utf-8", newline="\n") as stream:
            for number, record in enumerate(records, start=1):
                repo_id = record["repo"]
                index_id = "eval_" + profiles[repo_id].id_prefix
                print(
                    f"[answer-eval] {number}/{len(records)} {record['id']}",
                    file=sys.stderr,
                    flush=True,
                )
                started = time.perf_counter()
                normal = normal_service.query(
                    index_id, record["question"], top_k=args.top_k, debug=True
                )
                normal_row = _record(
                    record,
                    "retrieved_context",
                    normal,
                    (time.perf_counter() - started) * 1000,
                )
                stream.write(json.dumps(normal_row, ensure_ascii=False) + "\n")
                stream.flush()
                rows.append(normal_row)
                if args.retrieval_trace:
                    retrieval_trace_rows.append(
                        {
                            "question_id": record["id"],
                            "query": record["question"],
                            "trace": retriever.last_trace,
                        }
                    )

                if args.oracle and record["answerable"]:
                    oracle_chunks = _primary_chunks(
                        chunks_by_repo[repo_id], record["relevant"]
                    )
                    oracle_service = QueryService(
                        StaticRetriever(oracle_chunks), language_model
                    )
                    started = time.perf_counter()
                    oracle = oracle_service.query(
                        index_id,
                        record["question"],
                        top_k=max(1, len(oracle_chunks)),
                        debug=True,
                    )
                    oracle_row = _record(
                        record,
                        "oracle_primary_context",
                        oracle,
                        (time.perf_counter() - started) * 1000,
                    )
                    stream.write(json.dumps(oracle_row, ensure_ascii=False) + "\n")
                    stream.flush()
                    rows.append(oracle_row)

        trace_path = None
        if args.retrieval_trace:
            trace_path = args.output / "retrieval_trace.jsonl"
            trace_path.write_text(
                "".join(
                    json.dumps(row, ensure_ascii=False) + "\n"
                    for row in retrieval_trace_rows
                ),
                encoding="utf-8",
            )

        summary = {
            "metadata": {
                "created_at": datetime.now(UTC).isoformat(),
                "git_commit": _git_sha(),
                "dataset": str(args.dataset.resolve()),
                "dataset_sha256": _sha256(args.dataset),
                "split": split,
                "question_count": len(records),
                "retrieval_summary": str(retrieval_summary_path),
                "retrieval_embedding_model": retrieval_meta.get("embedding_model"),
                "embedding_provider": args.embedding_provider,
                "reranker_provider": args.reranker_provider,
                "reranker_model": reranker.model_name,
                "llm_provider": settings.llm_provider,
                "llm_model": (
                    settings.gemini_model
                    if settings.llm_provider == "gemini"
                    else settings.openrouter_model_list
                ),
                "llm_max_output_tokens": settings.llm_max_output_tokens,
                "top_k": args.top_k,
                "candidate_multiplier": args.candidate_multiplier,
                "max_candidates": args.max_candidates,
                "source_balanced_reservation": args.source_balanced_reservation,
                "oracle_enabled": args.oracle,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "scoring_policy": {
                    "citation_validity": "raw citation markers whose IDs exist in the exact context supplied to the LLM",
                    "citation_support": "manual review only",
                    "key_point_coverage": "manual review only",
                    "hallucination": "manual binary flag only",
                    "refusal": "heuristic flag for review, not final correctness judgment",
                    "truncated_generation": "finish reasons indicating output-token limit are marked incomplete and citations are suppressed",
                },
            },
            "results": {
                variant: _summary([row for row in rows if row["variant"] == variant])
                for variant in ("retrieved_context", "oracle_primary_context")
                if any(row["variant"] == variant for row in rows)
            },
            "raw_results": str(raw_path),
            "manual_review_template": str(args.output / "manual_review.csv"),
            "retrieval_trace": str(trace_path) if trace_path else None,
        }
        (args.output / "answer_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        with (args.output / "manual_review.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "question_id",
                    "variant",
                    "answerable",
                    "key_point_coverage",
                    "citation_support",
                    "hallucination",
                    "refusal_correct",
                    "notes",
                ],
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "question_id": row["question_id"],
                        "variant": row["variant"],
                        "answerable": row["answerable"],
                        "key_point_coverage": "",
                        "citation_support": "",
                        "hallucination": "",
                        "refusal_correct": "",
                        "notes": "",
                    }
                )
        return summary
    finally:
        store.close()
        cache.close()
        if hasattr(embedder_base, "close"):
            embedder_base.close()
        if hasattr(reranker, "close"):
            reranker.close()
        if hasattr(language_model, "close"):
            language_model.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate generated answers, citations and oracle context on Dev."
    )
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--fastapi-root", type=Path, required=True)
    parser.add_argument("--flask-root", type=Path, required=True)
    parser.add_argument("--retrieval-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("eval/results/answer-dev"))
    parser.add_argument(
        "--embedding-provider", choices=("local", "openrouter"), default="openrouter"
    )
    parser.add_argument("--embedding-model", default="qwen/qwen3-embedding-8b")
    parser.add_argument("--embedding-dimension", type=int, default=None)
    parser.add_argument("--embedding-timeout", type=float, default=60.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--reranker-provider", choices=("local", "openrouter"), default="openrouter"
    )
    parser.add_argument("--reranker-model", default="voyageai/rerank-3-lite")
    parser.add_argument("--reranker-timeout", type=float, default=10.0)
    parser.add_argument("--reranker-device", default="auto")
    parser.add_argument("--candidate-multiplier", type=int, default=4)
    parser.add_argument("--max-candidates", type=int, default=50)
    parser.add_argument(
        "--source-balanced-reservation",
        type=int,
        default=0,
        help=(
            "Reserve this many source-exclusive candidates from each retriever "
            "before filling the remaining hybrid pool by RRF. 0 keeps standard RRF."
        ),
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--question-id", action="append", default=[])
    parser.add_argument(
        "--retrieval-trace",
        action="store_true",
        help="Write dense, BM25, hybrid candidate and reranker-stage diagnostics.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Select four answerable and two unanswerable Dev questions.",
    )
    parser.add_argument(
        "--oracle",
        action="store_true",
        help="Also run GT-primary oracle context for answerable questions.",
    )
    parser.add_argument(
        "--allow-test-evaluation", action="store_true", help=argparse.SUPPRESS
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        if (
            args.top_k < 1
            or args.candidate_multiplier < 1
            or args.max_candidates < 1
            or args.source_balanced_reservation < 0
            or args.source_balanced_reservation * 2 > args.max_candidates
            or args.limit is not None
            and args.limit < 1
            or args.embedding_timeout <= 0
            or args.reranker_timeout <= 0
        ):
            raise ConfigurationError(
                "top-k, candidate-pool and timeout settings must be positive"
            )
        summary = run(args)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except (ConfigurationError, OSError, RuntimeError, ValueError) as exc:
        print(f"Answer Eval Runner error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
