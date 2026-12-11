from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from eval.tools.corpus import (
    DEFAULT_PROFILES,
    ConfigurationError,
    enumerate_corpus,
    load_profiles,
    verify_checkout,
)
from rag.embeddings.cache import CachedEmbedder, SQLiteEmbeddingCache
from rag.embeddings.openrouter import OpenRouterEmbedder
from rag.embeddings.sentence_transformer import SentenceTransformerEmbedder
from rag.generation.context import build_context
from rag.parsing.chunking import CHUNKER_VERSION, chunk_python_bytes
from rag.parsing.python_ast import decode_source, symbols_for_source
from rag.retrieval.bm25 import BM25Index, BM25Retriever
from rag.retrieval.dense import DenseRetriever
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.openrouter_reranker import OpenRouterReranker
from rag.retrieval.reranker import CrossEncoderReranker
from rag.vectorstore.qdrant_store import QdrantVectorStore

VARIANTS = ("dense", "bm25", "hybrid", "hybrid_rerank")
DEFAULT_DATASET = Path(__file__).parent / "datasets" / "dev" / "E2_Dev_24.jsonl"


def _directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _metrics(ranked: list, relevant: list[dict[str, Any]]) -> dict[str, float]:
    metrics = {
        f"hit_at_{k}": hit_at_k(ranked, relevant, k) for k in (1, 3, 5, 10)
    }
    metrics.update(
        {
            f"recall_at_{k}": recall_at_k(ranked, relevant, k)
            for k in (1, 3, 5, 10)
        }
    )
    metrics.update(
        {
            f"precision_at_{k}": precision_at_k(ranked, relevant, k)
            for k in (1, 3, 5, 10)
        }
    )
    metrics["mrr_at_10"] = reciprocal_rank(ranked[:10], relevant)
    metrics["ndcg_at_10"] = ndcg_at_k(ranked, relevant, 10)
    return metrics


def _ranked_payload(ranked: list) -> list[dict[str, Any]]:
    return [
        {
            "rank": item.rank,
            "score": item.score,
            "chunk_id": item.chunk.get("chunk_id"),
            "file_path": item.chunk.get("file_path"),
            "start_line": item.chunk.get("start_line"),
            "end_line": item.chunk.get("end_line"),
            "qualname": item.chunk.get("qualname"),
        }
        for item in ranked
    ]


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = (
        *(f"hit_at_{k}" for k in (1, 3, 5, 10)),
        *(f"recall_at_{k}" for k in (1, 3, 5, 10)),
        *(f"precision_at_{k}" for k in (1, 3, 5, 10)),
        "mrr_at_10",
        "ndcg_at_10",
    )

    def summarize(group: list[dict[str, Any]]) -> dict[str, Any]:
        answerable = [row for row in group if row["answerable"]]
        result: dict[str, Any] = {
            "questions": len(group),
            "answerable_questions": len(answerable),
            "unanswerable_questions": len(group) - len(answerable),
        }
        for metric in metric_names:
            values = [row["metrics"][metric] for row in answerable]
            result[metric] = statistics.fmean(values) if values else None
        for latency_key in ("retrieval_ms", "reranker_ms", "total_ms"):
            values = [row[latency_key] for row in group if row[latency_key] is not None]
            result[f"{latency_key}_p50"] = _percentile(values, 0.50)
            result[f"{latency_key}_p95"] = _percentile(values, 0.95)
        return result

    output: dict[str, Any] = {
        "overall": summarize(rows),
        "by_repo": {},
        "by_category": {},
    }
    for key in sorted({row["repo"] for row in rows}):
        output["by_repo"][key] = summarize([row for row in rows if row["repo"] == key])
    for key in sorted({row["category"] for row in rows}):
        output["by_category"][key] = summarize(
            [row for row in rows if row["category"] == key]
        )
    return output


def _load_dataset(path: Path) -> list[dict[str, Any]]:
    dataset = path.resolve(strict=True)
    if not dataset.is_file():
        raise ConfigurationError("dataset path must be a file")
    datasets_root = (Path(__file__).parent / "datasets").resolve()
    expected_split = None
    for split in ("dev", "test"):
        split_root = datasets_root / split
        if dataset.is_relative_to(split_root):
            expected_split = split
            break
    if expected_split is None:
        raise ConfigurationError(
            "Eval Runner only accepts dataset files located under "
            "eval/datasets/dev/ or eval/datasets/test/"
        )
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with dataset.open(encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            record = json.loads(raw)
            if not isinstance(record, dict):
                raise ConfigurationError(f"dataset line {line_number} is not an object")
            if record.get("split") != expected_split:
                raise ConfigurationError(
                    f"dataset line {line_number} is not marked split={expected_split}"
                )
            if record.get("id") in seen_ids:
                raise ConfigurationError(f"duplicate question id: {record.get('id')}")
            seen_ids.add(record.get("id"))
            records.append(record)
    if not records:
        raise ConfigurationError(f"{expected_split} dataset is empty")
    return records


def _build_chunks(repo_id: str, repo_root: Path, profile, index_id: str):
    chunks: list[dict[str, Any]] = []
    file_paths = enumerate_corpus(repo_root, profile)
    if not file_paths:
        raise ConfigurationError(f"src_only corpus is empty for {repo_id}")
    for file_path in file_paths:
        source_bytes = (repo_root / file_path).read_bytes()
        source_text = decode_source(source_bytes, file_path)
        docstrings = {
            item["qualname"]: item["doc_first_line"]
            for item in symbols_for_source(source_text, repo_id, file_path)
            if item.get("doc_first_line")
        }
        chunks.extend(
            {
                **chunk.to_dict(),
                "index_id": index_id,
                "doc_first_line": docstrings.get(chunk.qualname),
            }
            for chunk in chunk_python_bytes(
                source_bytes,
                index_id=index_id,
                commit_sha=profile.commit_sha,
                file_path=file_path,
                strategy="code",
            )
        )
    if not chunks:
        raise ConfigurationError(f"no indexable chunks found for {repo_id}")
    return chunks, len(file_paths)


def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset_path = args.dataset
    records = _load_dataset(dataset_path)
    if records[0]["split"] == "test" and not getattr(
        args, "allow_test_evaluation", False
    ):
        raise ConfigurationError(
            "Test-set evaluation is locked until Dev tuning and configuration are frozen; "
            "pass --allow-test-evaluation only for the approved final validation run"
        )
    profiles = load_profiles(args.profiles)
    repo_roots = {
        "fastapi/fastapi": args.fastapi_root,
        "pallets/flask": args.flask_root,
    }
    active_repos = sorted({record["repo"] for record in records})
    for repo_id in active_repos:
        if repo_id not in profiles or repo_id not in repo_roots:
            raise ConfigurationError(f"unsupported repo in dataset: {repo_id}")
        if repo_roots[repo_id] is None:
            raise ConfigurationError(f"missing local checkout for {repo_id}")
        verify_checkout(
            repo_roots[repo_id], profiles[repo_id].commit_sha, profiles[repo_id]
        )

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "retrieval_raw.jsonl"
    summary_path = output_dir / "retrieval_summary.json"
    context_raw_path = output_dir / "context_ablation_raw.jsonl"
    index_root = output_dir / "indexes"
    qdrant_path = output_dir / "qdrant"
    cache_path = output_dir / "embedding_cache.sqlite"
    bm25_root = index_root
    embedding_model = args.model
    if args.embedding_provider == "openrouter":
        embedding_model = embedding_model or os.getenv("OPENROUTER_EMBEDDING_MODEL")
        if not embedding_model:
            raise ConfigurationError(
                "Set --model or OPENROUTER_EMBEDDING_MODEL when using OpenRouter embeddings"
            )
        embedder_base = OpenRouterEmbedder(
            embedding_model,
            base_url=args.openrouter_base_url,
            timeout=args.openrouter_timeout,
            max_retries=args.openrouter_max_retries,
            batch_size=args.embedding_api_batch_size,
            dimension=args.embedding_dimension,
        )
    else:
        embedder_base = SentenceTransformerEmbedder(
            embedding_model or "sentence-transformers/all-MiniLM-L6-v2",
            args.device,
        )
    embedding_model = embedder_base.model_name
    cache = SQLiteEmbeddingCache(
        cache_path,
        chunker_version=CHUNKER_VERSION,
        header_enabled=args.header_enabled,
    )
    cache_bytes_before_indexing = cache_path.stat().st_size if cache_path.exists() else 0
    embedder = CachedEmbedder(embedder_base, cache)
    store = QdrantVectorStore(path=qdrant_path)
    reranker_model = args.reranker_model
    if args.reranker_provider == "openrouter":
        reranker_model = reranker_model or os.getenv("OPENROUTER_RERANKER_MODEL")
        if not reranker_model:
            raise ConfigurationError(
                "Set --reranker-model or OPENROUTER_RERANKER_MODEL when using OpenRouter reranking"
            )
        reranker = OpenRouterReranker(
            reranker_model,
            base_url=args.openrouter_base_url,
            timeout=args.openrouter_timeout,
            max_retries=args.openrouter_max_retries,
        )
    else:
        reranker = CrossEncoderReranker(
            reranker_model or "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device=args.reranker_device,
        )
    print(
        f"[eval] providers: embedding={args.embedding_provider} ({embedding_model}); "
        f"reranker={args.reranker_provider} ({reranker.model_name})",
        file=sys.stderr,
        flush=True,
    )
    raw_path.touch(exist_ok=True)
    bm25_root.mkdir(parents=True, exist_ok=True)

    index_metadata: dict[str, Any] = {}
    retrievers: dict[str, dict[str, Any]] = {}
    try:
        for repo_id in active_repos:
            profile = profiles[repo_id]
            index_id = "eval_" + profile.id_prefix
            print(f"[eval] indexing {repo_id}...", file=sys.stderr, flush=True)
            chunk_build_started = time.perf_counter()
            chunks, file_count = _build_chunks(
                repo_id, repo_roots[repo_id], profile, index_id
            )
            chunk_build_ms = (time.perf_counter() - chunk_build_started) * 1000

            bm25_build_started = time.perf_counter()
            BM25Index.build(bm25_root / index_id / "bm25.sqlite3", chunks)
            bm25_build_ms = (time.perf_counter() - bm25_build_started) * 1000

            from rag.indexing import IndexingService

            dense_store_bytes_before = _directory_size(qdrant_path)
            dense_index_started = time.perf_counter()
            IndexingService(embedder, store).index_chunks(
                index_id, chunks, batch_size=args.batch_size
            )
            dense_index_build_ms = (time.perf_counter() - dense_index_started) * 1000
            dense_store_bytes_after = _directory_size(qdrant_path)
            build_ms = chunk_build_ms + bm25_build_ms + dense_index_build_ms
            print(
                f"[eval] indexed {repo_id}: {len(chunks)} chunks in {build_ms:.0f} ms",
                file=sys.stderr,
                flush=True,
            )
            dense = DenseRetriever(embedder, store)
            bm25 = BM25Retriever(bm25_root)
            hybrid = HybridRetriever(dense, bm25, rrf_k=args.rrf_k)
            retrievers[repo_id] = {
                "index_id": index_id,
                "dense": dense,
                "bm25": bm25,
                "hybrid": hybrid,
                "reranker": reranker,
            }
            index_metadata[repo_id] = {
                "index_id": index_id,
                "files": file_count,
                "chunks": len(chunks),
                "build_ms": build_ms,
                "chunk_build_ms": chunk_build_ms,
                "bm25_build_ms": bm25_build_ms,
                "dense_index_build_ms": dense_index_build_ms,
                "bm25_index_bytes": (bm25_root / index_id / "bm25.sqlite3")
                .stat()
                .st_size,
                "dense_store_bytes_before_index": dense_store_bytes_before,
                "dense_store_bytes_total_after_index": dense_store_bytes_after,
                "dense_store_bytes_delta_during_indexing": max(
                    0, dense_store_bytes_after - dense_store_bytes_before
                ),
                "embedding_model": embedder.model_name,
                "embedding_device": getattr(embedder_base, "device", "remote_api"),
            }

        print("[eval] warming retrieval paths...", file=sys.stderr, flush=True)
        # Warm lazy BM25 loading and the embedding path before collecting latency.
        first_question_by_repo = {
            repo_id: next(row["question"] for row in records if row["repo"] == repo_id)
            for repo_id in active_repos
        }
        for repo_id, question in first_question_by_repo.items():
            item = retrievers[repo_id]
            index_id = item["index_id"]
            item["dense"].retrieve(index_id, question, top_k=args.top_k)
            item["bm25"].retrieve(index_id, question, top_k=args.top_k)

        # Load the cross-encoder before timing queries so every reranker query is warm.
        reranker_load_ms = None
        reranker_warm = args.reranker_provider == "local"
        if args.reranker_provider == "local":
            reranker_load_started = time.perf_counter()
            reranker._get_scorer()
            reranker_load_ms = (time.perf_counter() - reranker_load_started) * 1000
        print(
            "[eval] starting question-level retrieval and reranking...",
            file=sys.stderr,
            flush=True,
        )

        raw_rows: list[dict[str, Any]] = []
        context_rows: list[dict[str, Any]] = []
        with raw_path.open("w", encoding="utf-8", newline="\n") as raw_file:
            for question_number, record in enumerate(records, start=1):
                print(
                    f"[eval] question {question_number}/{len(records)}: {record.get('id')}",
                    file=sys.stderr,
                    flush=True,
                )
                repo_id = record["repo"]
                components = retrievers[repo_id]
                index_id = components["index_id"]
                query = record["question"]
                relevant = record["relevant"]
                answerable = record["answerable"]
                for variant in VARIANTS:
                    print(
                        f"[eval] {record.get('id')} variant={variant}",
                        file=sys.stderr,
                        flush=True,
                    )
                    retrieval_started = time.perf_counter()
                    reranker_ms = None
                    candidate_count = 0
                    if variant == "dense":
                        ranked = components["dense"].retrieve(
                            index_id, query, args.top_k
                        )
                        candidate_count = len(ranked)
                    elif variant == "bm25":
                        ranked = components["bm25"].retrieve(
                            index_id, query, args.top_k
                        )
                        candidate_count = len(ranked)
                    elif variant == "hybrid":
                        ranked = components["hybrid"].retrieve(
                            index_id, query, args.top_k
                        )
                        candidate_count = len(ranked)
                    else:
                        candidate_k = min(
                            args.top_k * args.candidate_multiplier, args.max_candidates
                        )
                        candidates = components["hybrid"].retrieve(
                            index_id, query, candidate_k
                        )
                        candidate_count = len(candidates)
                        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
                        rerank_started = time.perf_counter()
                        ranked = components["reranker"].rerank(
                            query, candidates, top_k=args.top_k
                        )
                        reranker_ms = (time.perf_counter() - rerank_started) * 1000
                    if variant != "hybrid_rerank":
                        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
                    total_ms = retrieval_ms + (reranker_ms or 0.0)
                    row = {
                        "question_id": record["id"],
                        "repo": repo_id,
                        "category": record["category"],
                        "answerable": answerable,
                        "variant": variant,
                        "question": query,
                        "metrics": _metrics(ranked, relevant),
                        "retrieval_ms": retrieval_ms,
                        "reranker_ms": reranker_ms,
                        "total_ms": total_ms,
                        "candidate_count": candidate_count,
                        "returned_count": len(ranked),
                        "ranked": _ranked_payload(ranked),
                    }
                    raw_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    raw_file.flush()
                    raw_rows.append(row)

        # R28: build both contexts from one identical Hybrid ranking.
        for record in records:
            repo_id = record["repo"]
            components = retrievers[repo_id]
            context_ranked = components["hybrid"].retrieve(
                components["index_id"], record["question"], args.top_k
            )
            ranked_ids = [
                str(item.chunk.get("chunk_id") or "") for item in context_ranked
            ]
            for header_enabled in (False, True):
                built = build_context(
                    context_ranked,
                    max_chars=args.context_max_chars,
                    include_header=header_enabled,
                )
                context_rows.append(
                    {
                        "question_id": record["id"],
                        "repo": repo_id,
                        "category": record["category"],
                        "header_enabled": header_enabled,
                        "max_chars": args.context_max_chars,
                        "context_chars": len(built.text),
                        "included_source_count": len(built.sources),
                        "truncated_source_count": built.truncated_sources,
                        "retrieved_chunk_ids": ranked_ids,
                        "included_chunk_ids": [
                            str(source.chunk.get("chunk_id") or "")
                            for source in built.sources
                        ],
                        "token_count": None,
                    }
                )

        with context_raw_path.open("w", encoding="utf-8", newline="\n") as context_file:
            for row in context_rows:
                context_file.write(json.dumps(row, ensure_ascii=False) + "\n")

        context_summary: dict[str, Any] = {}
        for header_enabled in (False, True):
            group = [
                row for row in context_rows if row["header_enabled"] is header_enabled
            ]
            context_summary[
                "header_enabled" if header_enabled else "header_disabled"
            ] = {
                "questions": len(group),
                "max_chars": args.context_max_chars,
                "mean_context_chars": statistics.fmean(
                    row["context_chars"] for row in group
                ),
                "mean_included_sources": statistics.fmean(
                    row["included_source_count"] for row in group
                ),
                "total_truncated_sources": sum(
                    row["truncated_source_count"] for row in group
                ),
                "questions_with_truncation": sum(
                    row["truncated_source_count"] > 0 for row in group
                ),
                "mean_token_count": None,
            }

        summary = {
            "metadata": {
                "created_at": datetime.now(UTC).isoformat(),
                "git_commit": _git_sha(),
                "dataset": str(dataset_path.resolve()),
                "dataset_sha256": _sha256(dataset_path),
                "split": records[0]["split"],
                "question_count": len(records),
                "answerable_question_count": sum(
                    bool(row["answerable"]) for row in records
                ),
                "repo_commits": {
                    repo_id: profiles[repo_id].commit_sha for repo_id in active_repos
                },
                "embedding_model": embedder.model_name,
                "embedding_provider": args.embedding_provider,
                "embedding_device": getattr(embedder_base, "device", "remote_api"),
                "reranker_model": reranker.model_name,
                "reranker_provider": args.reranker_provider,
                "reranker_device_requested": args.reranker_device,
                "reranker_warm": reranker_warm,
                "reranker_load_ms": reranker_load_ms,
                "top_k": args.top_k,
                "bm25_k1": 1.5,
                "bm25_b": 0.75,
                "rrf_k": args.rrf_k,
                "candidate_multiplier": args.candidate_multiplier,
                "max_candidates": args.max_candidates,
                "chunker_version": CHUNKER_VERSION,
                "header_enabled": args.header_enabled,
                "context_ablation": "same Hybrid top-k ranking; citation markers retained in both arms; metadata header toggled",
                "context_max_chars": args.context_max_chars,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "latency_method": (
                    "time.perf_counter; embedding and BM25 lazy-load paths warmed; "
                    "cross-encoder loaded before timing; sequential per-question execution"
                ),
                "cache_state": (
                    "persistent SQLite cache; retrieval paths warmed before timing; "
                    "cache hit/miss counts are not instrumented"
                ),
                "embedding_cache_bytes_before_indexing": cache_bytes_before_indexing,
                "embedding_cache_bytes_after_indexing": (
                    cache_path.stat().st_size if cache_path.exists() else 0
                ),
                "relevance_policy": {
                    "ground_truth_line_coverage_threshold": 0.5,
                    "line_ranges_are_inclusive": True,
                    "duplicate_ground_truth_ranges_deduplicated": True,
                    "precision_denominator": "requested_k",
                    "multi_evidence_matching": "maximum one-to-one chunk-to-ground-truth matching",
                },
                "provider_usage": {
                    "embedding": getattr(embedder_base, "usage", None),
                    "reranker": getattr(reranker, "usage", None),
                },
            },
            "index": index_metadata,
            "context_ablation": context_summary,
            "context_ablation_raw": str(context_raw_path),
            "results": {
                variant: _aggregate(
                    [row for row in raw_rows if row["variant"] == variant]
                )
                for variant in VARIANTS
            },
            "raw_results": str(raw_path),
        }
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return summary
    finally:
        store.close()
        cache.close()
        if hasattr(embedder_base, "close"):
            embedder_base.close()
        if hasattr(reranker, "close"):
            reranker.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run retrieval experiments on development or test datasets."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--fastapi-root", type=Path, required=True)
    parser.add_argument("--flask-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("eval/results/dev"))
    parser.add_argument(
        "--embedding-provider", choices=("local", "openrouter"), default="local"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Embedding model ID; required for OpenRouter unless OPENROUTER_EMBEDDING_MODEL is set",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--reranker-provider", choices=("local", "openrouter"), default="local"
    )
    parser.add_argument(
        "--reranker-model",
        default=None,
        help="Reranker model ID; required for OpenRouter unless OPENROUTER_RERANKER_MODEL is set",
    )
    parser.add_argument("--openrouter-base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--openrouter-timeout", type=float, default=60.0)
    parser.add_argument("--openrouter-max-retries", type=int, default=3)
    parser.add_argument("--embedding-api-batch-size", type=int, default=32)
    parser.add_argument(
        "--embedding-dimension",
        type=int,
        default=None,
        help="Optional known embedding dimension; otherwise inferred from a probe request",
    )
    parser.add_argument("--reranker-device", default="auto")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-multiplier", type=int, default=4)
    parser.add_argument("--max-candidates", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--allow-test-evaluation",
        action="store_true",
        help=(
            "Unlock the held-out Test split for the single approved final validation run; "
            "never use during Dev tuning or CI"
        ),
    )
    parser.add_argument("--header-enabled", action="store_true")
    parser.add_argument("--context-max-chars", type=int, default=48_000)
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
            or args.context_max_chars < 1
            or args.openrouter_timeout <= 0
            or args.openrouter_max_retries < 0
            or args.embedding_api_batch_size < 1
            or (args.embedding_dimension is not None and args.embedding_dimension < 1)
        ):
            raise ConfigurationError(
                "top-k and candidate-pool settings must be positive"
            )
        summary = run(args)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except (ConfigurationError, OSError, RuntimeError, ValueError) as exc:
        print(f"Eval Runner error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
