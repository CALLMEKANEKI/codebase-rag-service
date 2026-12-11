from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import runner
from eval.runner import _aggregate, _load_dataset, _percentile
from rag.indexing import IndexingService


def test_default_dataset_remains_development_dataset():
    assert runner.build_parser().get_default("dataset") == runner.DEFAULT_DATASET
    assert runner.DEFAULT_DATASET.parts[-2:] == ("dev", "E2_Dev_24.jsonl")


def test_percentile_interpolates_between_observations():
    assert _percentile([10.0, 20.0, 30.0], 0.5) == 20.0
    assert _percentile([10.0, 20.0], 0.95) == pytest.approx(19.5)
    assert _percentile([], 0.95) is None


def test_aggregate_reports_metrics_for_answerable_questions_only():
    rows = [
        {
            "repo": "pallets/flask",
            "category": "symbol_lookup",
            "answerable": True,
            "metrics": {
                **{f"hit_at_{k}": 1.0 for k in (1, 3, 5, 10)},
                **{f"recall_at_{k}": 0.5 for k in (1, 3, 5, 10)},
                **{f"precision_at_{k}": 0.5 for k in (1, 3, 5, 10)},
                "mrr_at_10": 1.0,
                "ndcg_at_10": 1.0,
            },
            "retrieval_ms": 10.0,
            "reranker_ms": None,
            "total_ms": 10.0,
        },
        {
            "repo": "pallets/flask",
            "category": "unanswerable",
            "answerable": False,
            "metrics": {
                **{f"hit_at_{k}": 0.0 for k in (1, 3, 5, 10)},
                **{f"recall_at_{k}": 0.0 for k in (1, 3, 5, 10)},
                **{f"precision_at_{k}": 0.0 for k in (1, 3, 5, 10)},
                "mrr_at_10": 0.0,
                "ndcg_at_10": 0.0,
            },
            "retrieval_ms": 20.0,
            "reranker_ms": None,
            "total_ms": 20.0,
        },
    ]

    result = _aggregate(rows)
    overall = result["overall"]
    assert overall["questions"] == 2
    assert overall["answerable_questions"] == 1
    assert overall["unanswerable_questions"] == 1
    assert overall["hit_at_1"] == 1.0
    assert overall["hit_at_5"] == 1.0
    assert overall["recall_at_1"] == 0.5
    assert overall["recall_at_5"] == 0.5
    assert overall["precision_at_5"] == 0.5
    assert overall["retrieval_ms_p50"] == 15.0
    assert result["by_repo"]["pallets/flask"]["questions"] == 2
    assert result["by_category"]["unanswerable"]["hit_at_5"] is None



def test_runner_requires_explicit_opt_in_for_test_evaluation(tmp_path, monkeypatch):
    dataset = _write_dataset(tmp_path, monkeypatch, "test")
    record = {
        "id": "question-1",
        "split": "test",
        "repo": "pallets/flask",
        "category": "symbol_lookup",
        "answerable": True,
        "question": "Find a Flask symbol.",
        "relevant": [],
    }
    dataset.write_text(json.dumps(record) + "\\n", encoding="utf-8")
    args = SimpleNamespace(dataset=dataset, profiles=tmp_path / "profiles.yaml")

    with pytest.raises(ValueError, match="Test-set evaluation is locked"):
        runner.run(args)


def test_runner_exposes_explicit_test_evaluation_flag():
    parser = runner.build_parser()
    args = parser.parse_args(
        [
            "--fastapi-root",
            "fastapi",
            "--flask-root",
            "flask",
            "--allow-test-evaluation",
        ]
    )

    assert args.allow_test_evaluation is True


def test_metrics_report_all_requested_k_values():
    ranked = [
        SimpleNamespace(
            chunk={"file_path": "a.py", "start_line": 10, "end_line": 20},
            rank=1,
        )
    ]
    relevant = [{"file_path": "a.py", "start_line": 10, "end_line": 19}]

    metrics = runner._metrics(ranked, relevant)

    assert set(metrics) == {
        *(f"hit_at_{k}" for k in (1, 3, 5, 10)),
        *(f"recall_at_{k}" for k in (1, 3, 5, 10)),
        *(f"precision_at_{k}" for k in (1, 3, 5, 10)),
        "mrr_at_10",
        "ndcg_at_10",
    }
    assert metrics["hit_at_1"] == 1.0
    assert metrics["recall_at_1"] == 1.0
    assert metrics["precision_at_1"] == 1.0


def _write_dataset(tmp_path, monkeypatch, split, *, location=None):
    eval_root = tmp_path / "eval"
    dataset_root = eval_root / "datasets"
    dataset_dir = dataset_root / split if location is None else location
    dataset_dir.mkdir(parents=True)
    dataset = dataset_dir / "dataset.jsonl"
    dataset.write_text(json.dumps({"id": "question-1", "split": split}) + "\n")
    monkeypatch.setattr(runner, "__file__", str(eval_root / "runner.py"))
    return dataset


@pytest.mark.parametrize("split", ["dev", "test"])
def test_dataset_loader_accepts_dataset_from_matching_split_directory(
    tmp_path, monkeypatch, split
):
    dataset = _write_dataset(tmp_path, monkeypatch, split)

    records = _load_dataset(dataset)

    assert records == [{"id": "question-1", "split": split}]


@pytest.mark.parametrize(
    ("directory_split", "record_split"),
    [("test", "dev"), ("dev", "test")],
)
def test_dataset_loader_rejects_record_with_wrong_split(
    tmp_path, monkeypatch, directory_split, record_split
):
    dataset = _write_dataset(tmp_path, monkeypatch, directory_split)
    dataset.write_text(
        json.dumps({"id": "question-1", "split": record_split}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=f"split={directory_split}"):
        _load_dataset(dataset)


def test_dataset_loader_rejects_a_dataset_outside_dev_and_test(tmp_path, monkeypatch):
    dataset = _write_dataset(
        tmp_path,
        monkeypatch,
        "other",
        location=tmp_path / "eval" / "datasets" / "other",
    )

    with pytest.raises(ValueError, match="only accepts dataset files"):
        _load_dataset(dataset)


@pytest.mark.parametrize("split", ["dev", "test"])
def test_run_summary_records_dataset_split(tmp_path, monkeypatch, split):
    dataset = _write_dataset(tmp_path, monkeypatch, split)
    record = {
        "id": "question-1",
        "split": split,
        "repo": "pallets/flask",
        "category": "symbol_lookup",
        "answerable": True,
        "question": "Find a Flask symbol.",
        "relevant": [],
    }
    dataset.write_text(json.dumps(record) + "\n", encoding="utf-8")
    profile = SimpleNamespace(commit_sha="a" * 40, id_prefix="fl")

    class FakeEmbedder:
        model_name = "fake-embedding"
        device = "cpu"

        def close(self):
            pass

    class FakeCache:
        def close(self):
            pass

    class FakeStore:
        def close(self):
            pass

    class FakeReranker:
        model_name = "fake-reranker"
        usage = None

        def _get_scorer(self):
            pass

        def rerank(self, query, candidates, top_k):
            return []

        def close(self):
            pass

    class FakeDenseRetriever:
        def __init__(self, embedder, store):
            pass

        def retrieve(self, index_id, query, top_k):
            return []

    class FakeBM25Retriever:
        def __init__(self, index_root):
            pass

        def retrieve(self, index_id, query, top_k):
            return []

    class FakeHybridRetriever:
        def __init__(self, dense, bm25, *, rrf_k):
            pass

        def retrieve(self, index_id, query, top_k):
            return []

    class FakeCachedEmbedder:
        model_name = "fake-embedding"

        def __init__(self, base, cache):
            pass

    monkeypatch.setattr(
        runner, "load_profiles", lambda path: {"pallets/flask": profile}
    )
    monkeypatch.setattr(runner, "verify_checkout", lambda *args: None)
    monkeypatch.setattr(
        runner,
        "_build_chunks",
        lambda repo_id, repo_root, selected_profile, index_id: (
            [{"chunk_id": "c1"}],
            1,
        ),
    )
    monkeypatch.setattr(
        runner, "SentenceTransformerEmbedder", lambda *args: FakeEmbedder()
    )
    monkeypatch.setattr(
        runner, "SQLiteEmbeddingCache", lambda *args, **kwargs: FakeCache()
    )
    monkeypatch.setattr(runner, "CachedEmbedder", FakeCachedEmbedder)
    monkeypatch.setattr(runner, "QdrantVectorStore", lambda **kwargs: FakeStore())
    monkeypatch.setattr(
        runner, "CrossEncoderReranker", lambda *args, **kwargs: FakeReranker()
    )
    monkeypatch.setattr(runner, "DenseRetriever", FakeDenseRetriever)
    monkeypatch.setattr(runner, "BM25Retriever", FakeBM25Retriever)
    monkeypatch.setattr(runner, "HybridRetriever", FakeHybridRetriever)
    monkeypatch.setattr(
        runner.BM25Index,
        "build",
        classmethod(
            lambda cls, path, chunks: (
                Path(path).parent.mkdir(parents=True, exist_ok=True),
                Path(path).touch(),
            )
        ),
    )
    monkeypatch.setattr(IndexingService, "index_chunks", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "_ranked_payload", lambda ranked: [])
    monkeypatch.setattr(
        runner,
        "build_context",
        lambda *args, **kwargs: SimpleNamespace(
            text="", sources=[], truncated_sources=0
        ),
    )

    args = SimpleNamespace(
        allow_test_evaluation=True,
        dataset=dataset,
        profiles=tmp_path / "profiles.yaml",
        fastapi_root=None,
        flask_root=tmp_path / "flask",
        output=tmp_path / "results",
        model=None,
        embedding_provider="local",
        device="cpu",
        reranker_provider="local",
        reranker_model=None,
        reranker_device="cpu",
        openrouter_base_url="",
        openrouter_timeout=1.0,
        openrouter_max_retries=0,
        embedding_api_batch_size=1,
        embedding_dimension=None,
        top_k=1,
        candidate_multiplier=1,
        max_candidates=1,
        rrf_k=1,
        batch_size=1,
        header_enabled=False,
        context_max_chars=100,
    )

    summary = runner.run(args)

    assert summary["metadata"]["split"] == split
