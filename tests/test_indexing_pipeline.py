import json
import threading
from pathlib import Path

import pytest

from rag.indexing_pipeline import IndexCancelled, ParserFailureError, run_indexing
from rag.retrieval.bm25 import BM25Retriever


class FakeEmbedder:
    dim = 3
    model_name = "fake"

    def embed_documents(self, texts):
        return [[float(len(text)), 1.0, 0.0] for text in texts]


class FakeStore:
    def __init__(self):
        self.collection = None
        self.points = []

    def create_collection(self, index_id, vector_size):
        self.collection = (index_id, vector_size)

    def upsert(self, index_id, chunks, vectors):
        self.points.extend(zip(chunks, vectors, strict=True))

    def search(self, index_id, vector, top_k):
        return []

    def delete(self, index_id):
        self.collection = None


def test_indexing_pipeline_creates_snapshot_chunks_and_vectors(tmp_path, monkeypatch):
    commit_sha = "b" * 40

    def fake_clone(repo_url, destination, ref=None):
        destination = Path(destination)
        destination.mkdir(parents=True)
        (destination / "app.py").write_text(
            "def greet(name):\n    return f'hello {name}'\n",
            encoding="utf-8",
        )
        return commit_sha

    monkeypatch.setattr("rag.indexing_pipeline.clone_repository", fake_clone)
    statuses = []
    store = FakeStore()
    index_root = tmp_path / "indexes" / "idx_test"

    run_indexing(
        index_id="idx_test",
        repo_url="https://github.com/example/repo",
        ref="main",
        index_root=index_root,
        embedder=FakeEmbedder(),
        store=store,
        update_status=lambda **values: statuses.append(values),
        cancelled=threading.Event(),
    )

    assert (index_root / "manifest.json").is_file()
    assert (index_root / "snapshot" / "app.py").is_file()
    assert (index_root / "chunks.jsonl").is_file()
    assert store.collection == ("idx_test", 3)
    assert len(store.points) == 1
    assert statuses[-1]["status"] == "ready"
    assert statuses[-1]["commit_sha"] == commit_sha
    lexical_results = BM25Retriever(index_root.parent).retrieve("idx_test", "greet")
    assert lexical_results
    assert lexical_results[0].chunk["index_id"] == "idx_test"


def test_indexing_pipeline_snapshots_and_chunks_mixed_languages(
    tmp_path, monkeypatch
):
    def fake_clone(repo_url, destination, ref=None):
        destination = Path(destination)
        destination.mkdir(parents=True)
        (destination / "app.py").write_text(
            "def answer():\n    return 42\n", encoding="utf-8"
        )
        (destination / "helper_test.py").write_text(
            "def helper():\n    return True\n", encoding="utf-8"
        )
        (destination / "module.ts").write_text(
            "export const answer = 42;\n", encoding="utf-8"
        )
        (destination / "README.md").write_text("# docs\n", encoding="utf-8")
        (destination / "package.json").write_text(
            '{"name": "sample"}\n', encoding="utf-8"
        )
        return "e" * 40

    monkeypatch.setattr("rag.indexing_pipeline.clone_repository", fake_clone)
    index_root = tmp_path / "indexes" / "idx_mixed"
    store = FakeStore()

    run_indexing(
        index_id="idx_mixed",
        repo_url="https://github.com/example/mixed",
        ref="main",
        index_root=index_root,
        embedder=FakeEmbedder(),
        store=store,
        update_status=lambda **values: None,
        cancelled=threading.Event(),
    )

    manifest = json.loads((index_root / "manifest.json").read_text(encoding="utf-8"))
    files = {entry["path"]: entry for entry in manifest["files"]}
    chunks = [
        json.loads(line)
        for line in (index_root / "chunks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert manifest["stats"]["files"] == 3
    assert manifest["stats"]["processed_by_language"] == {
        "python": 2,
        "typescript": 1,
    }
    assert manifest["stats"]["selected_by_language"] == {
        "python": 2,
        "typescript": 1,
    }
    assert manifest["stats"]["snapshotted_by_language"] == {
        "python": 2,
        "typescript": 1,
    }
    assert manifest["stats"]["chunked_by_language"] == {
        "python": 2,
        "typescript": 1,
    }
    assert manifest["stats"]["chunks_by_language"] == {
        "python": 2,
        "typescript": 1,
    }
    assert manifest["stats"]["parse_failures"] == 0
    assert manifest["stats"]["failed_by_language"] == {}
    assert manifest["stats"]["failure_samples"] == []
    assert manifest["stats"]["skipped_by_language"] == {
        "documentation": 1,
        "unknown": 1,
    }
    assert files["module.ts"]["language"] == "typescript"
    assert files["module.ts"]["content_kind"] == "source"
    assert files["helper_test.py"]["content_kind"] == "test"
    assert (index_root / "snapshot" / "module.ts").is_file()
    assert not (index_root / "snapshot" / "README.md").exists()
    assert {chunk["content_kind"] for chunk in chunks} == {"source", "test"}
    assert {Path(chunk["file_path"]).suffix for chunk in chunks} == {".py", ".ts"}
    assert len(store.points) == len(chunks)


def test_indexing_pipeline_stops_when_cancelled_after_clone(tmp_path, monkeypatch):
    cancelled = threading.Event()

    def fake_clone(repo_url, destination, ref=None):
        Path(destination).mkdir(parents=True)
        cancelled.set()
        return "c" * 40

    monkeypatch.setattr("rag.indexing_pipeline.clone_repository", fake_clone)

    try:
        run_indexing(
            index_id="idx_cancel",
            repo_url="https://github.com/example/repo",
            ref=None,
            index_root=tmp_path / "idx_cancel",
            embedder=FakeEmbedder(),
            store=FakeStore(),
            update_status=lambda **values: None,
            cancelled=cancelled,
        )
    except IndexCancelled:
        pass
    else:
        raise AssertionError("cancelled job should stop before parsing")


def test_indexing_pipeline_accepts_javascript_only_repository(tmp_path, monkeypatch):
    def fake_clone(repo_url, destination, ref=None):
        destination = Path(destination)
        destination.mkdir(parents=True)
        (destination / "package.json").write_text(
            '{"name": "javascript-only"}',
            encoding="utf-8",
        )
        (destination / "src").mkdir()
        (destination / "src" / "index.ts").write_text(
            "export const answer = 42;\n",
            encoding="utf-8",
        )
        return "d" * 40

    monkeypatch.setattr("rag.indexing_pipeline.clone_repository", fake_clone)
    statuses = []
    store = FakeStore()
    index_root = tmp_path / "idx_js_only"

    run_indexing(
        index_id="idx_js_only",
        repo_url="https://github.com/example/js-only",
        ref="main",
        index_root=index_root,
        embedder=FakeEmbedder(),
        store=store,
        update_status=lambda **values: statuses.append(values),
        cancelled=threading.Event(),
    )

    manifest = json.loads((index_root / "manifest.json").read_text(encoding="utf-8"))
    chunks = [
        json.loads(line)
        for line in (index_root / "chunks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert manifest["stats"]["chunked_by_language"] == {"typescript": 1}
    assert chunks and all(item["file_path"] == "src/index.ts" for item in chunks)
    assert len(store.points) == len(chunks)
    assert statuses[-1]["status"] == "ready"



def test_indexing_pipeline_keeps_good_files_when_a_parser_fails(
    tmp_path, monkeypatch
):
    def fake_clone(repo_url, destination, ref=None):
        destination = Path(destination)
        destination.mkdir(parents=True)
        (destination / "broken.py").write_text(
            "def broken(:\n    return 1\n", encoding="utf-8"
        )
        (destination / "good.py").write_text(
            "def answer():\n    return 42\n", encoding="utf-8"
        )
        return "f" * 40

    monkeypatch.setattr("rag.indexing_pipeline.clone_repository", fake_clone)
    statuses = []
    store = FakeStore()
    index_root = tmp_path / "idx_partial"

    run_indexing(
        index_id="idx_partial",
        repo_url="https://github.com/example/partial",
        ref="main",
        index_root=index_root,
        embedder=FakeEmbedder(),
        store=store,
        update_status=lambda **values: statuses.append(values),
        cancelled=threading.Event(),
    )

    manifest = json.loads((index_root / "manifest.json").read_text(encoding="utf-8"))
    chunks = [
        json.loads(line)
        for line in (index_root / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert statuses[-1]["status"] == "ready"
    assert manifest["stats"]["parse_failures"] == 1
    assert manifest["stats"]["failed_by_language"] == {"python": 1}
    assert manifest["stats"]["failure_samples"] == [
        {"path": "broken.py", "language": "python", "code": "PARSER_ERROR"}
    ]
    assert manifest["stats"]["chunked_by_language"] == {"python": 1}
    assert manifest["stats"]["chunks_by_language"] == {"python": 1}
    assert chunks and all(item["file_path"] == "good.py" for item in chunks)
    assert len(store.points) == len(chunks)


def test_indexing_pipeline_fails_when_every_source_parser_fails(
    tmp_path, monkeypatch
):
    def fake_clone(repo_url, destination, ref=None):
        destination = Path(destination)
        destination.mkdir(parents=True)
        (destination / "broken.py").write_text(
            "def broken(:\n    return 1\n", encoding="utf-8"
        )
        return "1" * 40

    monkeypatch.setattr("rag.indexing_pipeline.clone_repository", fake_clone)
    statuses = []
    index_root = tmp_path / "idx_all_failed"

    with pytest.raises(
        ParserFailureError,
        match="No supported source files could be parsed successfully",
    ):
        run_indexing(
            index_id="idx_all_failed",
            repo_url="https://github.com/example/all-failed",
            ref="main",
            index_root=index_root,
            embedder=FakeEmbedder(),
            store=FakeStore(),
            update_status=lambda **values: statuses.append(values),
            cancelled=threading.Event(),
        )

    assert statuses[-1]["status"] == "failed"
    assert statuses[-1]["error_code"] == "PARSER_ERROR"
    assert statuses[-1]["stage"] == "parsing"
    manifest = json.loads((index_root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stats"]["chunks"] == 0
    assert manifest["stats"]["parse_failures"] == 1
