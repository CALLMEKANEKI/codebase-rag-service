from __future__ import annotations

import pytest

from rag.embeddings.fake import FakeEmbedder
from rag.generation.citations import validate_citations
from rag.generation.context import build_context
from rag.indexing import IndexingService
from rag.parsing.chunking import chunk_source_bytes
from rag.retrieval.bm25 import BM25Index, BM25Retriever
from rag.retrieval.dense import DenseRetriever
from rag.retrieval.hybrid import HybridRetriever
from rag.vectorstore.qdrant_store import QdrantVectorStore


@pytest.mark.parametrize(
    ("file_path", "source", "expected_qualname"),
    [
        (
            "src/app.py",
            'def dispatch_request():\n    return "ok"\n',
            "dispatch_request",
        ),
        (
            "src/app.js",
            "export function greet(name) {\n  return name;\n}\n",
            "greet",
        ),
        (
            "src/models.ts",
            "export interface User {\n  name: string;\n}\n",
            "User",
        ),
        (
            "src/View.tsx",
            (
                "interface Props { value: string }\n"
                "function View(props: Props) { return <div>{props.value}</div>; }\n"
            ),
            "View",
        ),
        (
            "src/Greeter.java",
            "package sample;\nclass Greeter {\n  void greet() {}\n}\n",
            "sample.Greeter.greet",
        ),
        (
            "src/Greeter.cs",
            "namespace Sample;\nclass Greeter {\n  void Greet() {}\n}\n",
            "Sample.Greeter.Greet",
        ),
    ],
)
def test_multilanguage_chunks_survive_retrieval_context_and_citations(
    tmp_path, file_path, source, expected_qualname
):
    index_id = "idx_multilang"
    commit_sha = "a" * 40
    parsed_chunks = chunk_source_bytes(
        source.encode("utf-8"),
        index_id=index_id,
        commit_sha=commit_sha,
        file_path=file_path,
        content_kind="source",
    )
    target = next(
        (chunk for chunk in parsed_chunks if chunk.qualname == expected_qualname),
        None,
    )
    assert target is not None

    chunks = [
        {
            **chunk.to_dict(),
            "display_name": "example/multilang",
            "doc_first_line": "Representative source declaration.",
        }
        for chunk in parsed_chunks
    ]

    embedder = FakeEmbedder(dim=32)
    store = QdrantVectorStore()
    try:
        IndexingService(embedder, store).index_chunks(index_id, chunks)
        bm25_path = tmp_path / "indexes" / index_id / "bm25.sqlite3"
        BM25Index.build(bm25_path, chunks)

        dense = DenseRetriever(embedder, store)
        lexical = BM25Retriever(tmp_path / "indexes")
        hybrid = HybridRetriever(dense, lexical)

        dense_results = dense.retrieve(index_id, target.text, top_k=len(chunks))
        lexical_results = lexical.retrieve(
            index_id, expected_qualname, top_k=len(chunks)
        )
        hybrid_results = hybrid.retrieve(
            index_id,
            expected_qualname,
            top_k=len(chunks),
        )

        assert any(item.chunk["chunk_id"] == target.chunk_id for item in dense_results)
        assert any(
            item.chunk["chunk_id"] == target.chunk_id for item in lexical_results
        )
        selected = next(
            item for item in hybrid_results if item.chunk["chunk_id"] == target.chunk_id
        )

        context = build_context([selected])
        assert f"{file_path}:{target.start_line}-{target.end_line}" in context.text
        assert expected_qualname in context.text
        assert "example/multilang" in context.text
        assert commit_sha[:12] in context.text

        answer, citations = validate_citations(
            "The implementation is shown here [1].",
            context.sources,
            question="Where is this implementation?",
        )
        assert answer == "The implementation is shown here [1]."
        assert len(citations) == 1
        citation = citations[0]
        assert citation["file_path"] == file_path
        assert citation["symbol"] == expected_qualname
        assert citation["start_line"] == target.start_line
        assert citation["end_line"] == target.end_line
        assert citation["snippet"] == target.text
    finally:
        store.close()
