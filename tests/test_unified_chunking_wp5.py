from __future__ import annotations

import pytest

from rag.parsing.chunking import SourceError, chunk_source_bytes


@pytest.mark.parametrize(
    ("file_path", "source", "expected_qualname"),
    [
        (
            "src/app.js",
            "export function greet(name) {\n  return name;\n}\n",
            "greet",
        ),
        (
            "src/app.ts",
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
            (
                "package sample;\n"
                "class Greeter {\n"
                "  void greet() {}\n"
                "}\n"
            ),
            "sample.Greeter.greet",
        ),
        (
            "src/Greeter.cs",
            (
                "namespace Sample;\n"
                "class Greeter {\n"
                "  void Greet() {}\n"
                "}\n"
            ),
            "Sample.Greeter.Greet",
        ),
    ],
)
def test_unified_chunker_emits_normalized_chunks_for_registered_languages(
    file_path, source, expected_qualname
):
    chunks = chunk_source_bytes(
        source.encode("utf-8"),
        index_id="idx_multi",
        commit_sha="a" * 40,
        file_path=file_path,
        content_kind="source",
    )

    matching = [chunk for chunk in chunks if chunk.qualname == expected_qualname]
    assert matching
    assert all(chunk.file_path == file_path for chunk in matching)
    assert all(chunk.content_kind == "source" for chunk in matching)
    assert all(chunk.text.strip() for chunk in matching)
    assert all(chunk.start_line <= chunk.end_line for chunk in matching)
    assert all(chunk.chunk_id for chunk in matching)


def test_unified_chunker_preserves_test_content_kind_and_stable_identity():
    source = "export function helper() { return true; }\n"
    kwargs = {
        "index_id": "idx_test",
        "commit_sha": "b" * 40,
        "file_path": "helper.test.js",
        "content_kind": "test",
    }

    first = chunk_source_bytes(source.encode(), **kwargs)
    second = chunk_source_bytes(source.encode(), **kwargs)

    assert first
    assert all(chunk.content_kind == "test" for chunk in first)
    assert [chunk.chunk_id for chunk in first] == [
        chunk.chunk_id for chunk in second
    ]


def test_unified_chunker_uses_fixed_windows_for_non_python_sources():
    source = "".join(f"const value{i} = {i};\n" for i in range(130))
    chunks = chunk_source_bytes(
        source.encode(),
        index_id="idx_fixed",
        commit_sha="c" * 40,
        file_path="src/values.ts",
        strategy="fixed",
    )

    assert [(chunk.start_line, chunk.end_line) for chunk in chunks] == [
        (1, 60),
        (51, 110),
        (101, 130),
    ]
    assert all(chunk.symbol_kind == "other" for chunk in chunks)


def test_unified_chunker_rejects_unsupported_extensions():
    with pytest.raises(SourceError, match="parser status is unsupported"):
        chunk_source_bytes(
            b"not source",
            index_id="idx_unsupported",
            commit_sha="d" * 40,
            file_path="data.unknown",
        )
