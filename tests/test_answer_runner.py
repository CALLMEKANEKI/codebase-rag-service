import pytest

from eval.answer_runner import _primary_chunks
from eval.tools.corpus import ConfigurationError


def make_chunk(
    chunk_id: str,
    start: int,
    end: int,
    file_path: str = "fastapi/dependencies/utils.py",
):
    return {
        "chunk_id": chunk_id,
        "file_path": file_path,
        "start_line": start,
        "end_line": end,
        "text": f"lines {start}-{end}",
    }


def test_oracle_combines_multiple_chunks_for_long_ground_truth_range():
    chunks = [
        make_chunk("part-1", 641, 700),
        make_chunk("part-2", 691, 750),
        make_chunk("part-3", 741, 800),
        make_chunk("unrelated", 801, 860),
    ]
    relevant = [
        {
            "role": "primary",
            "order": 1,
            "file_path": "fastapi/dependencies/utils.py",
            "start_line": 643,
            "end_line": 791,
        }
    ]

    result = _primary_chunks(chunks, relevant)

    assert [item.chunk["chunk_id"] for item in result] == [
        "part-1",
        "part-2",
        "part-3",
    ]
    assert [item.rank for item in result] == [1, 2, 3]


def test_oracle_coverage_uses_union_of_overlapping_intervals():
    chunks = [
        make_chunk("first", 10, 39, "src/app.py"),
        make_chunk("second", 35, 64, "src/app.py"),
    ]
    relevant = [
        {
            "role": "primary",
            "order": 1,
            "file_path": "src/app.py",
            "start_line": 10,
            "end_line": 64,
        }
    ]

    result = _primary_chunks(chunks, relevant)

    assert [item.chunk["chunk_id"] for item in result] == ["first", "second"]


def test_oracle_still_rejects_insufficient_union_coverage():
    chunks = [
        make_chunk("partial", 10, 29, "src/app.py"),
    ]
    relevant = [
        {
            "role": "primary",
            "order": 1,
            "file_path": "src/app.py",
            "start_line": 10,
            "end_line": 64,
        }
    ]

    with pytest.raises(
        ConfigurationError,
        match=r"src/app\.py:10-64",
    ):
        _primary_chunks(chunks, relevant)


def test_oracle_preserves_primary_ground_truth_order_and_deduplicates_chunks():
    chunks = [
        make_chunk("shared", 10, 69, "src/app.py"),
        make_chunk("later", 70, 129, "src/app.py"),
    ]
    relevant = [
        {
            "role": "primary",
            "order": 2,
            "file_path": "src/app.py",
            "start_line": 70,
            "end_line": 100,
        },
        {
            "role": "primary",
            "order": 1,
            "file_path": "src/app.py",
            "start_line": 10,
            "end_line": 40,
        },
    ]

    result = _primary_chunks(chunks, relevant)

    assert [item.chunk["chunk_id"] for item in result] == ["shared", "later"]


def test_runner_exposes_opt_in_retrieval_trace_flag():
    from eval.answer_runner import build_parser

    args = build_parser().parse_args(
        [
            "--fastapi-root",
            "fastapi",
            "--flask-root",
            "flask",
            "--retrieval-output",
            "retrieval",
            "--retrieval-trace",
        ]
    )

    assert args.retrieval_trace is True
