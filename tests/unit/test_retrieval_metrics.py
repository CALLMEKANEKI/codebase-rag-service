from dataclasses import dataclass

import pytest

from eval.metrics import (
    hit_at_k,
    is_relevant,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


@dataclass
class Result:
    chunk: dict


def test_ground_truth_coverage_threshold_is_inclusive_at_fifty_percent():
    relevant = [{"file_path": "a.py", "start_line": 10, "end_line": 29}]

    assert not is_relevant(
        {"file_path": "a.py", "start_line": 10, "end_line": 18}, relevant
    )
    assert is_relevant(
        {"file_path": "a.py", "start_line": 10, "end_line": 19}, relevant
    )
    assert is_relevant(
        {"file_path": "a.py", "start_line": 10, "end_line": 20}, relevant
    )


def test_relevance_requires_matching_path_and_valid_inclusive_line_ranges():
    relevant = [{"file_path": "a.py", "start_line": 10, "end_line": 19}]

    assert is_relevant(
        {"file_path": "a.py", "start_line": 1, "end_line": 14}, relevant
    )
    assert not is_relevant(
        {"file_path": "b.py", "start_line": 10, "end_line": 19}, relevant
    )
    assert not is_relevant(
        {"file_path": "a.py", "start_line": 20, "end_line": 10}, relevant
    )


def test_hit_recall_precision_and_mrr_use_coverage_relevance():
    ranked = [
        Result({"file_path": "a.py", "start_line": 10, "end_line": 18}),
        Result({"file_path": "b.py", "start_line": 10, "end_line": 19}),
        Result({"file_path": "c.py", "start_line": 1, "end_line": 5}),
    ]
    relevant = [
        {"file_path": "a.py", "start_line": 10, "end_line": 29},
        {"file_path": "b.py", "start_line": 10, "end_line": 29},
    ]

    assert hit_at_k(ranked, relevant, 1) == 0.0
    assert hit_at_k(ranked, relevant, 2) == 1.0
    assert recall_at_k(ranked, relevant, 1) == 0.0
    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert reciprocal_rank(ranked, relevant) == 0.5


def test_recall_and_precision_deduplicate_ground_truth_and_duplicate_chunks():
    duplicate = Result(
        {"chunk_id": "same", "file_path": "a.py", "start_line": 10, "end_line": 20}
    )
    ranked = [
        duplicate,
        Result(
            {"chunk_id": "same", "file_path": "a.py", "start_line": 10, "end_line": 20}
        ),
    ]
    relevant = [
        {"file_path": "a.py", "start_line": 12, "end_line": 16},
        {"file_path": "a.py", "start_line": 12, "end_line": 16},
    ]

    assert recall_at_k(ranked, relevant, 2) == 1.0
    assert precision_at_k(ranked, relevant, 2) == 0.5


def test_one_chunk_cannot_claim_multiple_ground_truths_for_precision_or_recall():
    ranked = [Result({"file_path": "a.py", "start_line": 1, "end_line": 30})]
    relevant = [
        {"file_path": "a.py", "start_line": 3, "end_line": 5},
        {"file_path": "a.py", "start_line": 15, "end_line": 17},
    ]

    assert recall_at_k(ranked, relevant, 1) == 0.5
    assert precision_at_k(ranked, relevant, 1) == 1.0


def test_metrics_reject_non_positive_k():
    with pytest.raises(ValueError, match="k must be positive"):
        hit_at_k([], [], 0)
    with pytest.raises(ValueError, match="k must be positive"):
        recall_at_k([], [], 0)
    with pytest.raises(ValueError, match="k must be positive"):
        precision_at_k([], [], 0)
    with pytest.raises(ValueError, match="k must be positive"):
        ndcg_at_k([], [], 0)


def test_ndcg_does_not_count_duplicate_chunks_for_the_same_ground_truth():
    ranked = [
        Result({"file_path": "a.py", "start_line": 10, "end_line": 20}),
        Result({"file_path": "a.py", "start_line": 12, "end_line": 18}),
    ]
    relevant = [{"file_path": "a.py", "start_line": 14, "end_line": 16}]

    assert ndcg_at_k(ranked, relevant, 2) == 1.0


def test_ndcg_is_bounded_when_one_chunk_overlaps_multiple_ground_truth_ranges():
    ranked = [Result({"file_path": "a.py", "start_line": 1, "end_line": 30})]
    relevant = [
        {"file_path": "a.py", "start_line": 3, "end_line": 5},
        {"file_path": "a.py", "start_line": 15, "end_line": 17},
    ]

    assert 0.0 <= ndcg_at_k(ranked, relevant, 2) < 1.0
