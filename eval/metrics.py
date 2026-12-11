from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

COVERAGE_THRESHOLD = 0.5


def _line_range(item: dict[str, Any]) -> tuple[str, int, int] | None:
    path = str(item.get("file_path") or "")
    try:
        start = int(item.get("start_line") or 1)
        end = int(item.get("end_line") or start)
    except (TypeError, ValueError):
        return None
    if not path or start < 1 or end < start:
        return None
    return path, start, end


def _unique_relevant(relevant: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[tuple[str, int, int], dict[str, Any]] = {}
    for item in relevant:
        line_range = _line_range(item)
        if line_range is not None:
            unique.setdefault(line_range, item)
    return list(unique.values())


def is_relevant(chunk: dict[str, Any], relevant: Iterable[dict[str, Any]]) -> bool:
    chunk_range = _line_range(chunk)
    if chunk_range is None:
        return False
    path, start, end = chunk_range
    for item in relevant:
        gold_range = _line_range(item)
        if gold_range is None:
            continue
        gold_path, gold_start, gold_end = gold_range
        if path != gold_path:
            continue
        overlap = max(0, min(end, gold_end) - max(start, gold_start) + 1)
        gold_length = gold_end - gold_start + 1
        if overlap / gold_length >= COVERAGE_THRESHOLD:
            return True
    return False


def _unique_ranked(ranked: Sequence[Any]) -> list[Any]:
    unique: list[Any] = []
    seen: set[tuple[Any, ...]] = set()
    for result in ranked:
        chunk = result.chunk
        key = (
            "chunk_id",
            chunk.get("chunk_id"),
        ) if chunk.get("chunk_id") is not None else (
            "range",
            *_line_range(chunk) if _line_range(chunk) is not None else ("", 0, 0),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(result)
    return unique


def _maximum_matching_count(
    ranked: Sequence[Any], relevant: Sequence[dict[str, Any]]
) -> int:
    candidates = _unique_ranked(ranked)
    gold = _unique_relevant(relevant)
    matched_candidate_by_gold: dict[int, int] = {}

    def assign(candidate_index: int, visited: set[int]) -> bool:
        for gold_index, item in enumerate(gold):
            if gold_index in visited or not is_relevant(
                candidates[candidate_index].chunk, [item]
            ):
                continue
            visited.add(gold_index)
            previous = matched_candidate_by_gold.get(gold_index)
            if previous is None or assign(previous, visited):
                matched_candidate_by_gold[gold_index] = candidate_index
                return True
        return False

    for candidate_index in range(len(candidates)):
        assign(candidate_index, set())
    return len(matched_candidate_by_gold)


def hit_at_k(
    ranked: Sequence[Any], relevant: Iterable[dict[str, Any]], k: int
) -> float:
    if k < 1:
        raise ValueError("k must be positive")
    gold = _unique_relevant(relevant)
    return float(any(is_relevant(item.chunk, gold) for item in _unique_ranked(ranked[:k])))


def recall_at_k(
    ranked: Sequence[Any], relevant: Iterable[dict[str, Any]], k: int
) -> float:
    if k < 1:
        raise ValueError("k must be positive")
    gold = _unique_relevant(relevant)
    if not gold:
        return 0.0
    return _maximum_matching_count(ranked[:k], gold) / len(gold)


def precision_at_k(
    ranked: Sequence[Any], relevant: Iterable[dict[str, Any]], k: int
) -> float:
    if k < 1:
        raise ValueError("k must be positive")
    gold = _unique_relevant(relevant)
    if not gold:
        return 0.0
    return _maximum_matching_count(ranked[:k], gold) / k


def reciprocal_rank(ranked: Sequence[Any], relevant: Iterable[dict[str, Any]]) -> float:
    gold = _unique_relevant(relevant)
    for rank, result in enumerate(ranked, start=1):
        if is_relevant(result.chunk, gold):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    ranked: Sequence[Any], relevant: Iterable[dict[str, Any]], k: int
) -> float:
    if k < 1:
        raise ValueError("k must be positive")
    gold = _unique_relevant(relevant)
    if not gold:
        return 0.0

    candidates = _unique_ranked(ranked[:k])
    previous_match_count = 0
    dcg = 0.0
    for rank, result in enumerate(candidates, start=1):
        current_match_count = _maximum_matching_count(candidates[:rank], gold)
        if current_match_count > previous_match_count:
            dcg += 1.0 / math.log2(rank + 1)
        previous_match_count = current_match_count

    ideal_hits = min(len(gold), k)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / ideal if ideal else 0.0
