"""Evaluation metrics for MiniRAG retrieval, citations, refusal, and latency."""

from __future__ import annotations

import math
from typing import Iterable


def precision_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    """Fraction of top-K retrieved items that are relevant."""
    if k <= 0:
        return 0.0
    top_items = retrieved_doc_ids[:k]
    if not top_items:
        return 0.0
    hits = sum(1 for item in top_items if item in relevant_doc_ids)
    return hits / k


def recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    """Fraction of all relevant items retrieved within top-K (deduplicated)."""
    if not relevant_doc_ids or k <= 0:
        return 0.0
    top_set = set(retrieved_doc_ids[:k])
    hits = len(top_set & relevant_doc_ids)
    return hits / len(relevant_doc_ids)


def reciprocal_rank(retrieved_doc_ids: list[str], relevant_doc_ids: set[str]) -> float:
    """1 / rank of the first relevant item (1-based), or 0.0 if none found."""
    for rank, item in enumerate(retrieved_doc_ids, start=1):
        if item in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(runs: list[tuple[list[str], set[str]]]) -> float:
    """Average reciprocal rank across all answerable queries."""
    if not runs:
        return 0.0
    return sum(reciprocal_rank(ret, rel) for ret, rel in runs) / len(runs)


def percentile(values: Iterable[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) for latency metrics."""
    sorted_vals = sorted(values)
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])

    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_vals[low])
    weight = rank - low
    return float(sorted_vals[low] * (1.0 - weight) + sorted_vals[high] * weight)


def keyword_answer_relevance(answer: str, expected_keywords: list[str]) -> float:
    """Simple transparent lexical coverage score (0..1) for answer relevance.

    Checks what fraction of manually curated key facts/terms appear in the answer.
    For deeper semantic grading, pair with manual 1-5 human scoring.
    """
    if not expected_keywords:
        return 0.0
    lowered = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lowered)
    return hits / len(expected_keywords)


def citation_accuracy(
    valid_citation_pages: list[tuple[str, int, int]],
    expected_doc: str | None,
    expected_page: int | None,
    invalid_citations: list[str],
) -> float:
    """Return 1.0 if at least one valid citation matches the target source with zero invalid tags."""
    if invalid_citations:
        return 0.0
    if not expected_doc:
        return 1.0 if not valid_citation_pages else 0.0
    for filename, page_start, page_end in valid_citation_pages:
        if filename == expected_doc:
            if expected_page is None or (page_start <= expected_page <= page_end):
                return 1.0
    return 0.0
