"""Tests for Milestone 9: evaluation metrics."""

from __future__ import annotations

import pytest

from evaluation.metrics import (
    citation_accuracy,
    keyword_answer_relevance,
    mean_reciprocal_rank,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_and_recall_at_k() -> None:
    retrieved = ["d1", "d2", "d3"]
    relevant = {"d1", "d3", "d4"}
    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)
    assert precision_at_k([], relevant, k=3) == 0.0
    assert recall_at_k(retrieved, set(), k=3) == 0.0


def test_mrr() -> None:
    assert reciprocal_rank(["a", "b", "c"], {"b"}) == pytest.approx(0.5)
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0
    assert mean_reciprocal_rank([(["a", "b"], {"a"}), (["a", "b"], {"b"})]) == pytest.approx(0.75)


def test_percentiles() -> None:
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(vals, 50) == pytest.approx(30.0)
    assert percentile(vals, 95) == pytest.approx(48.0)
    assert percentile([], 50) == 0.0


def test_citation_accuracy_and_keyword_relevance() -> None:
    assert citation_accuracy([("a.pdf", 2, 3)], "a.pdf", 2, []) == 1.0
    assert citation_accuracy([("a.pdf", 2, 3)], "a.pdf", 5, []) == 0.0
    assert citation_accuracy([("a.pdf", 2, 3)], "a.pdf", 2, ["C9"]) == 0.0
    assert keyword_answer_relevance("Max upload is 20 MB.", ["20 MB", "PDF"]) == pytest.approx(0.5)
