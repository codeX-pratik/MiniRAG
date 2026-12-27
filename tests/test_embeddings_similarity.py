"""Tests for Milestones 3 & 4: embeddings, normalization, persistence, and cosine similarity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.core.embeddings import (
    DeterministicHashEmbedder,
    l2_normalize,
    load_vectors,
    save_vectors,
)
from backend.core.similarity import (
    cosine_similarity_matrix,
    cosine_similarity_pair,
    top_k_indices,
)


class TestEmbeddings:
    """Embedding dimension, normalization, and .npy save/load tests."""

    def test_hash_embedder_dimensions_and_unit_norm(self) -> None:
        embedder = DeterministicHashEmbedder(dimension=384)
        matrix = embedder.embed_texts(["hello world", "cosine similarity search"])
        assert matrix.shape == (2, 384)
        assert matrix.dtype == np.float32
        norms = np.linalg.norm(matrix, axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-5)

    def test_embed_query_matches_batch_embedding(self) -> None:
        embedder = DeterministicHashEmbedder(dimension=64)
        batch_vec = embedder.embed_texts(["retrieval augmented generation"])[0]
        query_vec = embedder.embed_query("retrieval augmented generation")
        np.testing.assert_allclose(batch_vec, query_vec, atol=1e-6)

    def test_l2_normalize_handles_zero_vector_safely(self) -> None:
        vec = np.zeros((3, 4), dtype=np.float32)
        vec[1] = [3.0, 4.0, 0.0, 0.0]
        normed = l2_normalize(vec)
        assert np.all(np.isfinite(normed))
        np.testing.assert_allclose(normed[0], np.zeros(4))
        np.testing.assert_allclose(normed[1], [0.6, 0.8, 0.0, 0.0], atol=1e-6)

    def test_l2_normalize_rejects_nan(self) -> None:
        with pytest.raises(ValueError, match="NaN"):
            l2_normalize(np.array([1.0, np.nan], dtype=np.float32))

    def test_save_and_load_vectors_roundtrip(self, tmp_path: Path) -> None:
        out = tmp_path / "vecs.npy"
        original = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        save_vectors(out, original)
        loaded = load_vectors(out)
        assert loaded.dtype == np.float32
        np.testing.assert_allclose(original, loaded)


class TestCosineSimilarity:
    """Manual NumPy cosine similarity and Top-K ranking tests."""

    def test_known_vector_pairs(self) -> None:
        assert cosine_similarity_pair(np.array([1, 0]), np.array([1, 0])) == pytest.approx(1.0)
        assert cosine_similarity_pair(np.array([1, 0]), np.array([0, 1])) == pytest.approx(0.0)
        assert cosine_similarity_pair(np.array([1, 0]), np.array([-1, 0])) == pytest.approx(-1.0)
        assert cosine_similarity_pair(np.array([2, 0]), np.array([5, 0])) == pytest.approx(1.0)

    def test_zero_vectors_return_zero_without_nan(self) -> None:
        assert cosine_similarity_pair(np.array([0, 0]), np.array([1, 1])) == 0.0
        matrix = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        scores = cosine_similarity_matrix(matrix, np.array([1.0, 0.0], dtype=np.float32))
        np.testing.assert_allclose(scores, [0.0, 1.0, 0.0], atol=1e-6)

    def test_dimension_mismatch_raises(self) -> None:
        matrix = np.ones((2, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="Dimension mismatch"):
            cosine_similarity_matrix(matrix, np.ones(3, dtype=np.float32))

    def test_empty_matrix_returns_empty_scores(self) -> None:
        scores = cosine_similarity_matrix(np.empty((0, 4), dtype=np.float32), np.ones(4))
        assert scores.shape == (0,)

    def test_top_k_ordering_and_threshold(self) -> None:
        scores = np.array([0.2, 0.9, 0.5, 0.9, 0.1], dtype=np.float32)
        top = top_k_indices(scores, k=3, threshold=0.3)
        assert [idx for idx, _ in top] == [1, 3, 2]
        assert top[0][1] == pytest.approx(0.9)
        assert top_k_indices(scores, k=2, threshold=0.95) == []
        assert top_k_indices(scores, k=0) == []
