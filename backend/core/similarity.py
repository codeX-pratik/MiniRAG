"""Manual cosine similarity and Top-K ranking implemented in pure NumPy."""

from __future__ import annotations

import numpy as np

EPSILON = 1e-12


def validate_vector(vec: np.ndarray, expected_dim: int | None = None) -> np.ndarray:
    """Validate a 1D numeric vector and return it as float32."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1D vector, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("Vector must not be empty.")
    if expected_dim is not None and arr.shape[0] != expected_dim:
        raise ValueError(f"Expected vector dimension {expected_dim}, got {arr.shape[0]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector contains NaN or Inf values.")
    return arr


def cosine_similarity_pair(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors manually."""
    vec_a = validate_vector(a)
    vec_b = validate_vector(b, expected_dim=vec_a.shape[0])

    norm_a = float(np.sqrt(np.dot(vec_a, vec_a)))
    norm_b = float(np.sqrt(np.dot(vec_b, vec_b)))
    if norm_a < EPSILON or norm_b < EPSILON:
        return 0.0

    score = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    return float(np.clip(score, -1.0, 1.0))


def cosine_similarity_matrix(matrix: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between every row in matrix (N, D) and query_vec (D,).

    Safely handles empty matrices, zero-norm rows, zero-norm queries, and
    unnormalized vectors without producing NaN or Inf.
    """
    query = validate_vector(query_vec)
    mat = np.asarray(matrix, dtype=np.float32)

    if mat.size == 0:
        return np.empty((0,), dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix, got shape {mat.shape}.")
    if mat.shape[1] != query.shape[0]:
        raise ValueError(
            f"Dimension mismatch: matrix has dim {mat.shape[1]}, query has dim {query.shape[0]}."
        )
    if not np.all(np.isfinite(mat)):
        raise ValueError("Embedding matrix contains NaN or Inf values.")

    query_norm = float(np.sqrt(np.dot(query, query)))
    if query_norm < EPSILON:
        return np.zeros((mat.shape[0],), dtype=np.float32)

    row_norms = np.linalg.norm(mat, axis=1)
    safe_row_norms = np.where(row_norms < EPSILON, 1.0, row_norms)
    dot_products = mat @ query
    scores = np.where(
        row_norms < EPSILON,
        0.0,
        dot_products / (safe_row_norms * query_norm),
    )
    return np.clip(scores, -1.0, 1.0).astype(np.float32)


def top_k_indices(
    scores: np.ndarray,
    k: int,
    threshold: float | None = None,
) -> list[tuple[int, float]]:
    """Return up to k (index, score) pairs sorted strictly descending by score.

    Deterministic tie-breaking preserves lower index first.
    """
    arr = np.asarray(scores, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D scores array, got shape {arr.shape}.")
    if k <= 0 or arr.size == 0:
        return []

    candidate_indices = (
        np.flatnonzero(arr >= threshold)
        if threshold is not None
        else np.arange(arr.size, dtype=np.int64)
    )
    if candidate_indices.size == 0:
        return []

    candidate_scores = arr[candidate_indices]
    order = np.argsort(-candidate_scores, kind="stable")
    selected = candidate_indices[order[:k]]
    return [(int(idx), float(arr[idx])) for idx in selected]
