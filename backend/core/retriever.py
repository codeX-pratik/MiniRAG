"""Retrieval engine supporting dense cosine, BM25, and hybrid RRF search."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from backend.core.bm25 import compute_bm25_scores, reciprocal_rank_fusion
from backend.core.embeddings import EmbeddingProvider
from backend.core.similarity import cosine_similarity_matrix, top_k_indices
from backend.core.storage import SQLiteVectorStore
from backend.logging_config import get_logger
from backend.models import Chunk, RetrievalMode, SearchResult

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievalOutput:
    """Retrieved results paired with separate embedding and search timings."""

    results: list[SearchResult]
    embedding_ms: float
    retrieval_ms: float


class Retriever:
    """Retrieves relevant chunks from SQLiteVectorStore without external frameworks."""

    def __init__(
        self,
        store: SQLiteVectorStore,
        embedder: EmbeddingProvider,
    ) -> None:
        self._store = store
        self._embedder = embedder

    def _dense_search(
        self,
        chunks: list[Chunk],
        matrix: np.ndarray,
        query_vec: np.ndarray,
        top_k: int,
        threshold: float,
    ) -> list[SearchResult]:
        scores = cosine_similarity_matrix(matrix, query_vec)
        hits = top_k_indices(scores, k=top_k, threshold=threshold)
        return [
            SearchResult(
                chunk=chunks[idx],
                score=round(score, 6),
                retrieval_mode="dense",
            )
            for idx, score in hits
        ]

    def _bm25_search(
        self,
        chunks: list[Chunk],
        query: str,
        top_k: int,
    ) -> list[SearchResult]:
        raw_scores = compute_bm25_scores([chunk.text for chunk in chunks], query)
        arr = np.asarray(raw_scores, dtype=np.float32)
        # Filter strictly positive BM25 scores so unrelated docs are not returned
        hits = top_k_indices(arr, k=top_k, threshold=1e-6)
        return [
            SearchResult(
                chunk=chunks[idx],
                score=round(score, 6),
                retrieval_mode="bm25",
            )
            for idx, score in hits
        ]

    def _hybrid_search(
        self,
        chunks: list[Chunk],
        matrix: np.ndarray,
        query: str,
        query_vec: np.ndarray,
        top_k: int,
        threshold: float,
        k_rrf: int = 60,
    ) -> list[SearchResult]:
        candidate_k = min(len(chunks), max(top_k * 3, 15))
        dense_scores = cosine_similarity_matrix(matrix, query_vec)
        dense_hits = top_k_indices(dense_scores, k=candidate_k, threshold=threshold)
        dense_ranking = [idx for idx, _ in dense_hits]

        bm25_scores = np.asarray(
            compute_bm25_scores([chunk.text for chunk in chunks], query),
            dtype=np.float32,
        )
        bm25_hits = top_k_indices(bm25_scores, k=candidate_k, threshold=1e-6)
        bm25_ranking = [idx for idx, _ in bm25_hits]

        if not dense_ranking and not bm25_ranking:
            return []

        fused = reciprocal_rank_fusion([dense_ranking, bm25_ranking], k_rrf=k_rrf)
        return [
            SearchResult(
                chunk=chunks[idx],
                score=round(rrf_score, 6),
                retrieval_mode="hybrid",
            )
            for idx, rrf_score in fused[:top_k]
        ]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        similarity_threshold: float = 0.30,
        document_ids: list[str] | None = None,
        retrieval_mode: RetrievalMode = "dense",
        workspace_id: str | None = None,
    ) -> RetrievalOutput:
        """Retrieve the most relevant chunks matching the query and filters."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            return RetrievalOutput(results=[], embedding_ms=0.0, retrieval_ms=0.0)

        needs_embeddings = retrieval_mode in ("dense", "hybrid")
        embedding_ms = 0.0
        query_vec: np.ndarray | None = None

        if needs_embeddings:
            t_emb = time.perf_counter()
            query_vec = self._embedder.embed_query(query)
            embedding_ms = (time.perf_counter() - t_emb) * 1000.0

        t_ret = time.perf_counter()
        chunks, matrix = self._store.load_search_snapshot(
            document_ids=document_ids,
            expected_model=self._embedder.model_name if needs_embeddings else None,
            expected_dim=self._embedder.dimension if needs_embeddings else None,
            workspace_id=workspace_id,
        )
        if not chunks:
            return RetrievalOutput(
                results=[],
                embedding_ms=round(embedding_ms, 3),
                retrieval_ms=round((time.perf_counter() - t_ret) * 1000.0, 3),
            )

        if retrieval_mode == "dense":
            assert query_vec is not None
            results = self._dense_search(
                chunks=chunks,
                matrix=matrix,
                query_vec=query_vec,
                top_k=top_k,
                threshold=similarity_threshold,
            )
        elif retrieval_mode == "bm25":
            results = self._bm25_search(chunks=chunks, query=query, top_k=top_k)
        elif retrieval_mode == "hybrid":
            assert query_vec is not None
            results = self._hybrid_search(
                chunks=chunks,
                matrix=matrix,
                query=query,
                query_vec=query_vec,
                top_k=top_k,
                threshold=similarity_threshold,
            )
        else:
            raise ValueError(f"Unsupported retrieval mode: {retrieval_mode}")

        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
        logger.info(
            "Retrieved mode=%s hits=%d top_score=%s emb_ms=%.2f ret_ms=%.2f",
            retrieval_mode,
            len(results),
            results[0].score if results else None,
            embedding_ms,
            retrieval_ms,
        )
        return RetrievalOutput(
            results=results,
            embedding_ms=round(embedding_ms, 3),
            retrieval_ms=round(retrieval_ms, 3),
        )
