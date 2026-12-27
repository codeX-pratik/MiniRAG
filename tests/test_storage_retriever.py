"""Tests for Milestones 5 & 6: SQLite vector store, BM25, and Retriever."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.core.bm25 import compute_bm25_scores, reciprocal_rank_fusion
from backend.core.chunker import chunk_pages
from backend.core.embeddings import DeterministicHashEmbedder
from backend.core.retriever import Retriever
from backend.core.storage import SQLiteVectorStore
from backend.exceptions import DuplicateDocumentError, EmbeddingModelMismatchError
from backend.models import DocumentRecord, ExtractedPage


def _seed_doc(
    store: SQLiteVectorStore,
    embedder: DeterministicHashEmbedder,
    doc_id: str,
    filename: str,
    text: str,
    sha256: str,
) -> DocumentRecord:
    pages = [ExtractedPage(page_number=1, text=text)]
    chunks = chunk_pages(doc_id, filename, pages, chunk_size_words=40, overlap_words=5)
    vecs = embedder.embed_texts([c.text for c in chunks])
    record = DocumentRecord(
        id=doc_id,
        filename=filename,
        file_type="txt",
        file_size_bytes=max(1, len(text.encode("utf-8"))),
        sha256=sha256,
        page_count=1,
        chunk_count=len(chunks),
        status="ready",
        embedding_model=embedder.model_name,
    )
    store.insert_document_with_chunks(record, chunks, vecs, embedder.model_name)
    return record


class TestSQLiteVectorStore:
    """Persistence, filtering, model guard, and cascade delete tests."""

    def test_empty_store_returns_empty_snapshot(self, tmp_path: Path) -> None:
        store = SQLiteVectorStore(tmp_path / "empty.db")
        chunks, matrix = store.load_search_snapshot()
        assert chunks == []
        assert matrix.shape == (0, 0)
        assert store.counts() == (0, 0)
        store.close()

    def test_persist_filter_and_cascade_delete(self, tmp_path: Path) -> None:
        db = tmp_path / "minirag.db"
        embedder = DeterministicHashEmbedder(dimension=64)
        store = SQLiteVectorStore(db)
        _seed_doc(store, embedder, "d1", "cats.txt", "Cats love sleeping in warm sunlight.", "a" * 64)
        _seed_doc(store, embedder, "d2", "dogs.txt", "Dogs enjoy running across green parks.", "b" * 64)

        assert store.counts() == (2, 2)
        filtered_chunks, filtered_mat = store.load_search_snapshot(document_ids=["d2"])
        assert len(filtered_chunks) == 1
        assert filtered_chunks[0].document_id == "d2"
        assert filtered_mat.shape == (1, 64)

        # Duplicate SHA-256 rejected
        with pytest.raises(DuplicateDocumentError):
            _seed_doc(store, embedder, "d3", "dup.txt", "Different text", "a" * 64)

        # Re-open from disk to prove persistence
        store.close()
        reopened = SQLiteVectorStore(db)
        assert reopened.counts() == (2, 2)
        assert reopened.delete_document("d1") is True
        assert reopened.counts() == (1, 1)
        assert reopened.delete_document("missing") is False
        reopened.close()

    def test_rejects_mismatched_embedding_model(self) -> None:
        store = SQLiteVectorStore(Path(":memory:"))
        e1 = DeterministicHashEmbedder(dimension=64, model_name="model-a")
        e2 = DeterministicHashEmbedder(dimension=64, model_name="model-b")
        _seed_doc(store, e1, "d1", "a.txt", "Sample text for model A.", "c" * 64)

        with pytest.raises(EmbeddingModelMismatchError):
            store.load_search_snapshot(expected_model="model-b", expected_dim=64)

        chunks = chunk_pages("d2", "b.txt", [ExtractedPage(page_number=1, text="Model B text")])
        with pytest.raises(EmbeddingModelMismatchError):
            store.insert_document_with_chunks(
                DocumentRecord(
                    id="d2",
                    filename="b.txt",
                    file_type="txt",
                    file_size_bytes=12,
                    sha256="d" * 64,
                    page_count=1,
                    status="ready",
                ),
                chunks,
                e2.embed_texts([c.text for c in chunks]),
                e2.model_name,
            )
        store.close()


class TestBM25AndRetriever:
    """BM25, RRF, dense, hybrid, and document-filtered retrieval tests."""

    def test_bm25_prefers_exact_error_code(self) -> None:
        docs = [
            "General networking overview without identifiers.",
            "Upload failed with error code ERR-409-SHA256 due to duplicate hash.",
            "Another paragraph discussing deployment limits.",
        ]
        scores = compute_bm25_scores(docs, "ERR-409-SHA256")
        assert scores[1] > scores[0]
        assert scores[1] > scores[2]

    def test_rrf_boosts_item_present_in_both_rankings(self) -> None:
        fused = reciprocal_rank_fusion([[2, 0, 1], [1, 2, 3]], k_rrf=60)
        assert fused[0][0] == 2  # Rank 1 + Rank 2 beats Rank 1 only or Rank 3 + Rank 1

    def test_retriever_supports_dense_bm25_hybrid_and_filtering(self) -> None:
        store = SQLiteVectorStore(Path(":memory:"))
        embedder = DeterministicHashEmbedder(dimension=128)
        _seed_doc(
            store,
            embedder,
            "d1",
            "rag.txt",
            "Cosine similarity computes dot product over L2 normalized vectors.",
            "1" * 64,
        )
        _seed_doc(
            store,
            embedder,
            "d2",
            "ops.txt",
            "Error ERR-409-SHA256 indicates a duplicate document upload hash.",
            "2" * 64,
        )
        retriever = Retriever(store=store, embedder=embedder)

        dense = retriever.retrieve("cosine similarity dot product", top_k=2, similarity_threshold=0.1, retrieval_mode="dense")
        assert dense.results
        assert dense.results[0].chunk.filename == "rag.txt"

        bm25 = retriever.retrieve("ERR-409-SHA256", top_k=2, retrieval_mode="bm25")
        assert bm25.results
        assert bm25.results[0].chunk.filename == "ops.txt"

        hybrid = retriever.retrieve("ERR-409-SHA256 duplicate", top_k=2, similarity_threshold=0.1, retrieval_mode="hybrid")
        assert hybrid.results
        assert hybrid.results[0].chunk.filename == "ops.txt"

        filtered = retriever.retrieve("ERR-409-SHA256", top_k=2, document_ids=["d1"], retrieval_mode="bm25")
        assert filtered.results == []

        empty_threshold = retriever.retrieve("quantum banana volcano", top_k=2, similarity_threshold=0.95, retrieval_mode="dense")
        assert empty_threshold.results == []
        store.close()
