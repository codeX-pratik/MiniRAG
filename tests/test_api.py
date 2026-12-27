"""Tests for Milestone 10: FastAPI endpoints and error handling."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.core.embeddings import DeterministicHashEmbedder
from backend.core.storage import SQLiteVectorStore
from backend.main import create_app
from tests.test_llm_citations import FakeLLM


def _make_client(tmp_path: Path, max_upload_mb: int = 20, reply: str = "Grounded answer [C1].") -> TestClient:
    settings = Settings(database_path=tmp_path / "api.db", max_upload_mb=max_upload_mb)
    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(dimension=64),
        llm_provider=FakeLLM(reply),
        store=SQLiteVectorStore(tmp_path / "api.db"),
    )
    return TestClient(app)


def test_health_endpoint_exposes_no_secrets(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["document_count"] == 0
    assert "gemini_api_key" not in body


def test_upload_list_chunks_chat_and_delete_flow(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    upload = client.post(
        "/api/documents/upload",
        files={"file": ("arch.txt", b"MiniRAG uses manual cosine similarity in NumPy.", "text/plain")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["id"]

    # Duplicate content returns 409
    dup = client.post(
        "/api/documents/upload",
        files={"file": ("arch_copy.txt", b"MiniRAG uses manual cosine similarity in NumPy.", "text/plain")},
    )
    assert dup.status_code == 409

    # List & inspect chunks
    docs = client.get("/api/documents")
    assert docs.status_code == 200
    assert len(docs.json()) == 1
    chunks = client.get(f"/api/documents/{doc_id}/chunks")
    assert chunks.status_code == 200
    assert len(chunks.json()) == 1

    # Chat returns grounded response with citation
    chat = client.post(
        "/api/chat",
        json={"query": "cosine similarity NumPy", "top_k": 3, "similarity_threshold": 0.1},
    )
    assert chat.status_code == 200
    chat_body = chat.json()
    assert chat_body["refused"] is False
    assert chat_body["citations"][0]["filename"] == "arch.txt"

    # Delete cascades
    deleted = client.delete(f"/api/documents/{doc_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404


def test_upload_error_status_codes(tmp_path: Path) -> None:
    client = _make_client(tmp_path, max_upload_mb=1)

    unsupported = client.post(
        "/api/documents/upload",
        files={"file": ("notes.docx", b"hello", "application/octet-stream")},
    )
    assert unsupported.status_code == 415

    empty = client.post(
        "/api/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty.status_code == 422

    spoofed = client.post(
        "/api/documents/upload",
        files={"file": ("fake.pdf", b"not a real pdf", "application/pdf")},
    )
    assert spoofed.status_code == 415

    too_big = client.post(
        "/api/documents/upload",
        files={"file": ("huge.txt", b"a" * (1024 * 1024 + 10), "text/plain")},
    )
    assert too_big.status_code == 413
