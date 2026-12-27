"""SQLite metadata and float32 BLOB vector persistence with matrix caching."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backend.core.embeddings import l2_normalize
from backend.exceptions import DuplicateDocumentError, EmbeddingModelMismatchError
from backend.logging_config import get_logger
from backend.models import Chunk, DocumentRecord

logger = get_logger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS workspaces (
    id          TEXT PRIMARY KEY,
    token_hash  TEXT NOT NULL UNIQUE,
    created_at  TEXT NOT NULL,
    last_seen   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id              TEXT PRIMARY KEY,
    workspace_id    TEXT NOT NULL DEFAULT 'default',
    filename        TEXT NOT NULL,
    file_type       TEXT NOT NULL CHECK (file_type IN ('pdf', 'txt')),
    file_size_bytes INTEGER NOT NULL,
    sha256          TEXT NOT NULL,
    page_count      INTEGER NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
    error_message   TEXT,
    embedding_model TEXT,
    storage_relpath TEXT,
    created_at      TEXT NOT NULL,
    UNIQUE(workspace_id, sha256)
);

CREATE TABLE IF NOT EXISTS chunks (
    id               TEXT PRIMARY KEY,
    document_id      TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index      INTEGER NOT NULL,
    text             TEXT NOT NULL,
    word_count       INTEGER NOT NULL,
    token_estimate   INTEGER NOT NULL,
    page_start       INTEGER NOT NULL,
    page_end         INTEGER NOT NULL,
    char_start       INTEGER NOT NULL,
    char_end         INTEGER NOT NULL,
    chunk_hash       TEXT NOT NULL,
    chunking_config  TEXT NOT NULL,
    embedding_model  TEXT NOT NULL,
    embedding_dim    INTEGER NOT NULL,
    embedding_blob   BLOB NOT NULL,
    UNIQUE(document_id, chunk_hash, chunking_config)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_model ON chunks(embedding_model);
"""


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class _MatrixCache:
    chunks: list[Chunk]
    workspace_ids: list[str]
    matrix: np.ndarray
    embedding_model: str | None
    embedding_dim: int | None


class SQLiteVectorStore:
    """Thread-safe SQLite store keeping metadata and float32 vectors atomically."""

    def __init__(self, database_path: Path) -> None:
        self._db_path = Path(database_path)
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        self._conn.execute("PRAGMA foreign_keys = ON;")
        if str(self._db_path) != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.executescript(SCHEMA_SQL)
        self._migrate_documents_table()
        self._ensure_default_workspace()
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_documents_workspace_id ON documents(workspace_id)"
        )
        self._conn.commit()
        self._cache: _MatrixCache | None = None

    def _migrate_documents_table(self) -> None:
        """Upgrade legacy single-tenant documents tables safely without data loss."""
        cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        if "workspace_id" in cols and "storage_relpath" in cols:
            return

        logger.info("Migrating documents table for workspace isolation & upload paths...")
        self._conn.execute("PRAGMA foreign_keys = OFF;")
        try:
            with self._conn:
                self._conn.execute(
                    """
                    CREATE TABLE documents_new (
                        id              TEXT PRIMARY KEY,
                        workspace_id    TEXT NOT NULL DEFAULT 'default',
                        filename        TEXT NOT NULL,
                        file_type       TEXT NOT NULL CHECK (file_type IN ('pdf', 'txt')),
                        file_size_bytes INTEGER NOT NULL,
                        sha256          TEXT NOT NULL,
                        page_count      INTEGER NOT NULL,
                        status          TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
                        error_message   TEXT,
                        embedding_model TEXT,
                        storage_relpath TEXT,
                        created_at      TEXT NOT NULL,
                        UNIQUE(workspace_id, sha256)
                    )
                    """
                )
                ws_expr = "workspace_id" if "workspace_id" in cols else "'default'"
                rel_expr = "storage_relpath" if "storage_relpath" in cols else "NULL"
                self._conn.execute(
                    f"""
                    INSERT INTO documents_new (
                        id, workspace_id, filename, file_type, file_size_bytes,
                        sha256, page_count, status, error_message,
                        embedding_model, storage_relpath, created_at
                    )
                    SELECT
                        id, {ws_expr}, filename, file_type, file_size_bytes,
                        sha256, page_count, status, error_message,
                        embedding_model, {rel_expr}, created_at
                    FROM documents
                    """
                )
                self._conn.execute("DROP TABLE documents")
                self._conn.execute("ALTER TABLE documents_new RENAME TO documents")
        finally:
            self._conn.execute("PRAGMA foreign_keys = ON;")

    def _ensure_default_workspace(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO workspaces (id, token_hash, created_at, last_seen)
                VALUES ('default', ?, ?, ?)
                """,
                (_hash_token("local-default-workspace-internal-non-public"), now, now),
            )

    def create_workspace(self) -> tuple[str, str]:
        """Create an isolated anonymous workspace returning (workspace_id, raw_token)."""
        workspace_id = str(uuid.uuid4())
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_token(raw_token)
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO workspaces (id, token_hash, created_at, last_seen)
                    VALUES (?, ?, ?, ?)
                    """,
                    (workspace_id, token_hash, now, now),
                )
        return workspace_id, raw_token

    def resolve_workspace_by_token(self, raw_token: str) -> str | None:
        """Resolve a raw capability token to its workspace_id via SHA-256 lookup."""
        if not raw_token or len(raw_token) < 16:
            return None
        candidate_hash = _hash_token(raw_token.strip())
        with self._lock:
            row = self._conn.execute(
                "SELECT id, token_hash FROM workspaces WHERE token_hash = ? AND id != 'default'",
                (candidate_hash,),
            ).fetchone()
            if row is None or not hmac.compare_digest(row["token_hash"], candidate_hash):
                return None
            now = datetime.now(timezone.utc).isoformat()
            with self._conn:
                self._conn.execute(
                    "UPDATE workspaces SET last_seen = ? WHERE id = ?",
                    (now, row["id"]),
                )
            return str(row["id"])

    def delete_workspace(self, workspace_id: str) -> list[str]:
        """Delete a workspace and all its documents/chunks, returning storage paths to remove."""
        with self._lock:
            relpaths = [
                row["storage_relpath"]
                for row in self._conn.execute(
                    "SELECT storage_relpath FROM documents WHERE workspace_id = ? AND storage_relpath IS NOT NULL",
                    (workspace_id,),
                ).fetchall()
            ]
            with self._conn:
                self._conn.execute("DELETE FROM documents WHERE workspace_id = ?", (workspace_id,))
                if workspace_id != "default":
                    self._conn.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))
            self._invalidate_cache()
            return relpaths

    def ping(self) -> bool:
        """Verify SQLite connection responds cleanly."""
        with self._lock:
            row = self._conn.execute("SELECT 1").fetchone()
            return row is not None and row[0] == 1

    @property
    def database_path(self) -> Path:
        return self._db_path

    def _invalidate_cache(self) -> None:
        self._cache = None

    def insert_document_with_chunks(
        self,
        record: DocumentRecord,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embedding_model: str,
        workspace_id: str = "default",
        storage_relpath: str | None = None,
    ) -> None:
        """Persist a document, its chunks, and normalized float32 vectors atomically."""
        mat = np.asarray(embeddings, dtype=np.float32)
        if chunks:
            if mat.ndim != 2 or mat.shape[0] != len(chunks):
                raise ValueError(
                    f"Embedding row count ({mat.shape[0] if mat.ndim == 2 else 'invalid'}) "
                    f"must match chunk count ({len(chunks)})."
                )
            mat = l2_normalize(mat)
            embedding_dim = int(mat.shape[1])
        else:
            embedding_dim = 0

        with self._lock:
            if chunks:
                existing_model_row = self._conn.execute(
                    "SELECT embedding_model, embedding_dim FROM chunks LIMIT 1"
                ).fetchone()
                if existing_model_row is not None:
                    existing_model = existing_model_row["embedding_model"]
                    existing_dim = int(existing_model_row["embedding_dim"])
                    if existing_model != embedding_model or existing_dim != embedding_dim:
                        raise EmbeddingModelMismatchError(
                            f"Cannot mix embedding model '{embedding_model}' ({embedding_dim}d) "
                            f"with existing index model '{existing_model}' ({existing_dim}d)."
                        )

            try:
                with self._conn:
                    self._conn.execute(
                        """
                        INSERT INTO documents (
                            id, workspace_id, filename, file_type, file_size_bytes, sha256,
                            page_count, status, error_message, embedding_model,
                            storage_relpath, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.id,
                            workspace_id,
                            record.filename,
                            record.file_type,
                            record.file_size_bytes,
                            record.sha256,
                            record.page_count,
                            record.status,
                            record.error_message,
                            embedding_model if chunks else record.embedding_model,
                            storage_relpath,
                            record.created_at.astimezone(timezone.utc).isoformat(),
                        ),
                    )
                    if chunks:
                        rows = [
                            (
                                chunk.id,
                                chunk.document_id,
                                chunk.chunk_index,
                                chunk.text,
                                chunk.word_count,
                                chunk.token_estimate,
                                chunk.page_start,
                                chunk.page_end,
                                chunk.char_start,
                                chunk.char_end,
                                chunk.chunk_hash,
                                chunk.chunking_config,
                                embedding_model,
                                embedding_dim,
                                mat[i].astype(np.float32).tobytes(),
                            )
                            for i, chunk in enumerate(chunks)
                        ]
                        self._conn.executemany(
                            """
                            INSERT INTO chunks (
                                id, document_id, chunk_index, text, word_count,
                                token_estimate, page_start, page_end, char_start,
                                char_end, chunk_hash, chunking_config,
                                embedding_model, embedding_dim, embedding_blob
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            rows,
                        )
            except sqlite3.IntegrityError as exc:
                if "sha256" in str(exc).lower() or "documents.sha256" in str(exc).lower():
                    raise DuplicateDocumentError(
                        f"A document with identical content (sha256={record.sha256[:12]}) already exists."
                    ) from exc
                raise

            self._invalidate_cache()
            logger.info(
                "Stored document id=%s filename=%s chunks=%d model=%s",
                record.id,
                record.filename,
                len(chunks),
                embedding_model,
            )

    def _row_to_document(self, row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=row["id"],
            filename=row["filename"],
            file_type=row["file_type"],
            file_size_bytes=int(row["file_size_bytes"]),
            sha256=row["sha256"],
            page_count=int(row["page_count"]),
            chunk_count=int(row["chunk_count"]),
            status=row["status"],
            error_message=row["error_message"],
            embedding_model=row["embedding_model"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def list_documents(self, workspace_id: str = "default") -> list[DocumentRecord]:
        """List documents inside ``workspace_id`` newest-first with aggregated chunk counts."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT d.*, COUNT(c.id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                WHERE d.workspace_id = ?
                GROUP BY d.id
                ORDER BY d.created_at DESC
                """,
                (workspace_id,),
            ).fetchall()
            return [self._row_to_document(row) for row in rows]

    def get_document(
        self,
        document_id: str,
        workspace_id: str | None = None,
    ) -> DocumentRecord | None:
        """Fetch a single document record by ID (optionally scoped to workspace)."""
        with self._lock:
            if workspace_id is not None:
                row = self._conn.execute(
                    """
                    SELECT d.*, COUNT(c.id) AS chunk_count
                    FROM documents d
                    LEFT JOIN chunks c ON c.document_id = d.id
                    WHERE d.id = ? AND d.workspace_id = ?
                    GROUP BY d.id
                    """,
                    (document_id, workspace_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT d.*, COUNT(c.id) AS chunk_count
                    FROM documents d
                    LEFT JOIN chunks c ON c.document_id = d.id
                    WHERE d.id = ?
                    GROUP BY d.id
                    """,
                    (document_id,),
                ).fetchone()
            return self._row_to_document(row) if row is not None else None

    def get_document_by_sha256(
        self,
        sha256: str,
        workspace_id: str = "default",
    ) -> DocumentRecord | None:
        """Fetch a document matching a SHA-256 content hash inside ``workspace_id``."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT d.*, COUNT(c.id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                WHERE d.sha256 = ? AND d.workspace_id = ?
                GROUP BY d.id
                """,
                (sha256, workspace_id),
            ).fetchone()
            return self._row_to_document(row) if row is not None else None

    def get_document_storage_relpath(
        self,
        document_id: str,
        workspace_id: str | None = None,
    ) -> str | None:
        """Return server-side storage relative path for an owned document."""
        with self._lock:
            if workspace_id is not None:
                row = self._conn.execute(
                    "SELECT storage_relpath FROM documents WHERE id = ? AND workspace_id = ?",
                    (document_id, workspace_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT storage_relpath FROM documents WHERE id = ?",
                    (document_id,),
                ).fetchone()
            return str(row["storage_relpath"]) if row is not None and row["storage_relpath"] else None

    def get_document_chunks(
        self,
        document_id: str,
        limit: int = 100,
        offset: int = 0,
        workspace_id: str | None = None,
    ) -> list[Chunk]:
        """Return ordered chunks for a document (useful for UI inspection)."""
        with self._lock:
            if workspace_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT c.*, d.filename
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.document_id = ? AND d.workspace_id = ?
                    ORDER BY c.chunk_index ASC
                    LIMIT ? OFFSET ?
                    """,
                    (document_id, workspace_id, limit, offset),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT c.*, d.filename
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.document_id = ?
                    ORDER BY c.chunk_index ASC
                    LIMIT ? OFFSET ?
                    """,
                    (document_id, limit, offset),
                ).fetchall()
            return [self._row_to_chunk(row) for row in rows]

    def delete_document(
        self,
        document_id: str,
        workspace_id: str | None = None,
    ) -> bool:
        """Delete a document and cascade-delete all its chunks and vectors."""
        with self._lock:
            with self._conn:
                if workspace_id is not None:
                    cursor = self._conn.execute(
                        "DELETE FROM documents WHERE id = ? AND workspace_id = ?",
                        (document_id, workspace_id),
                    )
                else:
                    cursor = self._conn.execute(
                        "DELETE FROM documents WHERE id = ?",
                        (document_id,),
                    )
            deleted = cursor.rowcount > 0
            if deleted:
                self._invalidate_cache()
                logger.info("Deleted document id=%s (chunks cascaded)", document_id)
            return deleted

    def _row_to_chunk(self, row: sqlite3.Row) -> Chunk:
        return Chunk(
            id=row["id"],
            document_id=row["document_id"],
            filename=row["filename"],
            chunk_index=int(row["chunk_index"]),
            text=row["text"],
            word_count=int(row["word_count"]),
            token_estimate=int(row["token_estimate"]),
            page_start=int(row["page_start"]),
            page_end=int(row["page_end"]),
            char_start=int(row["char_start"]),
            char_end=int(row["char_end"]),
            chunk_hash=row["chunk_hash"],
            chunking_config=row["chunking_config"],
        )

    def _ensure_cache(self) -> _MatrixCache:
        if self._cache is not None:
            return self._cache

        rows = self._conn.execute(
            """
            SELECT c.*, d.filename, d.workspace_id
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY d.created_at ASC, c.chunk_index ASC
            """
        ).fetchall()

        if not rows:
            self._cache = _MatrixCache(
                chunks=[],
                workspace_ids=[],
                matrix=np.empty((0, 0), dtype=np.float32),
                embedding_model=None,
                embedding_dim=None,
            )
            return self._cache

        first_model = rows[0]["embedding_model"]
        first_dim = int(rows[0]["embedding_dim"])
        chunks: list[Chunk] = []
        workspace_ids: list[str] = []
        vectors: list[np.ndarray] = []

        for row in rows:
            if row["embedding_model"] != first_model or int(row["embedding_dim"]) != first_dim:
                raise EmbeddingModelMismatchError(
                    "Stored chunks contain mixed embedding models/dimensions; re-index required."
                )
            vec = np.frombuffer(row["embedding_blob"], dtype=np.float32)
            if vec.shape[0] != first_dim:
                raise ValueError(
                    f"Corrupt embedding blob for chunk {row['id']}: "
                    f"expected {first_dim} floats, got {vec.shape[0]}."
                )
            chunks.append(self._row_to_chunk(row))
            workspace_ids.append(str(row["workspace_id"]))
            vectors.append(vec.copy())

        matrix = l2_normalize(np.vstack(vectors).astype(np.float32))
        self._cache = _MatrixCache(
            chunks=chunks,
            workspace_ids=workspace_ids,
            matrix=matrix,
            embedding_model=first_model,
            embedding_dim=first_dim,
        )
        return self._cache

    def load_search_snapshot(
        self,
        document_ids: list[str] | None = None,
        expected_model: str | None = None,
        expected_dim: int | None = None,
        workspace_id: str | None = None,
    ) -> tuple[list[Chunk], np.ndarray]:
        """Return aligned chunks and normalized embedding matrix for retrieval.

        Filters by ``workspace_id`` and ``document_ids`` when provided, and enforces
        embedding model compatibility when ``expected_model`` or ``expected_dim`` is supplied.
        """
        with self._lock:
            cache = self._ensure_cache()
            if not cache.chunks:
                return [], np.empty((0, 0), dtype=np.float32)

            if expected_model is not None and cache.embedding_model != expected_model:
                raise EmbeddingModelMismatchError(
                    f"Query model '{expected_model}' does not match indexed model "
                    f"'{cache.embedding_model}'."
                )
            if expected_dim is not None and cache.embedding_dim != expected_dim:
                raise EmbeddingModelMismatchError(
                    f"Query dimension {expected_dim} does not match indexed dimension "
                    f"{cache.embedding_dim}."
                )

            if document_ids is None and workspace_id is None:
                return list(cache.chunks), cache.matrix

            allowed: set[str] | None = set(document_ids) if document_ids is not None else None
            if allowed is not None and not allowed:
                return [], np.empty((0, cache.matrix.shape[1]), dtype=np.float32)

            selected_idx = [
                i
                for i, chunk in enumerate(cache.chunks)
                if (workspace_id is None or cache.workspace_ids[i] == workspace_id)
                and (allowed is None or chunk.document_id in allowed)
            ]
            if not selected_idx:
                return [], np.empty((0, cache.matrix.shape[1]), dtype=np.float32)

            filtered_chunks = [cache.chunks[i] for i in selected_idx]
            filtered_matrix = cache.matrix[selected_idx]
            return filtered_chunks, filtered_matrix

    def counts(self, workspace_id: str | None = None) -> tuple[int, int]:
        """Return (document_count, chunk_count), optionally scoped to ``workspace_id``."""
        with self._lock:
            if workspace_id is None:
                doc_count = int(self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
                chunk_count = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            else:
                doc_count = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM documents WHERE workspace_id = ?",
                        (workspace_id,),
                    ).fetchone()[0]
                )
                chunk_count = int(
                    self._conn.execute(
                        """
                        SELECT COUNT(c.id)
                        FROM chunks c
                        JOIN documents d ON d.id = c.document_id
                        WHERE d.workspace_id = ?
                        """,
                        (workspace_id,),
                    ).fetchone()[0]
                )
            return doc_count, chunk_count

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
