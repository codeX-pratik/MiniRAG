"""SQLite persistence for Evaluation Lab questions, runs, and per-question traces.

Shares MiniRAG's existing SQLite database file (no external DB required).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from backend.models import (
    EvalConfigSpec,
    EvalQuestion,
    EvalQuestionCreate,
    EvalQuestionResult,
    EvalQuestionStatus,
    EvalQuestionUpdate,
    EvalRunDetail,
    EvalRunSummary,
)

EVAL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS eval_questions (
    id                    TEXT PRIMARY KEY,
    question              TEXT NOT NULL,
    answerable            INTEGER NOT NULL DEFAULT 1,
    difficulty            TEXT NOT NULL DEFAULT 'medium',
    document_id           TEXT,
    expected_filename     TEXT,
    expected_pages_json   TEXT NOT NULL DEFAULT '[]',
    must_contain_any_json TEXT NOT NULL DEFAULT '[]',
    expected_answer       TEXT,
    source_chunk_id       TEXT,
    status                TEXT NOT NULL CHECK (status IN ('draft', 'approved')),
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    stage           TEXT NOT NULL CHECK (stage IN ('retrieval', 'end_to_end')),
    created_at      TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dim   INTEGER NOT NULL,
    config_json     TEXT NOT NULL,
    metrics_json    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_results (
    id          TEXT PRIMARY KEY,
    run_id      TEXT NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
    question_id TEXT NOT NULL,
    result_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_eval_questions_status ON eval_questions(status);
CREATE INDEX IF NOT EXISTS idx_eval_results_run_id ON eval_results(run_id);
"""


class EvalStore:
    """Thread-safe SQLite store for Evaluation Lab datasets and run history."""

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
        self._conn.executescript(EVAL_SCHEMA_SQL)
        self._migrate_workspace_columns()
        self._conn.commit()

    def _migrate_workspace_columns(self) -> None:
        """Add workspace_id column safely to legacy eval tables."""
        for table in ("eval_questions", "eval_runs"):
            cols = {
                row["name"]
                for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            if "workspace_id" not in cols:
                self._conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN workspace_id TEXT NOT NULL DEFAULT 'default'"
                )
            self._conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table}_workspace_id ON {table}(workspace_id)"
            )

    def _row_to_question(self, row: sqlite3.Row) -> EvalQuestion:
        return EvalQuestion(
            id=row["id"],
            question=row["question"],
            answerable=bool(row["answerable"]),
            difficulty=row["difficulty"],
            document_id=row["document_id"],
            expected_filename=row["expected_filename"],
            expected_pages=json.loads(row["expected_pages_json"]),
            must_contain_any=json.loads(row["must_contain_any_json"]),
            expected_answer=row["expected_answer"],
            source_chunk_id=row["source_chunk_id"],
            status=row["status"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def create_question(
        self,
        payload: EvalQuestionCreate,
        workspace_id: str = "default",
    ) -> EvalQuestion:
        """Insert a new evaluation question (draft or approved)."""
        now = datetime.now(timezone.utc).isoformat()
        qid = str(uuid.uuid4())
        expected_pages = sorted({p for p in payload.expected_pages if p >= 1})
        must_contain = [p.strip() for p in payload.must_contain_any if p.strip()]

        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO eval_questions (
                        id, workspace_id, question, answerable, difficulty, document_id,
                        expected_filename, expected_pages_json, must_contain_any_json,
                        expected_answer, source_chunk_id, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        qid,
                        workspace_id,
                        payload.question.strip(),
                        1 if payload.answerable else 0,
                        payload.difficulty if payload.answerable else "unanswerable",
                        payload.document_id,
                        payload.expected_filename,
                        json.dumps(expected_pages),
                        json.dumps(must_contain),
                        payload.expected_answer,
                        payload.source_chunk_id,
                        payload.status,
                        now,
                        now,
                    ),
                )
            row = self._conn.execute(
                "SELECT * FROM eval_questions WHERE id = ?", (qid,)
            ).fetchone()
            return self._row_to_question(row)

    def list_questions(
        self,
        status: EvalQuestionStatus | None = None,
        document_id: str | None = None,
        workspace_id: str = "default",
    ) -> list[EvalQuestion]:
        """List eval questions inside ``workspace_id``."""
        clauses: list[str] = ["workspace_id = ?"]
        params: list[str] = [workspace_id]
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if document_id is not None:
            clauses.append("document_id = ?")
            params.append(document_id)

        where = f"WHERE {' AND '.join(clauses)}"
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM eval_questions {where} ORDER BY created_at DESC",
                params,
            ).fetchall()
            return [self._row_to_question(row) for row in rows]

    def get_question(
        self,
        question_id: str,
        workspace_id: str | None = None,
    ) -> EvalQuestion | None:
        with self._lock:
            if workspace_id is not None:
                row = self._conn.execute(
                    "SELECT * FROM eval_questions WHERE id = ? AND workspace_id = ?",
                    (question_id, workspace_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM eval_questions WHERE id = ?", (question_id,)
                ).fetchone()
            return self._row_to_question(row) if row is not None else None

    def update_question(
        self,
        question_id: str,
        payload: EvalQuestionUpdate,
        workspace_id: str | None = None,
    ) -> EvalQuestion | None:
        """Update fields or approve/reject an existing evaluation question."""
        with self._lock:
            existing = self.get_question(question_id, workspace_id=workspace_id)
            if existing is None:
                return None

            updated_answerable = (
                payload.answerable if payload.answerable is not None else existing.answerable
            )
            updated_pages = (
                sorted({p for p in payload.expected_pages if p >= 1})
                if payload.expected_pages is not None
                else existing.expected_pages
            )
            updated_must_contain = (
                [p.strip() for p in payload.must_contain_any if p.strip()]
                if payload.must_contain_any is not None
                else existing.must_contain_any
            )
            updated_difficulty = (
                payload.difficulty
                if payload.difficulty is not None
                else (existing.difficulty if updated_answerable else "unanswerable")
            )
            now = datetime.now(timezone.utc).isoformat()

            with self._conn:
                self._conn.execute(
                    """
                    UPDATE eval_questions
                    SET question = ?, answerable = ?, difficulty = ?,
                        expected_filename = ?, expected_pages_json = ?,
                        must_contain_any_json = ?, expected_answer = ?,
                        status = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        (payload.question.strip() if payload.question is not None else existing.question),
                        1 if updated_answerable else 0,
                        updated_difficulty,
                        payload.expected_filename
                        if payload.expected_filename is not None
                        else existing.expected_filename,
                        json.dumps(updated_pages),
                        json.dumps(updated_must_contain),
                        payload.expected_answer
                        if payload.expected_answer is not None
                        else existing.expected_answer,
                        payload.status if payload.status is not None else existing.status,
                        now,
                        question_id,
                    ),
                )
            return self.get_question(question_id, workspace_id=workspace_id)

    def delete_question(
        self,
        question_id: str,
        workspace_id: str | None = None,
    ) -> bool:
        with self._lock:
            with self._conn:
                if workspace_id is not None:
                    cursor = self._conn.execute(
                        "DELETE FROM eval_questions WHERE id = ? AND workspace_id = ?",
                        (question_id, workspace_id),
                    )
                else:
                    cursor = self._conn.execute(
                        "DELETE FROM eval_questions WHERE id = ?", (question_id,)
                    )
            return cursor.rowcount > 0

    def save_run(self, detail: EvalRunDetail, workspace_id: str = "default") -> None:
        """Persist an evaluation run snapshot and all per-question results atomically."""
        metrics_payload = detail.model_dump(
            exclude={"id", "name", "stage", "created_at", "embedding_model", "embedding_dim", "config", "results"}
        )
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO eval_runs (
                        id, workspace_id, name, stage, created_at, embedding_model,
                        embedding_dim, config_json, metrics_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        detail.id,
                        workspace_id,
                        detail.name,
                        detail.stage,
                        detail.created_at.astimezone(timezone.utc).isoformat(),
                        detail.embedding_model,
                        detail.embedding_dim,
                        detail.config.model_dump_json(),
                        json.dumps(metrics_payload),
                    ),
                )
                rows = [
                    (str(uuid.uuid4()), detail.id, item.question_id, item.model_dump_json())
                    for item in detail.results
                ]
                if rows:
                    self._conn.executemany(
                        "INSERT INTO eval_results (id, run_id, question_id, result_json) VALUES (?, ?, ?, ?)",
                        rows,
                    )

    def _row_to_summary(self, row: sqlite3.Row) -> EvalRunSummary:
        metrics = json.loads(row["metrics_json"])
        config = EvalConfigSpec.model_validate_json(row["config_json"])
        return EvalRunSummary(
            id=row["id"],
            name=row["name"],
            stage=row["stage"],
            created_at=datetime.fromisoformat(row["created_at"]),
            embedding_model=row["embedding_model"],
            embedding_dim=int(row["embedding_dim"]),
            config=config,
            **metrics,
        )

    def list_runs(self, limit: int = 50, workspace_id: str = "default") -> list[EvalRunSummary]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM eval_runs WHERE workspace_id = ? ORDER BY created_at DESC LIMIT ?",
                (workspace_id, limit),
            ).fetchall()
            return [self._row_to_summary(row) for row in rows]

    def get_run(self, run_id: str, workspace_id: str | None = None) -> EvalRunDetail | None:
        with self._lock:
            if workspace_id is not None:
                row = self._conn.execute(
                    "SELECT * FROM eval_runs WHERE id = ? AND workspace_id = ?",
                    (run_id, workspace_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM eval_runs WHERE id = ?", (run_id,)
                ).fetchone()
            if row is None:
                return None
            summary = self._row_to_summary(row)
            result_rows = self._conn.execute(
                "SELECT result_json FROM eval_results WHERE run_id = ?",
                (run_id,),
            ).fetchall()
            results = [EvalQuestionResult.model_validate_json(r["result_json"]) for r in result_rows]
            return EvalRunDetail(**summary.model_dump(), results=results)

    def delete_run(self, run_id: str, workspace_id: str | None = None) -> bool:
        with self._lock:
            with self._conn:
                if workspace_id is not None:
                    cursor = self._conn.execute(
                        "DELETE FROM eval_runs WHERE id = ? AND workspace_id = ?",
                        (run_id, workspace_id),
                    )
                else:
                    cursor = self._conn.execute(
                        "DELETE FROM eval_runs WHERE id = ?", (run_id,)
                    )
            return cursor.rowcount > 0

    def delete_workspace_data(self, workspace_id: str) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "DELETE FROM eval_questions WHERE workspace_id = ?",
                    (workspace_id,),
                )
                self._conn.execute(
                    "DELETE FROM eval_runs WHERE workspace_id = ?",
                    (workspace_id,),
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
