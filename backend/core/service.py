"""High-level orchestration service connecting ingestion, retrieval, and QA."""

from __future__ import annotations

from pathlib import Path
import time
import uuid

from backend.config import Settings
from backend.core.chunker import chunk_pages
from backend.core.citations import is_refusal_answer, validate_citations
from backend.core.document_processor import compute_sha256, process_document_bytes
from backend.core.embeddings import EmbeddingProvider
from backend.core.llm_provider import LLMProvider
from backend.core.prompt_builder import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    build_prompts,
)
from backend.core.retriever import Retriever
from backend.core.storage import SQLiteVectorStore
from backend.core.text_cleaner import clean_pages
from backend.exceptions import DuplicateDocumentError, WorkspaceQuotaError
from backend.logging_config import get_logger
from backend.models import (
    ChatRequest,
    ChatResponse,
    Chunk,
    DocumentRecord,
    LatencyBreakdown,
)

logger = get_logger(__name__)


class MiniRAGService:
    """Orchestrates manual document ingestion and single-turn grounded QA."""

    def __init__(
        self,
        settings: Settings,
        store: SQLiteVectorStore,
        embedder: EmbeddingProvider,
        llm_provider: LLMProvider,
    ) -> None:
        self._settings = settings
        self._store = store
        self._embedder = embedder
        self._llm = llm_provider
        self._retriever = Retriever(store=store, embedder=embedder)

    @property
    def store(self) -> SQLiteVectorStore:
        return self._store

    @property
    def embedder(self) -> EmbeddingProvider:
        return self._embedder

    @property
    def llm_provider(self) -> LLMProvider:
        return self._llm

    def _persist_upload_file(
        self,
        workspace_id: str,
        doc_id: str,
        file_type: str,
        data: bytes,
    ) -> str | None:
        """Persist raw uploaded bytes under server-generated path inside upload_dir."""
        if str(self._store.database_path) == ":memory:":
            return None
        safe_ws = "".join(ch for ch in workspace_id if ch.isalnum() or ch in "-_")
        relpath = f"{safe_ws}/{doc_id}.{file_type}"
        base = self._settings.upload_dir.resolve()
        target = (base / relpath).resolve()
        if base not in target.parents:
            raise ValueError("Resolved upload path escapes configured upload directory.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return relpath

    def _remove_upload_file(self, relpath: str | None) -> None:
        if not relpath:
            return
        try:
            base = self._settings.upload_dir.resolve()
            target = (base / relpath).resolve()
            if base in target.parents and target.exists():
                target.unlink()
        except OSError as exc:
            logger.warning("Failed to remove stored upload file %s: %s", relpath, exc)

    def get_document_file_path(
        self,
        document_id: str,
        workspace_id: str = "default",
    ) -> tuple[Path, str, str] | None:
        """Return (resolved_path, filename, file_type) for an owned stored document."""
        record = self._store.get_document(document_id, workspace_id=workspace_id)
        if record is None:
            return None
        relpath = self._store.get_document_storage_relpath(document_id, workspace_id=workspace_id)
        if not relpath:
            return None
        base = self._settings.upload_dir.resolve()
        target = (base / relpath).resolve()
        if base not in target.parents or not target.is_file():
            return None
        return target, record.filename, record.file_type

    def ingest_bytes(
        self,
        data: bytes,
        filename: str,
        chunk_size_words: int | None = None,
        chunk_overlap_words: int | None = None,
        workspace_id: str = "default",
    ) -> DocumentRecord:
        """Validate, extract, clean, chunk, embed, and persist a document."""
        if not data:
            process_document_bytes(
                data,
                filename,
                max_bytes=self._settings.max_upload_bytes,
                max_pdf_pages=self._settings.max_pdf_pages,
            )

        existing_docs, _ = self._store.counts(workspace_id=workspace_id)
        if existing_docs >= self._settings.max_documents_per_workspace:
            raise WorkspaceQuotaError(
                f"Workspace document limit reached ({self._settings.max_documents_per_workspace} documents). "
                "Delete an existing document before uploading another."
            )

        sha256 = compute_sha256(data)
        existing = self._store.get_document_by_sha256(sha256, workspace_id=workspace_id)
        if existing is not None:
            raise DuplicateDocumentError(
                f"Document '{existing.filename}' with identical content is already indexed "
                f"(id={existing.id})."
            )

        extracted = process_document_bytes(
            data=data,
            raw_filename=filename,
            max_bytes=self._settings.max_upload_bytes,
            max_pdf_pages=self._settings.max_pdf_pages,
        )
        cleaned = clean_pages(extracted.pages)

        doc_id = str(uuid.uuid4())
        chunks = chunk_pages(
            document_id=doc_id,
            filename=extracted.filename,
            pages=cleaned,
            chunk_size_words=chunk_size_words or self._settings.chunk_size_words,
            overlap_words=(
                chunk_overlap_words
                if chunk_overlap_words is not None
                else self._settings.chunk_overlap_words
            ),
        )
        embeddings = self._embedder.embed_texts([chunk.text for chunk in chunks])

        storage_relpath = self._persist_upload_file(
            workspace_id=workspace_id,
            doc_id=doc_id,
            file_type=extracted.file_type,
            data=data,
        )

        record = DocumentRecord(
            id=doc_id,
            filename=extracted.filename,
            file_type=extracted.file_type,
            file_size_bytes=extracted.file_size_bytes,
            sha256=extracted.sha256,
            page_count=extracted.page_count,
            chunk_count=len(chunks),
            status="ready",
            embedding_model=self._embedder.model_name,
        )
        try:
            self._store.insert_document_with_chunks(
                record=record,
                chunks=chunks,
                embeddings=embeddings,
                embedding_model=self._embedder.model_name,
                workspace_id=workspace_id,
                storage_relpath=storage_relpath,
            )
        except Exception:
            self._remove_upload_file(storage_relpath)
            raise
        return self._store.get_document(doc_id, workspace_id=workspace_id) or record

    def list_documents(self, workspace_id: str = "default") -> list[DocumentRecord]:
        return self._store.list_documents(workspace_id=workspace_id)

    def get_document(
        self,
        document_id: str,
        workspace_id: str = "default",
    ) -> DocumentRecord | None:
        return self._store.get_document(document_id, workspace_id=workspace_id)

    def get_document_chunks(
        self,
        document_id: str,
        limit: int = 100,
        offset: int = 0,
        workspace_id: str = "default",
    ) -> list[Chunk]:
        return self._store.get_document_chunks(
            document_id,
            limit=limit,
            offset=offset,
            workspace_id=workspace_id,
        )

    def delete_document(self, document_id: str, workspace_id: str = "default") -> bool:
        relpath = self._store.get_document_storage_relpath(
            document_id,
            workspace_id=workspace_id,
        )
        deleted = self._store.delete_document(document_id, workspace_id=workspace_id)
        if deleted:
            self._remove_upload_file(relpath)
        return deleted

    def delete_workspace(self, workspace_id: str) -> None:
        relpaths = self._store.delete_workspace(workspace_id)
        for relpath in relpaths:
            self._remove_upload_file(relpath)

    def answer_question(
        self,
        request: ChatRequest,
        workspace_id: str = "default",
    ) -> ChatResponse:
        """Run retrieval, threshold short-circuiting, generation, and citation validation."""
        t_start = time.perf_counter()
        doc_count, chunk_count = self._store.counts(workspace_id=workspace_id)

        if doc_count == 0 or chunk_count == 0:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return ChatResponse(
                answer="No documents are indexed yet. Please upload a PDF or TXT file first.",
                refused=True,
                refusal_reason="empty_collection",
                latency_ms=LatencyBreakdown(total_ms=round(total_ms, 3)),
            )

        retrieval = self._retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            document_ids=request.document_ids,
            retrieval_mode=request.retrieval_mode,
            workspace_id=workspace_id,
        )

        # Short-circuit: refuse without calling the LLM if no relevant chunks pass threshold
        if not retrieval.results:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return ChatResponse(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                refused=True,
                refusal_reason="below_similarity_threshold",
                retrieved_chunks=[],
                latency_ms=LatencyBreakdown(
                    embedding_ms=retrieval.embedding_ms,
                    retrieval_ms=retrieval.retrieval_ms,
                    total_ms=round(total_ms, 3),
                ),
            )

        system_prompt, user_prompt, labeled_results = build_prompts(
            query=request.query,
            results=retrieval.results,
        )

        t_gen = time.perf_counter()
        raw_answer = self._llm.generate(system_prompt=system_prompt, user_prompt=user_prompt)
        generation_ms = (time.perf_counter() - t_gen) * 1000.0

        valid_citations, invalid_labels = validate_citations(raw_answer, labeled_results)
        if invalid_labels:
            logger.warning(
                "LLM produced invalid citation label(s) not in retrieved set: %s",
                invalid_labels,
            )

        refused = is_refusal_answer(raw_answer)
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return ChatResponse(
            answer=raw_answer,
            refused=refused,
            refusal_reason="llm_refusal" if refused else None,
            citations=[] if refused else valid_citations,
            invalid_citations=invalid_labels,
            retrieved_chunks=labeled_results,
            latency_ms=LatencyBreakdown(
                embedding_ms=retrieval.embedding_ms,
                retrieval_ms=retrieval.retrieval_ms,
                generation_ms=round(generation_ms, 3),
                total_ms=round(total_ms, 3),
            ),
        )
