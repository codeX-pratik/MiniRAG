"""Health and readiness endpoints without exposing secrets."""

from __future__ import annotations

import tempfile

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from backend.api.deps import get_service
from backend.core.service import MiniRAGService

router = APIRouter(prefix="/api", tags=["health"])


class HealthResponse(BaseModel):
    """Non-sensitive runtime diagnostics for MiniRAG."""

    status: str
    app_env: str
    embedding_model: str
    embedding_dim: int
    llm_provider: str
    llm_model: str
    llm_reachable: bool
    llm_status: str
    document_count: int
    chunk_count: int
    max_documents_per_workspace: int = 5
    max_upload_mb: int = 20
    require_workspace_token: bool = False


class ReadinessResponse(BaseModel):
    """Readiness probe verifying database and storage accessibility."""

    ready: bool
    database_ok: bool
    storage_ok: bool
    llm_configured: bool
    detail: str


@router.get("/health", response_model=HealthResponse)
def health(
    request: Request,
    service: MiniRAGService = Depends(get_service),
) -> HealthResponse:
    """Return service status, index counts, and LLM configuration (no secrets)."""
    settings = request.app.state.settings
    doc_count, chunk_count = service.store.counts()
    llm_ok, llm_status = service.llm_provider.check_health()

    return HealthResponse(
        status="ok",
        app_env=settings.app_env,
        embedding_model=service.embedder.model_name,
        embedding_dim=service.embedder.dimension,
        llm_provider=service.llm_provider.provider_name,
        llm_model=service.llm_provider.model_name,
        llm_reachable=llm_ok,
        llm_status=llm_status,
        document_count=doc_count,
        chunk_count=chunk_count,
        max_documents_per_workspace=settings.max_documents_per_workspace,
        max_upload_mb=settings.max_upload_mb,
        require_workspace_token=settings.require_workspace_token,
    )


@router.get("/ready", response_model=ReadinessResponse)
def readiness(
    request: Request,
    service: MiniRAGService = Depends(get_service),
) -> ReadinessResponse:
    """Readiness check verifying SQLite and persistent upload storage access."""
    settings = request.app.state.settings
    db_ok = False
    try:
        db_ok = service.store.ping()
    except Exception:
        db_ok = False

    storage_ok = True
    if str(service.store.database_path) != ":memory:":
        try:
            settings.upload_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=settings.upload_dir, prefix=".ready_", delete=True) as probe:
                probe.write(b"ok")
                probe.flush()
            storage_ok = True
        except OSError:
            storage_ok = False

    llm_ok, _ = service.llm_provider.check_health()
    if not (db_ok and storage_ok):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service storage or database is not ready.",
        )

    return ReadinessResponse(
        ready=True,
        database_ok=db_ok,
        storage_ok=storage_ok,
        llm_configured=llm_ok,
        detail="ok" if llm_ok else "Storage ready; GROQ_API_KEY missing.",
    )
