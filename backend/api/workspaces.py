"""Anonymous capability-token workspace lifecycle endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from backend.api.deps import get_eval_store, get_service, resolve_workspace_id
from backend.core.eval_store import EvalStore
from backend.core.service import MiniRAGService

router = APIRouter(prefix="/api/workspaces", tags=["workspaces"])


class WorkspaceCreateResponse(BaseModel):
    """Returned once on workspace creation; raw token is never stored server-side."""

    workspace_id: str
    token: str
    max_documents: int
    max_upload_mb: int


class WorkspaceInfoResponse(BaseModel):
    """Quota and usage summary for the caller's workspace."""

    workspace_id: str
    document_count: int
    chunk_count: int
    max_documents: int
    max_upload_mb: int


@router.post("", response_model=WorkspaceCreateResponse, status_code=status.HTTP_201_CREATED)
def create_workspace(
    request: Request,
    service: MiniRAGService = Depends(get_service),
) -> WorkspaceCreateResponse:
    """Create a fresh isolated anonymous workspace with a cryptographic token."""
    settings = request.app.state.settings
    workspace_id, raw_token = service.store.create_workspace()
    return WorkspaceCreateResponse(
        workspace_id=workspace_id,
        token=raw_token,
        max_documents=settings.max_documents_per_workspace,
        max_upload_mb=settings.max_upload_mb,
    )


@router.get("/me", response_model=WorkspaceInfoResponse)
def get_my_workspace(
    request: Request,
    workspace_id: str = Depends(resolve_workspace_id),
    service: MiniRAGService = Depends(get_service),
) -> WorkspaceInfoResponse:
    """Validate the current workspace token and return document/chunk quotas."""
    settings = request.app.state.settings
    doc_count, chunk_count = service.store.counts(workspace_id=workspace_id)
    return WorkspaceInfoResponse(
        workspace_id=workspace_id,
        document_count=doc_count,
        chunk_count=chunk_count,
        max_documents=settings.max_documents_per_workspace,
        max_upload_mb=settings.max_upload_mb,
    )


@router.delete("/me")
def delete_my_workspace(
    workspace_id: str = Depends(resolve_workspace_id),
    service: MiniRAGService = Depends(get_service),
    eval_store: EvalStore = Depends(get_eval_store),
) -> dict[str, str | bool]:
    """Delete the caller's workspace along with its documents, files, and eval data."""
    if workspace_id == "default":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete the internal default local workspace.",
        )
    eval_store.delete_workspace_data(workspace_id)
    service.delete_workspace(workspace_id)
    return {"deleted": True, "workspace_id": workspace_id}
