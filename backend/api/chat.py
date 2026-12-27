"""Grounded single-turn QA endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.api.deps import check_rate_limit, get_service, resolve_workspace_id
from backend.core.service import MiniRAGService
from backend.exceptions import EmbeddingModelMismatchError, ProviderAuthError, ProviderError
from backend.models import ChatRequest, ChatResponse

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    request: Request,
    workspace_id: str = Depends(resolve_workspace_id),
    service: MiniRAGService = Depends(get_service),
) -> ChatResponse:
    """Answer a single question strictly grounded in retrieved document chunks."""
    check_rate_limit(request, "chat", workspace_id)
    try:
        return service.answer_question(payload, workspace_id=workspace_id)
    except EmbeddingModelMismatchError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (ProviderAuthError, ProviderError) as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
