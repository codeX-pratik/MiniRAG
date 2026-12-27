"""Shared FastAPI dependencies for workspace isolation and rate limiting."""

from __future__ import annotations

from fastapi import Header, HTTPException, Request, status

from backend.core.eval_store import EvalStore
from backend.core.service import MiniRAGService
from backend.exceptions import RateLimitError

WORKSPACE_HEADER = "X-Workspace-Token"


def get_service(request: Request) -> MiniRAGService:
    """Resolve the shared MiniRAGService from FastAPI app state."""
    return request.app.state.service


def get_eval_store(request: Request) -> EvalStore:
    """Resolve the shared EvalStore from FastAPI app state."""
    return request.app.state.eval_store


def resolve_workspace_id(
    request: Request,
    x_workspace_token: str | None = Header(default=None, alias=WORKSPACE_HEADER),
) -> str:
    """Resolve caller's isolated workspace_id from X-Workspace-Token.

    - If a token is provided, it MUST be valid (returns 401 otherwise).
    - If omitted: returns 401 when REQUIRE_WORKSPACE_TOKEN=true (production),
      or 'default' for backwards-compatible local dev and offline tests.
    """
    settings = request.app.state.settings
    service: MiniRAGService = request.app.state.service

    if x_workspace_token and x_workspace_token.strip():
        ws_id = service.store.resolve_workspace_by_token(x_workspace_token.strip())
        if ws_id is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired workspace token.",
            )
        return ws_id

    if settings.require_workspace_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Workspace token required. Create one via POST /api/workspaces.",
        )
    return "default"


def get_client_key(request: Request, workspace_id: str) -> str:
    """Build a bounded rate-limit key combining workspace and client IP."""
    forwarded = request.headers.get("x-forwarded-for", "")
    ip = forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")
    return f"{workspace_id}:{ip}"


def check_rate_limit(request: Request, bucket: str, workspace_id: str) -> None:
    """Check the named sliding-window limiter or raise HTTP 429."""
    limiters = request.app.state.rate_limiters
    limiter = limiters[bucket]
    try:
        limiter.check(get_client_key(request, workspace_id), label=bucket)
    except RateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
