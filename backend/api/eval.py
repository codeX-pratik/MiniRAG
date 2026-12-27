"""Evaluation Lab endpoints: question CRUD, Stage 2 config runs, and JSON/CSV export."""

from __future__ import annotations

from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from backend.api.deps import check_rate_limit, get_eval_store, get_service, resolve_workspace_id
from backend.core.embeddings import EmbeddingProvider
from backend.core.eval_generator import generate_draft_questions
from backend.core.eval_runner import (
    run_end_to_end_evaluation,
    run_retrieval_evaluation,
    run_to_csv,
)
from backend.core.eval_store import EvalStore
from backend.core.service import MiniRAGService
from backend.exceptions import ProviderError
from backend.models import (
    EvalEndToEndRequest,
    EvalGenerateRequest,
    EvalQuestion,
    EvalQuestionCreate,
    EvalQuestionStatus,
    EvalQuestionUpdate,
    EvalRunDetail,
    EvalRunRequest,
    EvalRunSummary,
)

router = APIRouter(prefix="/api/eval", tags=["evaluation"])


@router.get("/questions", response_model=list[EvalQuestion])
def list_questions(
    question_status: EvalQuestionStatus | None = Query(default=None, alias="status"),
    document_id: str | None = Query(default=None),
    workspace_id: str = Depends(resolve_workspace_id),
    eval_store: EvalStore = Depends(get_eval_store),
) -> list[EvalQuestion]:
    """List saved evaluation questions inside the caller's workspace."""
    return eval_store.list_questions(
        status=question_status,
        document_id=document_id,
        workspace_id=workspace_id,
    )


@router.post("/questions", response_model=EvalQuestion, status_code=status.HTTP_201_CREATED)
def create_question(
    payload: EvalQuestionCreate,
    workspace_id: str = Depends(resolve_workspace_id),
    eval_store: EvalStore = Depends(get_eval_store),
) -> EvalQuestion:
    """Create a manual or draft evaluation question."""
    return eval_store.create_question(payload, workspace_id=workspace_id)


@router.patch("/questions/{question_id}", response_model=EvalQuestion)
def update_question(
    question_id: str,
    payload: EvalQuestionUpdate,
    workspace_id: str = Depends(resolve_workspace_id),
    eval_store: EvalStore = Depends(get_eval_store),
) -> EvalQuestion:
    """Edit or approve an evaluation question."""
    updated = eval_store.update_question(question_id, payload, workspace_id=workspace_id)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Question not found.")
    return updated


@router.delete("/questions/{question_id}")
def delete_question(
    question_id: str,
    workspace_id: str = Depends(resolve_workspace_id),
    eval_store: EvalStore = Depends(get_eval_store),
) -> dict[str, str | bool]:
    deleted = eval_store.delete_question(question_id, workspace_id=workspace_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Question not found.")
    return {"deleted": True, "question_id": question_id}


@router.post("/runs/retrieval", response_model=list[EvalRunDetail], status_code=status.HTTP_201_CREATED)
def run_stage2_retrieval(
    payload: EvalRunRequest,
    request: Request,
    workspace_id: str = Depends(resolve_workspace_id),
    service: MiniRAGService = Depends(get_service),
    eval_store: EvalStore = Depends(get_eval_store),
) -> list[EvalRunDetail]:
    """Run Stage 2 retrieval evaluation across 1–6 configs in isolation."""
    check_rate_limit(request, "eval", workspace_id)
    questions = eval_store.list_questions(status="approved", workspace_id=workspace_id)
    if not questions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Add and approve at least one evaluation question before running.",
        )

    class _CachedQueryEmbedder(EmbeddingProvider):
        """Reuses query vectors across configs in one Stage 2 comparison batch."""

        def __init__(self, inner: EmbeddingProvider) -> None:
            self._inner = inner
            self._query_cache: dict[str, np.ndarray] = {}

        @property
        def model_name(self) -> str:
            return self._inner.model_name

        @property
        def dimension(self) -> int:
            return self._inner.dimension

        def embed_texts(self, texts: list[str]) -> np.ndarray:
            return self._inner.embed_texts(texts)

        def embed_query(self, query: str) -> np.ndarray:
            key = query.strip()
            cached = self._query_cache.get(key)
            if cached is not None:
                return cached
            vec = self._inner.embed_query(query)
            self._query_cache[key] = vec
            return vec

    cached_embedder = _CachedQueryEmbedder(service.embedder)
    runs: list[EvalRunDetail] = []
    try:
        for cfg in payload.configs:
            detail = run_retrieval_evaluation(
                store=service.store,
                embedder=cached_embedder,
                questions=questions,
                config=cfg,
                document_ids=payload.document_ids,
                workspace_id=workspace_id,
            )
            eval_store.save_run(detail, workspace_id=workspace_id)
            runs.append(detail)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    return runs


@router.post("/questions/generate", response_model=list[EvalQuestion], status_code=status.HTTP_201_CREATED)
def generate_questions(
    payload: EvalGenerateRequest,
    request: Request,
    workspace_id: str = Depends(resolve_workspace_id),
    service: MiniRAGService = Depends(get_service),
    eval_store: EvalStore = Depends(get_eval_store),
) -> list[EvalQuestion]:
    """Generate draft evaluation questions from real stored chunks for human review."""
    check_rate_limit(request, "eval", workspace_id)
    try:
        drafts = generate_draft_questions(
            store=service.store,
            llm_provider=service.llm_provider,
            document_ids=payload.document_ids,
            max_chunks=payload.max_chunks,
            workspace_id=workspace_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    return [eval_store.create_question(draft, workspace_id=workspace_id) for draft in drafts]


@router.post("/runs/end-to-end", response_model=EvalRunDetail, status_code=status.HTTP_201_CREATED)
def run_stage3_end_to_end(
    payload: EvalEndToEndRequest,
    request: Request,
    workspace_id: str = Depends(resolve_workspace_id),
    service: MiniRAGService = Depends(get_service),
    eval_store: EvalStore = Depends(get_eval_store),
) -> EvalRunDetail:
    """Run Stage 3 end-to-end LLM answer evaluation on a single configuration."""
    check_rate_limit(request, "eval", workspace_id)
    questions = eval_store.list_questions(status="approved", workspace_id=workspace_id)
    if not questions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Add and approve at least one evaluation question before running.",
        )

    try:
        detail = run_end_to_end_evaluation(
            settings=request.app.state.settings,
            store=service.store,
            embedder=service.embedder,
            llm_provider=service.llm_provider,
            questions=questions,
            config=payload.config,
            document_ids=payload.document_ids,
            workspace_id=workspace_id,
        )
        eval_store.save_run(detail, workspace_id=workspace_id)
        return detail
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.get("/runs", response_model=list[EvalRunSummary])
def list_runs(
    limit: int = Query(default=50, ge=1, le=200),
    workspace_id: str = Depends(resolve_workspace_id),
    eval_store: EvalStore = Depends(get_eval_store),
) -> list[EvalRunSummary]:
    """List saved evaluation run summaries newest-first inside the caller's workspace."""
    return eval_store.list_runs(limit=limit, workspace_id=workspace_id)


@router.get("/runs/{run_id}", response_model=EvalRunDetail)
def get_run(
    run_id: str,
    workspace_id: str = Depends(resolve_workspace_id),
    eval_store: EvalStore = Depends(get_eval_store),
) -> EvalRunDetail:
    """Fetch full results and failure diagnostics for a saved evaluation run."""
    detail = eval_store.get_run(run_id, workspace_id=workspace_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")
    return detail


@router.get("/runs/{run_id}/export")
def export_run(
    run_id: str,
    export_format: Literal["json", "csv"] = Query(default="json", alias="format"),
    workspace_id: str = Depends(resolve_workspace_id),
    eval_store: EvalStore = Depends(get_eval_store),
) -> Response:
    """Download a saved evaluation run as JSON or CSV."""
    detail = eval_store.get_run(run_id, workspace_id=workspace_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")

    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in detail.name)
    if export_format == "csv":
        return Response(
            content=run_to_csv(detail),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}.csv"'},
        )
    return Response(
        content=detail.model_dump_json(indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.json"'},
    )


@router.delete("/runs/{run_id}")
def delete_run(
    run_id: str,
    workspace_id: str = Depends(resolve_workspace_id),
    eval_store: EvalStore = Depends(get_eval_store),
) -> dict[str, str | bool]:
    deleted = eval_store.delete_run(run_id, workspace_id=workspace_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")
    return {"deleted": True, "run_id": run_id}
