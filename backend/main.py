"""FastAPI application factory and entry point for MiniRAG."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api import chat, documents, eval as eval_api, health, workspaces
from backend.config import Settings, load_settings
from backend.core.embeddings import EmbeddingProvider, create_embedding_provider
from backend.core.eval_store import EvalStore
from backend.core.llm_provider import LLMProvider, create_llm_provider
from backend.core.rate_limiter import SlidingWindowRateLimiter
from backend.core.service import MiniRAGService
from backend.core.storage import SQLiteVectorStore
from backend.logging_config import configure_logging, get_logger

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    embedder: EmbeddingProvider | None = None,
    llm_provider: LLMProvider | None = None,
    store: SQLiteVectorStore | None = None,
    eval_store: EvalStore | None = None,
) -> FastAPI:
    """Create a configured FastAPI application (supports DI for clean testing)."""
    resolved_settings = settings or load_settings()
    configure_logging(resolved_settings.log_level)

    resolved_store = store or SQLiteVectorStore(resolved_settings.database_path)
    resolved_eval_store = eval_store or EvalStore(resolved_settings.database_path)
    resolved_embedder = embedder or create_embedding_provider(resolved_settings)
    resolved_llm = llm_provider or create_llm_provider(resolved_settings)
    service = MiniRAGService(
        settings=resolved_settings,
        store=resolved_store,
        embedder=resolved_embedder,
        llm_provider=resolved_llm,
    )

    owns_store = store is None
    owns_eval_store = eval_store is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if str(resolved_store.database_path) != ":memory:":
            resolved_settings.upload_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "MiniRAG starting env=%s embedding=%s llm=%s:%s db=%s uploads=%s ws_required=%s",
            resolved_settings.app_env,
            resolved_embedder.model_name,
            resolved_llm.provider_name,
            resolved_llm.model_name,
            resolved_store.database_path,
            resolved_settings.upload_dir,
            resolved_settings.require_workspace_token,
        )
        yield
        if owns_store:
            resolved_store.close()
        if owns_eval_store:
            resolved_eval_store.close()
        if owns_store or owns_eval_store:
            logger.info("MiniRAG SQLite stores closed cleanly.")

    app = FastAPI(
        title="MiniRAG",
        description="Lightweight full-stack RAG engine built from scratch.",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.service = service
    app.state.eval_store = resolved_eval_store
    app.state.rate_limiters = {
        "upload": SlidingWindowRateLimiter(resolved_settings.rate_limit_upload_per_min, 60.0),
        "chat": SlidingWindowRateLimiter(resolved_settings.rate_limit_chat_per_min, 60.0),
        "eval": SlidingWindowRateLimiter(resolved_settings.rate_limit_eval_per_min, 60.0),
    }

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @app.exception_handler(Exception)
    async def safe_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Workspace-Token", "Accept"],
    )

    app.include_router(health.router)
    app.include_router(workspaces.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(eval_api.router)

    return app


app = create_app()
