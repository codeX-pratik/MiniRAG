"""Environment-driven application configuration for MiniRAG."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

EmbeddingProviderName = Literal["gemini", "sentence_transformers"]
LLMProviderName = Literal["groq"]


class Settings(BaseModel):
    """Validated runtime settings loaded from environment variables."""

    model_config = ConfigDict(frozen=True)

    app_env: str = "development"
    log_level: str = "INFO"
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    data_dir: Path = Path("./data")
    database_path: Path = Path("./data/minirag.db")
    upload_dir: Path = Path("./data/uploads")
    max_upload_mb: int = Field(default=20, ge=1, le=100)
    max_documents_per_workspace: int = Field(default=5, ge=1, le=100)
    max_pdf_pages: int = Field(default=200, ge=1, le=2000)
    require_workspace_token: bool = False

    chunk_size_words: int = Field(default=160, ge=20, le=1000)
    chunk_overlap_words: int = Field(default=32, ge=0, le=500)

    # Embeddings: Gemini REST API (production) or optional local MiniLM (offline benchmark)
    embedding_provider: EmbeddingProviderName = "gemini"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = Field(default=768, ge=1)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    gemini_api_key: str | None = None
    gemini_embedding_model: str = "gemini-embedding-001"

    # LLM: Groq OpenAI-compatible REST API
    llm_provider: LLMProviderName = "groq"
    groq_api_key: str | None = None
    groq_model: str = "qwen/qwen3.8-27b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    llm_request_timeout: float = Field(default=30.0, gt=0.0)
    llm_max_retries: int = Field(default=1, ge=0, le=3)

    # Per-workspace + IP sliding-window rate limits (requests per minute)
    rate_limit_upload_per_min: int = Field(default=10, ge=1, le=1000)
    rate_limit_chat_per_min: int = Field(default=30, ge=1, le=1000)
    rate_limit_eval_per_min: int = Field(default=10, ge=1, le=1000)

    @property
    def max_upload_bytes(self) -> int:
        """Maximum accepted upload size in bytes."""
        return self.max_upload_mb * 1024 * 1024

    @field_validator("chunk_overlap_words")
    @classmethod
    def validate_overlap(cls, overlap: int, info) -> int:
        """Ensure chunk overlap is strictly smaller than chunk size."""
        chunk_size = info.data.get("chunk_size_words")
        if chunk_size is not None and overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap_words ({overlap}) must be less than "
                f"chunk_size_words ({chunk_size})."
            )
        return overlap


def _parse_origins(raw: str | None) -> list[str]:
    if not raw:
        return ["http://localhost:5173", "http://127.0.0.1:5173"]
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_settings(env_file: Path | None = None) -> Settings:
    """Load and validate settings from environment variables and optional .env file."""
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    data_dir = Path(os.getenv("DATA_DIR", "./data"))
    database_path = Path(os.getenv("DATABASE_PATH", str(data_dir / "minirag.db")))
    upload_dir = Path(os.getenv("UPLOAD_DIR", str(data_dir / "uploads")))
    request_timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "30"))

    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        allowed_origins=_parse_origins(os.getenv("ALLOWED_ORIGINS")),
        data_dir=data_dir,
        database_path=database_path,
        upload_dir=upload_dir,
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "20")),
        max_documents_per_workspace=int(os.getenv("MAX_DOCUMENTS_PER_WORKSPACE", "5")),
        max_pdf_pages=int(os.getenv("MAX_PDF_PAGES", "200")),
        require_workspace_token=_parse_bool(os.getenv("REQUIRE_WORKSPACE_TOKEN"), default=False),
        chunk_size_words=int(os.getenv("CHUNK_SIZE_WORDS", "160")),
        chunk_overlap_words=int(os.getenv("CHUNK_OVERLAP_WORDS", "32")),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "gemini"),  # type: ignore[arg-type]
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        embedding_dim=int(os.getenv("EMBEDDING_DIM", "768")),
        embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "32")),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
        llm_provider=os.getenv("LLM_PROVIDER", "groq"),  # type: ignore[arg-type]
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        groq_model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
        groq_base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        llm_request_timeout=request_timeout,
        llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "1")),
        rate_limit_upload_per_min=int(os.getenv("RATE_LIMIT_UPLOAD_PER_MIN", "10")),
        rate_limit_chat_per_min=int(os.getenv("RATE_LIMIT_CHAT_PER_MIN", "30")),
        rate_limit_eval_per_min=int(os.getenv("RATE_LIMIT_EVAL_PER_MIN", "10")),
    )
