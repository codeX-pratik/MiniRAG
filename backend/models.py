"""Shared Pydantic domain models and API schemas used across all milestones."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FileType = Literal["pdf", "txt"]
DocumentStatus = Literal["pending", "processing", "ready", "failed"]
RetrievalMode = Literal["dense", "bm25", "hybrid"]


class ExtractedPage(BaseModel):
    """Raw extracted text belonging to a single document page (1-based indexing)."""

    model_config = ConfigDict(frozen=True)

    page_number: int = Field(ge=1)
    text: str


class ExtractedDocument(BaseModel):
    """Output of document extraction before cleaning and chunking."""

    model_config = ConfigDict(frozen=True)

    filename: str
    file_type: FileType
    file_size_bytes: int = Field(ge=1)
    sha256: str = Field(min_length=64, max_length=64)
    page_count: int = Field(ge=1)
    pages: list[ExtractedPage]


class DocumentRecord(BaseModel):
    """Metadata stored in SQLite for an ingested document."""

    id: str
    filename: str
    file_type: FileType
    file_size_bytes: int = Field(ge=1)
    sha256: str = Field(min_length=64, max_length=64)
    page_count: int = Field(ge=1)
    chunk_count: int = Field(default=0, ge=0)
    status: DocumentStatus
    error_message: str | None = None
    embedding_model: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Chunk(BaseModel):
    """A single text chunk with cross-page and provenance metadata."""

    id: str
    document_id: str
    filename: str
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    word_count: int = Field(ge=1)
    token_estimate: int = Field(ge=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    chunk_hash: str = Field(min_length=64, max_length=64)
    chunking_config: str


class SearchResult(BaseModel):
    """A retrieved chunk paired with its similarity/fusion score."""

    chunk: Chunk
    score: float
    retrieval_mode: RetrievalMode = "dense"
    citation_label: str | None = None


class Citation(BaseModel):
    """A validated source citation referencing an actually retrieved chunk."""

    label: str
    chunk_id: str
    document_id: str
    filename: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    snippet: str
    score: float


class ChatRequest(BaseModel):
    """Single-turn grounded QA request payload."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float = Field(default=0.30, ge=-1.0, le=1.0)
    document_ids: list[str] | None = None
    retrieval_mode: RetrievalMode = "dense"


class LatencyBreakdown(BaseModel):
    """Timing breakdown in milliseconds for transparency and evaluation."""

    embedding_ms: float = Field(default=0.0, ge=0.0)
    retrieval_ms: float = Field(default=0.0, ge=0.0)
    generation_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(default=0.0, ge=0.0)


class ChatResponse(BaseModel):
    """Grounded QA response separating generated text from validated citations."""

    answer: str
    refused: bool
    refusal_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    retrieved_chunks: list[SearchResult] = Field(default_factory=list)
    latency_ms: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    citation_note: str = (
        "Citation validation confirms cited IDs match retrieved sources, "
        "not that every claim is factually entailed."
    )


# ---------------------------------------------------------------------------
# Evaluation Lab Schemas (Stage 1 drafts, Stage 2 retrieval, Stage 3 ready)
# ---------------------------------------------------------------------------

EvalQuestionStatus = Literal["draft", "approved"]
EvalDifficulty = Literal["easy", "medium", "hard", "unanswerable"]
FailureBucket = Literal[
    "NONE",
    "BELOW_THRESHOLD",
    "WRONG_DOCUMENT",
    "RIGHT_DOC_WRONG_PAGE",
    "MISSING_EVIDENCE",
    "FALSE_ANSWER_ON_UNANSWERABLE",
    "RETRIEVED_BUT_REFUSED",
    "INVALID_CITATION",
]


class EvalQuestionCreate(BaseModel):
    """Payload to add a manual or draft evaluation question."""

    question: str = Field(min_length=3, max_length=2000)
    answerable: bool = True
    difficulty: EvalDifficulty = "medium"
    document_id: str | None = None
    expected_filename: str | None = None
    expected_pages: list[int] = Field(default_factory=list)
    must_contain_any: list[str] = Field(default_factory=list)
    expected_answer: str | None = None
    source_chunk_id: str | None = None
    status: EvalQuestionStatus = "approved"


class EvalQuestionUpdate(BaseModel):
    """Partial update payload for reviewing, editing, or approving questions."""

    question: str | None = Field(default=None, min_length=3, max_length=2000)
    answerable: bool | None = None
    difficulty: EvalDifficulty | None = None
    expected_filename: str | None = None
    expected_pages: list[int] | None = None
    must_contain_any: list[str] | None = None
    expected_answer: str | None = None
    status: EvalQuestionStatus | None = None


class EvalQuestion(BaseModel):
    """Stored evaluation question inside SQLite."""

    id: str
    question: str
    answerable: bool
    difficulty: EvalDifficulty
    document_id: str | None = None
    expected_filename: str | None = None
    expected_pages: list[int] = Field(default_factory=list)
    must_contain_any: list[str] = Field(default_factory=list)
    expected_answer: str | None = None
    source_chunk_id: str | None = None
    status: EvalQuestionStatus
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EvalConfigSpec(BaseModel):
    """Single RAG configuration tested during an evaluation run."""

    name: str = Field(min_length=1, max_length=80)
    chunk_size_words: int = Field(default=160, ge=20, le=1000)
    overlap_words: int = Field(default=32, ge=0, le=500)
    top_k: int = Field(default=3, ge=1, le=20)
    similarity_threshold: float = Field(default=0.25, ge=-1.0, le=1.0)
    retrieval_mode: RetrievalMode = "dense"


class EvalRunRequest(BaseModel):
    """Request to run Stage 2 retrieval evaluation across 1–6 configs."""

    document_ids: list[str] | None = None
    configs: list[EvalConfigSpec] = Field(min_length=1, max_length=6)


class EvalRetrievedSource(BaseModel):
    """Compact summary of a chunk retrieved for an eval question."""

    rank: int
    chunk_id: str
    filename: str
    page_start: int
    page_end: int
    score: float
    snippet: str


class EvalQuestionResult(BaseModel):
    """Per-question evaluation outcome with rule-based failure analysis."""

    question_id: str
    question: str
    answerable: bool
    difficulty: EvalDifficulty
    passed: bool
    failure_bucket: FailureBucket
    diagnostic: str
    expected_filename: str | None = None
    expected_pages: list[int] = Field(default_factory=list)
    retrieved_sources: list[EvalRetrievedSource] = Field(default_factory=list)
    top_score: float | None = None
    precision_at_k: float | None = None
    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    page_hit: bool | None = None
    evidence_hit: bool | None = None
    correctly_refused: bool | None = None
    generated_answer: str | None = None
    citation_valid: bool | None = None
    invalid_citations: list[str] = Field(default_factory=list)
    answer_keyword_score: float | None = None
    generation_ms: float | None = None
    retrieval_ms: float = 0.0
    embedding_ms: float = 0.0


class EvalGenerateRequest(BaseModel):
    """Request to generate human-reviewable draft questions from real chunks."""

    document_ids: list[str] | None = None
    max_chunks: int = Field(default=3, ge=1, le=10)


class EvalEndToEndRequest(BaseModel):
    """Request to run optional Stage 3 LLM answer eval on one config."""

    document_ids: list[str] | None = None
    config: EvalConfigSpec


class EvalRunSummary(BaseModel):
    """Stored summary metrics and config snapshot for a single eval run."""

    id: str
    name: str
    stage: Literal["retrieval", "end_to_end"] = "retrieval"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    embedding_model: str
    embedding_dim: int
    config: EvalConfigSpec
    total_chunks: int
    truncated_chunks: int
    question_count: int
    answerable_count: int
    unanswerable_count: int
    precision_at_k: float
    recall_at_k: float
    mrr: float
    page_hit_rate: float | None = None
    evidence_hit_rate: float | None = None
    refusal_accuracy: float
    refusal_precision: float
    refusal_recall: float
    retrieval_p50_ms: float
    retrieval_p95_ms: float
    embedding_p50_ms: float
    citation_validity_rate: float | None = None
    answer_keyword_score_avg: float | None = None
    generation_p50_ms: float | None = None


class EvalRunDetail(EvalRunSummary):
    """Full evaluation run including per-question results and failure diagnostics."""

    results: list[EvalQuestionResult] = Field(default_factory=list)
