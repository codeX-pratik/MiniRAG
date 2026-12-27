"""Domain exception hierarchy for MiniRAG."""

from __future__ import annotations


class MiniRAGError(Exception):
    """Base exception for all MiniRAG domain errors."""


class UnsupportedFileTypeError(MiniRAGError):
    """Raised when an uploaded file has an unsupported extension or invalid signature."""


class FileTooLargeError(MiniRAGError):
    """Raised when an uploaded file exceeds the configured maximum size."""


class EmptyDocumentError(MiniRAGError):
    """Raised when a document contains no extractable text or zero bytes."""


class ScannedPDFError(MiniRAGError):
    """Raised when a PDF appears to be image-only/scanned and OCR is unavailable."""


class DocumentProcessingError(MiniRAGError):
    """Raised when parsing or decoding a document fails unexpectedly."""


class DuplicateDocumentError(MiniRAGError):
    """Raised when a document with the same SHA-256 content already exists."""


class EmbeddingModelMismatchError(MiniRAGError):
    """Raised when stored vectors and query embeddings use incompatible models."""


class ProviderError(MiniRAGError):
    """Raised when an embedding or LLM provider fails or is unreachable."""


class ProviderAuthError(ProviderError):
    """Raised when a provider rejects authentication credentials (HTTP 401/403)."""


class WorkspaceQuotaError(MiniRAGError):
    """Raised when a workspace reaches its maximum allowed document quota."""


class RateLimitError(MiniRAGError):
    """Raised when a client exceeds the configured request rate limit."""
