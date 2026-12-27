"""Embedding provider abstraction for Gemini REST API and optional local MiniLM.

Supports:
- GeminiEmbeddingProvider: lightweight hosted REST embeddings (Render Free 512 MB safe)
- SentenceTransformerProvider: optional local CPU all-MiniLM-L6-v2 (offline benchmarks)
- DeterministicHashEmbedder: fast offline test double (unit tests only)
"""

from __future__ import annotations

import hashlib
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path

import httpx
import numpy as np

from backend.config import Settings
from backend.exceptions import ProviderError
from backend.logging_config import get_logger

logger = get_logger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9]+")


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D vector or 2D row matrix safely as float32.

    Zero-norm rows remain zero rather than producing NaN/Inf.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vectors contain NaN or Inf values.")

    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm < eps:
            return np.zeros_like(arr, dtype=np.float32)
        return (arr / norm).astype(np.float32)

    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe_norms = np.where(norms < eps, 1.0, norms)
        normalized = np.where(norms < eps, 0.0, arr / safe_norms)
        return normalized.astype(np.float32)

    raise ValueError(f"Expected 1D or 2D array for normalization, got shape {arr.shape}.")


def save_vectors(path: Path, vectors: np.ndarray) -> None:
    """Persist an embedding matrix to disk in NumPy .npy format."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, np.asarray(vectors, dtype=np.float32), allow_pickle=False)


def load_vectors(path: Path) -> np.ndarray:
    """Load an embedding matrix from disk as float32."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Vector file not found: {source}")
    arr = np.load(source, allow_pickle=False)
    return np.asarray(arr, dtype=np.float32)


class EmbeddingProvider(ABC):
    """Abstract interface for batch text and query embeddings."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Canonical identifier stored alongside vectors in SQLite."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Expected embedding vector dimensionality."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of document texts into a normalized (N, D) float32 array."""

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single user query into a normalized (D,) float32 vector."""
        if not query or not query.strip():
            raise ValueError("Query text must not be empty.")
        return self.embed_texts([query])[0]


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Hosted Gemini embeddings via REST API (zero PyTorch, Render Free 512 MB safe)."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        dimension: int = 768,
        batch_size: int = 32,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ProviderError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini.")
        self._api_key = api_key
        self._model_name = model_name
        self._dimension = dimension
        self._batch_size = batch_size
        self._timeout = timeout_seconds
        self._max_retries = max(0, max_retries)

    @property
    def model_name(self) -> str:
        return f"gemini:{self._model_name}:{self._dimension}"

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)

        vectors: list[list[float]] = []
        endpoint = f"{self.BASE_URL}/{self._model_name}:batchEmbedContents"
        headers = {"x-goog-api-key": self._api_key, "Content-Type": "application/json"}

        with httpx.Client(timeout=self._timeout) as client:
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                payload = {
                    "requests": [
                        {
                            "model": f"models/{self._model_name}",
                            "content": {"parts": [{"text": text}]},
                            "outputDimensionality": self._dimension,
                        }
                        for text in batch
                    ]
                }
                total_attempts = 1 + self._max_retries
                for attempt in range(total_attempts):
                    try:
                        response = client.post(endpoint, headers=headers, json=payload)
                        response.raise_for_status()
                        break
                    except httpx.HTTPStatusError as exc:
                        code = exc.response.status_code
                        retryable = code == 429 or code >= 500
                        if retryable and attempt + 1 < total_attempts:
                            retry_after = exc.response.headers.get("retry-after")
                            try:
                                delay = min(10.0, max(1.0, float(retry_after))) if retry_after else min(10.0, 2.0 * (2**attempt))
                            except ValueError:
                                delay = min(10.0, 2.0 * (2**attempt))
                            logger.warning(
                                "Retrying Gemini embeddings model=%s http=%d attempt=%d/%d delay=%.1fs",
                                self._model_name,
                                code,
                                attempt + 1,
                                total_attempts,
                                delay,
                            )
                            time.sleep(delay)
                            continue
                        hint = (
                            " (free-tier rate limit reached; wait ~30-60s and retry)"
                            if code == 429
                            else ""
                        )
                        raise ProviderError(
                            f"Gemini embedding API error HTTP {code} (model={self._model_name}){hint}."
                        ) from exc
                    except httpx.HTTPError as exc:
                        if attempt + 1 < total_attempts:
                            delay = min(10.0, 2.0 * (2**attempt))
                            logger.warning(
                                "Retrying Gemini embeddings model=%s error=%s attempt=%d/%d delay=%.1fs",
                                self._model_name,
                                exc.__class__.__name__,
                                attempt + 1,
                                total_attempts,
                                delay,
                            )
                            time.sleep(delay)
                            continue
                        raise ProviderError(
                            f"Gemini embedding request failed: {exc.__class__.__name__}"
                        ) from exc

                data = response.json()
                embeddings = data.get("embeddings")
                if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                    raise ProviderError("Unexpected response format from Gemini embedding API.")
                for item in embeddings:
                    vectors.append(item["values"])

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.shape != (len(texts), self._dimension):
            raise ProviderError(
                f"Expected Gemini embeddings shape ({len(texts)}, {self._dimension}), "
                f"got {matrix.shape}."
            )
        return l2_normalize(matrix)


class SentenceTransformerProvider(EmbeddingProvider):
    """Optional local CPU embedding provider for reproducing offline benchmarks."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        dimension: int = 384,
        batch_size: int = 32,
        device: str = "cpu",
    ) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self._batch_size = batch_size
        self._device = device
        self._model = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _get_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ProviderError(
                "sentence-transformers is not installed. Set EMBEDDING_PROVIDER=gemini "
                "with GEMINI_API_KEY, or install sentence-transformers locally."
            ) from exc

        logger.info("Loading embedding model '%s' on device=%s", self._model_name, self._device)
        try:
            self._model = SentenceTransformer(self._model_name, device=self._device)
        except Exception as exc:
            raise ProviderError(
                f"Failed to load embedding model '{self._model_name}': {exc}"
            ) from exc
        return self._model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)

        model = self._get_model()
        raw = model.encode(
            texts,
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        matrix = np.asarray(raw, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != self._dimension:
            raise ProviderError(
                f"Expected embedding shape (N, {self._dimension}), got {matrix.shape}."
            )
        return l2_normalize(matrix)


class DeterministicHashEmbedder(EmbeddingProvider):
    """Deterministic feature-hashing embedder for fast offline unit tests.

    NOTE: This is NOT a semantic model and is never selected by default.
    """

    def __init__(self, dimension: int = 384, model_name: str = "test-hash-embedder") -> None:
        self._dimension = dimension
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dimension, dtype=np.float32)
        tokens = TOKEN_RE.findall(text.lower())
        features = list(tokens)
        features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

        for feature in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        if np.any(vec):
            vec = np.sign(vec) * np.log1p(np.abs(vec))
        return vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)
        matrix = np.vstack([self._encode_one(text) for text in texts]).astype(np.float32)
        return l2_normalize(matrix)


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured embedding provider from application settings."""
    if settings.embedding_provider == "gemini":
        if not settings.gemini_api_key:
            raise ProviderError("GEMINI_API_KEY must be set for EMBEDDING_PROVIDER=gemini.")
        return GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_embedding_model,
            dimension=settings.embedding_dim,
            batch_size=settings.embedding_batch_size,
            timeout_seconds=settings.llm_request_timeout,
        )
    if settings.embedding_provider == "sentence_transformers":
        return SentenceTransformerProvider(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dim,
            batch_size=settings.embedding_batch_size,
        )
    raise ProviderError(
        f"Unsupported embedding provider '{settings.embedding_provider}'. "
        "Supported: gemini, sentence_transformers."
    )
