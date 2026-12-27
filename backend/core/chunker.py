"""Custom configurable word-based chunker with cross-page provenance."""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from dataclasses import dataclass

from backend.logging_config import get_logger
from backend.models import Chunk, ExtractedPage

logger = get_logger(__name__)

WORD_RE = re.compile(r"\S+")
SENTENCE_END_RE = re.compile(r"[.!?][\"')\]]*$")
DEFAULT_CHUNK_SIZE_WORDS = 160
DEFAULT_OVERLAP_WORDS = 32
DEFAULT_MAX_MODEL_TOKENS = 256
# Conservative multiplier for English WordPiece expansion (MiniLM / BERT tokenizers)
WORDS_TO_TOKENS_RATIO = 1.35


@dataclass(frozen=True, slots=True)
class _WordToken:
    text: str
    page_number: int
    char_start: int
    char_end: int


def estimate_tokens(word_count: int) -> int:
    """Conservatively estimate WordPiece token count from a word count."""
    if word_count <= 0:
        return 0
    return math.ceil(word_count * WORDS_TO_TOKENS_RATIO)


def build_chunking_config_key(chunk_size_words: int, overlap_words: int) -> str:
    """Return a canonical identifier string for a chunking configuration."""
    return f"w{chunk_size_words}_o{overlap_words}"


def compute_chunk_hash(text: str) -> str:
    """Compute SHA-256 hash on whitespace-normalized chunk text for deduplication."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _build_word_stream(pages: list[ExtractedPage]) -> list[_WordToken]:
    """Flatten pages into a word stream while preserving page numbers and char offsets."""
    stream: list[_WordToken] = []
    offset = 0

    for page in pages:
        page_text = page.text
        if not page_text.strip():
            continue

        for match in WORD_RE.finditer(page_text):
            stream.append(
                _WordToken(
                    text=match.group(0),
                    page_number=page.page_number,
                    char_start=offset + match.start(),
                    char_end=offset + match.end(),
                )
            )

        offset += len(page_text) + 2  # Account for virtual "\n\n" page separator

    return stream


def _find_sentence_end(
    tokens: list[_WordToken],
    start: int,
    target_end: int,
) -> int:
    """Nudge chunk end slightly back to a sentence terminator when available."""
    if target_end >= len(tokens):
        return len(tokens)

    window_len = target_end - start
    min_end = start + max(1, int(window_len * 0.85))
    for idx in range(target_end - 1, min_end - 1, -1):
        if SENTENCE_END_RE.search(tokens[idx].text):
            return idx + 1
    return target_end


def chunk_pages(
    document_id: str,
    filename: str,
    pages: list[ExtractedPage],
    chunk_size_words: int = DEFAULT_CHUNK_SIZE_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    prefer_sentence_boundaries: bool = True,
    max_model_tokens: int = DEFAULT_MAX_MODEL_TOKENS,
) -> list[Chunk]:
    """Split extracted pages into overlapping word chunks with deduplication.

    Preserves ``page_start`` and ``page_end`` even when a chunk spans a page
    boundary, and logs a warning if estimated token count exceeds the model's
    maximum sequence length.
    """
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive.")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < chunk_size_words.")

    tokens = _build_word_stream(pages)
    if not tokens:
        return []

    config_key = build_chunking_config_key(chunk_size_words, overlap_words)
    seen_hashes: set[str] = set()
    chunks: list[Chunk] = []
    truncated_warnings = 0

    start = 0
    chunk_index = 0
    total_tokens = len(tokens)

    while start < total_tokens:
        raw_end = min(start + chunk_size_words, total_tokens)
        end = (
            _find_sentence_end(tokens, start, raw_end)
            if prefer_sentence_boundaries and raw_end < total_tokens
            else raw_end
        )

        window = tokens[start:end]
        if not window:
            break

        text = " ".join(tok.text for tok in window).strip()
        chunk_hash = compute_chunk_hash(text)

        if chunk_hash not in seen_hashes:
            seen_hashes.add(chunk_hash)
            word_count = len(window)
            token_est = estimate_tokens(word_count)
            if token_est > max_model_tokens:
                truncated_warnings += 1

            chunk_id = str(
                uuid.uuid5(uuid.NAMESPACE_OID, f"{document_id}:{config_key}:{chunk_hash}")
            )
            chunks.append(
                Chunk(
                    id=chunk_id,
                    document_id=document_id,
                    filename=filename,
                    chunk_index=chunk_index,
                    text=text,
                    word_count=word_count,
                    token_estimate=token_est,
                    page_start=window[0].page_number,
                    page_end=window[-1].page_number,
                    char_start=window[0].char_start,
                    char_end=window[-1].char_end,
                    chunk_hash=chunk_hash,
                    chunking_config=config_key,
                )
            )
            chunk_index += 1

        if end >= total_tokens:
            break

        next_start = max(start + 1, end - overlap_words)
        start = next_start

    if truncated_warnings > 0:
        logger.warning(
            "Document '%s' (%s): %d/%d chunk(s) exceed estimated %d-token model limit "
            "and may be truncated during embedding.",
            filename,
            config_key,
            truncated_warnings,
            len(chunks),
            max_model_tokens,
        )

    logger.info(
        "Chunked document '%s' config=%s words=%d chunks=%d",
        filename,
        config_key,
        total_tokens,
        len(chunks),
    )
    return chunks
