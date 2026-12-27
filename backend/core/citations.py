"""Citation extraction and validation against actually retrieved chunks.

IMPORTANT: Citation validation confirms that cited chunk IDs exist in the
retrieved evidence set (source-reference integrity). It does NOT prove that
every generated claim is factually entailed by the cited text.
"""

from __future__ import annotations

import re

from backend.models import Citation, SearchResult

# Matches [C1], [C2], or grouped forms like [C1, C2]
CITATION_BRACKET_RE = re.compile(r"\[(C\d+(?:\s*,\s*C\d+)*)\]")
SINGLE_TAG_RE = re.compile(r"C\d+")
REFUSAL_PHRASES = (
    "cannot answer this question based on the uploaded documents",
    "do not have enough information",
    "not mentioned in the provided context",
    "does not contain enough information",
)


def extract_cited_labels(answer_text: str) -> list[str]:
    """Extract unique citation tags (e.g., ['C1', 'C2']) in order of appearance."""
    labels: list[str] = []
    seen: set[str] = set()
    for match in CITATION_BRACKET_RE.finditer(answer_text):
        for tag in SINGLE_TAG_RE.findall(match.group(1)):
            if tag not in seen:
                seen.add(tag)
                labels.append(tag)
    return labels


def is_refusal_answer(answer_text: str) -> bool:
    """Detect whether the generated answer explicitly refused as unsupported."""
    lowered = answer_text.lower().strip()
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def build_snippet(text: str, max_chars: int = 240) -> str:
    """Return a clean truncated snippet for display beside citations."""
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    cutoff = compact.rfind(" ", 0, max_chars)
    end = cutoff if cutoff > max_chars // 2 else max_chars
    return compact[:end].rstrip(" ,;:") + "..."


def validate_citations(
    answer_text: str,
    retrieved_results: list[SearchResult],
) -> tuple[list[Citation], list[str]]:
    """Validate cited labels strictly against retrieved chunks.

    Returns ``(valid_citations, invalid_labels)``. Fabricated labels are never
    mapped to invented page numbers or chunks.
    """
    by_label = {
        item.citation_label: item
        for item in retrieved_results
        if item.citation_label is not None
    }

    cited_labels = extract_cited_labels(answer_text)
    valid_citations: list[Citation] = []
    invalid_labels: list[str] = []

    for label in cited_labels:
        result = by_label.get(label)
        if result is None:
            invalid_labels.append(label)
            continue

        chunk = result.chunk
        valid_citations.append(
            Citation(
                label=label,
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                snippet=build_snippet(chunk.text),
                score=result.score,
            )
        )

    return valid_citations, invalid_labels
