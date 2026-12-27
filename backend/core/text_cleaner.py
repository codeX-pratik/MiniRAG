"""Text normalization and PDF boilerplate removal utilities."""

from __future__ import annotations

import re
from collections import Counter

from backend.models import ExtractedPage

# Hyphenated word broken across a line break: "retrie-\nval" -> "retrieval"
HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
# Control characters except tab and newline
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\ufeff]")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
# Bare page numbers like "12", "Page 12", "Page 3 of 10", "- 4 -"
PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:-\s*)?(?:page\s+\d+(?:\s+of\s+\d+)?|\d{1,4})(?:\s*-)?\s*$",
    re.IGNORECASE,
)


def clean_page_text(text: str) -> str:
    """Clean a single page's extracted text while preserving paragraph breaks."""
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = HYPHEN_LINEBREAK_RE.sub(r"\1\2", cleaned)

    lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        line = MULTI_SPACE_RE.sub(" ", raw_line).strip()
        lines.append(line)

    normalized = "\n".join(lines)
    normalized = EXCESS_NEWLINES_RE.sub("\n\n", normalized)
    return normalized.strip()


def detect_repeated_lines(
    pages: list[ExtractedPage],
    min_pages: int = 3,
    min_page_ratio: float = 0.6,
    max_line_length: int = 120,
) -> set[str]:
    """Identify short boilerplate lines (headers/footers) repeated across pages."""
    if len(pages) < min_pages:
        return set()

    page_counts: Counter[str] = Counter()
    for page in pages:
        seen_on_page: set[str] = set()
        for raw_line in page.text.splitlines():
            line = raw_line.strip()
            if not line or len(line) > max_line_length:
                continue
            if line not in seen_on_page:
                seen_on_page.add(line)
                page_counts[line] += 1

    threshold = max(min_pages, int(len(pages) * min_page_ratio))
    return {line for line, count in page_counts.items() if count >= threshold}


def clean_pages(
    pages: list[ExtractedPage],
    strip_boilerplate: bool = True,
    strip_page_numbers: bool = True,
) -> list[ExtractedPage]:
    """Clean all pages, optionally stripping repeated headers/footers and page numbers."""
    pre_cleaned = [
        ExtractedPage(page_number=page.page_number, text=clean_page_text(page.text))
        for page in pages
    ]

    repeated = detect_repeated_lines(pre_cleaned) if strip_boilerplate else set()

    final_pages: list[ExtractedPage] = []
    for page in pre_cleaned:
        kept_lines: list[str] = []
        for line in page.text.splitlines():
            stripped = line.strip()
            if stripped and stripped in repeated:
                continue
            if strip_page_numbers and len(pre_cleaned) >= 2 and PAGE_NUMBER_LINE_RE.match(stripped):
                continue
            kept_lines.append(line)

        text = EXCESS_NEWLINES_RE.sub("\n\n", "\n".join(kept_lines)).strip()
        final_pages.append(ExtractedPage(page_number=page.page_number, text=text))

    return final_pages
