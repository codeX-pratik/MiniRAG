"""Tests for Milestone 2: text cleaning and custom chunking."""

from __future__ import annotations

import logging

import pytest

from backend.core.chunker import chunk_pages, estimate_tokens
from backend.core.text_cleaner import clean_page_text, clean_pages, detect_repeated_lines
from backend.models import ExtractedPage


class TestTextCleaner:
    """Text normalization and boilerplate stripping tests."""

    def test_clean_page_text_fixes_hyphens_and_whitespace(self) -> None:
        raw = "Hello\u00a0\u00a0world!\r\nThis is retrie-\nval\n\n\n\nNext para.   "
        cleaned = clean_page_text(raw)
        assert "retrieval" in cleaned
        assert "\u00a0" not in cleaned
        assert "\n\n\n" not in cleaned
        assert cleaned.endswith("Next para.")

    def test_detect_repeated_lines_finds_headers_and_footers(self) -> None:
        pages = [
            ExtractedPage(page_number=1, text="Confidential Corp\nUnique body one.\nFooter Text"),
            ExtractedPage(page_number=2, text="Confidential Corp\nUnique body two.\nFooter Text"),
            ExtractedPage(page_number=3, text="Confidential Corp\nUnique body three.\nFooter Text"),
        ]
        repeated = detect_repeated_lines(pages)
        assert "Confidential Corp" in repeated
        assert "Footer Text" in repeated
        assert "Unique body one." not in repeated

    def test_clean_pages_strips_boilerplate_and_bare_page_numbers(self) -> None:
        pages = [
            ExtractedPage(page_number=1, text="Header\nBody alpha.\nPage 1 of 3"),
            ExtractedPage(page_number=2, text="Header\nBody beta.\nPage 2 of 3"),
            ExtractedPage(page_number=3, text="Header\nBody gamma.\nPage 3 of 3"),
        ]
        cleaned = clean_pages(pages)
        assert cleaned[0].text == "Body alpha."
        assert cleaned[1].text == "Body beta."
        assert cleaned[2].text == "Body gamma."


class TestChunker:
    """Word-based chunking, overlap, cross-page metadata, and deduplication tests."""

    def test_invalid_parameters_raise_value_error(self) -> None:
        page = [ExtractedPage(page_number=1, text="one two three")]
        with pytest.raises(ValueError):
            chunk_pages("d1", "a.txt", page, chunk_size_words=0, overlap_words=0)
        with pytest.raises(ValueError):
            chunk_pages("d1", "a.txt", page, chunk_size_words=10, overlap_words=10)

    def test_chunk_size_and_overlap_preserved(self) -> None:
        words = [f"w{i}" for i in range(100)]
        pages = [ExtractedPage(page_number=1, text=" ".join(words))]
        chunks = chunk_pages(
            "doc-1",
            "test.txt",
            pages,
            chunk_size_words=40,
            overlap_words=10,
            prefer_sentence_boundaries=False,
        )
        assert len(chunks) == 3
        assert chunks[0].word_count == 40
        assert chunks[1].word_count == 40
        assert chunks[2].word_count == 40
        # Last 10 words of chunk 0 equal first 10 words of chunk 1
        assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]
        assert chunks[0].chunking_config == "w40_o10"

    def test_cross_page_metadata_tracks_page_start_and_end(self) -> None:
        p1 = " ".join(f"p1w{i}" for i in range(25))
        p2 = " ".join(f"p2w{i}" for i in range(25))
        pages = [
            ExtractedPage(page_number=1, text=p1),
            ExtractedPage(page_number=2, text=p2),
        ]
        chunks = chunk_pages(
            "doc-2",
            "multi.pdf",
            pages,
            chunk_size_words=40,
            overlap_words=10,
            prefer_sentence_boundaries=False,
        )
        assert chunks[0].page_start == 1
        assert chunks[0].page_end == 2
        assert chunks[1].page_start == 2
        assert chunks[1].page_end == 2

    def test_duplicate_chunks_are_prevented(self) -> None:
        # 18 words with size=10, overlap=2 produces windows [0:10] and [8:18] (identical).
        repeated = " ".join(["same"] * 18)
        pages = [ExtractedPage(page_number=1, text=repeated)]
        chunks = chunk_pages(
            "doc-3",
            "dup.txt",
            pages,
            chunk_size_words=10,
            overlap_words=2,
            prefer_sentence_boundaries=False,
        )
        # Only one unique chunk hash should remain
        assert len(chunks) == 1
        assert chunks[0].word_count == 10

    def test_logs_warning_when_exceeding_model_token_limit(self, caplog: pytest.LogCaptureFixture) -> None:
        text = " ".join(f"word{i}" for i in range(260))
        pages = [ExtractedPage(page_number=1, text=text)]
        assert estimate_tokens(260) > 256
        with caplog.at_level(logging.WARNING):
            chunks = chunk_pages(
                "doc-4",
                "big.txt",
                pages,
                chunk_size_words=260,
                overlap_words=0,
                max_model_tokens=256,
            )
        assert len(chunks) == 1
        assert "exceed estimated 256-token" in caplog.text
