"""Unit and integration tests for Milestone 1: config & document extraction."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.config import Settings
from backend.core.document_processor import (
    compute_sha256,
    detect_file_type,
    process_document_bytes,
    process_document_path,
    sanitize_filename,
    validate_file_size,
)
from backend.exceptions import (
    DocumentProcessingError,
    EmptyDocumentError,
    FileTooLargeError,
    ScannedPDFError,
    UnsupportedFileTypeError,
)


class TestConfig:
    """Settings validation tests."""

    def test_defaults_aligned_to_production_config(self) -> None:
        settings = Settings()
        assert settings.chunk_size_words == 160
        assert settings.chunk_overlap_words == 32
        assert settings.max_upload_bytes == 20 * 1024 * 1024
        assert settings.embedding_provider == "gemini"
        assert settings.embedding_dim == 768
        assert settings.llm_provider == "groq"

    def test_overlap_must_be_less_than_chunk_size(self) -> None:
        with pytest.raises(ValidationError):
            Settings(chunk_size_words=100, chunk_overlap_words=100)

    def test_parse_origins_strips_trailing_slashes(self) -> None:
        from backend.config import _parse_origins

        assert _parse_origins("https://app.vercel.app/, http://localhost:5173/ ") == [
            "https://app.vercel.app",
            "http://localhost:5173",
        ]


class TestValidationHelpers:
    """Filename, type, size, and hash helper tests."""

    def test_sanitize_filename_strips_paths_and_bad_chars(self) -> None:
        assert sanitize_filename("../../secret/my report (v1)!.pdf") == "my report _v1_.pdf"

    def test_sanitize_filename_rejects_empty(self) -> None:
        with pytest.raises(UnsupportedFileTypeError):
            sanitize_filename("   ")

    def test_detect_file_type_supported(self) -> None:
        assert detect_file_type("notes.PDF") == "pdf"
        assert detect_file_type("readme.txt") == "txt"

    def test_detect_file_type_rejects_unsupported(self) -> None:
        with pytest.raises(UnsupportedFileTypeError):
            detect_file_type("slides.docx")
        with pytest.raises(UnsupportedFileTypeError):
            detect_file_type("noextension")

    def test_validate_file_size_boundaries(self) -> None:
        validate_file_size(1, max_bytes=100)
        validate_file_size(100, max_bytes=100)

        with pytest.raises(EmptyDocumentError):
            validate_file_size(0, max_bytes=100)
        with pytest.raises(FileTooLargeError):
            validate_file_size(101, max_bytes=100)

    def test_compute_sha256_is_deterministic(self) -> None:
        digest_a = compute_sha256(b"minirag")
        digest_b = compute_sha256(b"minirag")
        digest_c = compute_sha256(b"minirag!")
        assert digest_a == digest_b
        assert digest_a != digest_c
        assert len(digest_a) == 64


class TestTxtExtraction:
    """Plain-text document extraction tests."""

    def test_extracts_utf8_bom_txt(self) -> None:
        raw = "\ufeffHello MiniRAG!\nSecond line.".encode("utf-8")
        doc = process_document_bytes(raw, "guide.txt")
        assert doc.file_type == "txt"
        assert doc.filename == "guide.txt"
        assert doc.page_count == 1
        assert doc.pages[0].page_number == 1
        assert doc.pages[0].text.startswith("Hello MiniRAG!")
        assert doc.file_size_bytes == len(raw)

    def test_rejects_whitespace_only_txt(self) -> None:
        with pytest.raises(EmptyDocumentError):
            process_document_bytes(b"   \n\t  ", "blank.txt")

    def test_process_document_path_reads_file(self, tmp_path: Path) -> None:
        sample = tmp_path / "sample.txt"
        sample.write_text("RAG keeps answers grounded.", encoding="utf-8")
        doc = process_document_path(sample)
        assert doc.filename == "sample.txt"
        assert "grounded" in doc.pages[0].text

    def test_process_document_path_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(DocumentProcessingError):
            process_document_path(tmp_path / "does_not_exist.txt")

    def test_rejects_spoofed_pdf_magic_bytes(self) -> None:
        with pytest.raises(UnsupportedFileTypeError, match="PDF signature"):
            process_document_bytes(b"not really a pdf", "fake.pdf")


class TestPdfExtraction:
    """Real PyMuPDF PDF extraction tests (skipped if pymupdf is not installed)."""

    def test_extracts_multipage_pdf_with_page_numbers(self) -> None:
        pymupdf = pytest.importorskip("pymupdf")
        pdf = pymupdf.open()
        page1 = pdf.new_page()
        page1.insert_text((72, 72), "Page one content about embeddings.")
        page2 = pdf.new_page()
        page2.insert_text((72, 72), "Page two content about cosine similarity.")
        pdf_bytes = pdf.tobytes()
        pdf.close()

        doc = process_document_bytes(pdf_bytes, "notes.pdf")
        assert doc.file_type == "pdf"
        assert doc.page_count == 2
        assert doc.pages[0].page_number == 1
        assert "embeddings" in doc.pages[0].text
        assert doc.pages[1].page_number == 2
        assert "cosine similarity" in doc.pages[1].text

    def test_rejects_blank_pdf_without_images(self) -> None:
        pymupdf = pytest.importorskip("pymupdf")
        pdf = pymupdf.open()
        pdf.new_page()
        pdf_bytes = pdf.tobytes()
        pdf.close()

        with pytest.raises(EmptyDocumentError):
            process_document_bytes(pdf_bytes, "empty.pdf")

    def test_detects_scanned_image_only_pdf(self) -> None:
        pymupdf = pytest.importorskip("pymupdf")
        # Create a minimal 10x10 white PNG pixel map using PyMuPDF
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
        pix.clear_with(255)
        img_bytes = pix.tobytes("png")

        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_image(pymupdf.Rect(10, 10, 100, 100), stream=img_bytes)
        pdf_bytes = pdf.tobytes()
        pdf.close()

        with pytest.raises(ScannedPDFError, match="OCR is not supported"):
            process_document_bytes(pdf_bytes, "scan.pdf")
