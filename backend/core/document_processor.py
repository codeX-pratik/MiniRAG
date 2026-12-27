"""Document validation and text extraction for PDF and TXT files.

Extracts raw text while preserving 1-based page metadata, computes SHA-256
content hashes for deduplication, validates file signatures (%PDF-), and
reports empty or scanned (image-only) PDFs clearly.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from backend.exceptions import (
    DocumentProcessingError,
    EmptyDocumentError,
    FileTooLargeError,
    ScannedPDFError,
    UnsupportedFileTypeError,
)
from backend.logging_config import get_logger
from backend.models import ExtractedDocument, ExtractedPage, FileType

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS: dict[str, FileType] = {
    ".pdf": "pdf",
    ".txt": "txt",
}
PDF_MAGIC_BYTES = b"%PDF-"
DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_PDF_PAGES = 200
UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\- ]+")


def sanitize_filename(raw_filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    basename = Path(raw_filename).name.strip()
    cleaned = UNSAFE_FILENAME_RE.sub("_", basename).strip(" ._")
    if not cleaned:
        raise UnsupportedFileTypeError("Filename is empty or contains only invalid characters.")
    return cleaned


def compute_sha256(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def detect_file_type(filename: str) -> FileType:
    """Validate and return the normalized file type from filename extension."""
    suffix = Path(filename).suffix.lower()
    file_type = SUPPORTED_EXTENSIONS.get(suffix)
    if file_type is None:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{suffix or '(none)'}'. Supported types: {supported}."
        )
    return file_type


def validate_file_size(size_bytes: int, max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES) -> None:
    """Reject empty files and files exceeding the configured byte limit."""
    if size_bytes <= 0:
        raise EmptyDocumentError("Uploaded file is empty (0 bytes).")
    if size_bytes > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        actual_mb = size_bytes / (1024 * 1024)
        raise FileTooLargeError(
            f"File size ({actual_mb:.2f} MB) exceeds the maximum allowed size ({max_mb:.0f} MB)."
        )


def _decode_txt_bytes(data: bytes) -> str:
    """Decode plain-text bytes safely (UTF-8 with BOM first, then Latin-1 fallback)."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return data.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise DocumentProcessingError(f"Failed to decode text file: {exc}") from exc


def extract_txt(data: bytes, filename: str) -> list[ExtractedPage]:
    """Extract text from a TXT file as a single page (page_number=1)."""
    text = _decode_txt_bytes(data)
    if not text.strip():
        raise EmptyDocumentError(f"Text document '{filename}' contains no readable text.")
    return [ExtractedPage(page_number=1, text=text)]


def _import_pymupdf():
    """Import PyMuPDF lazily so pure validation/TXT paths work without it."""
    try:
        import pymupdf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DocumentProcessingError(
            "PyMuPDF is required for PDF extraction. Install it with: pip install pymupdf"
        ) from exc
    return pymupdf


def extract_pdf(
    data: bytes,
    filename: str,
    max_pages: int = DEFAULT_MAX_PDF_PAGES,
) -> list[ExtractedPage]:
    """Extract page-by-page text from a PDF using PyMuPDF.

    Preserves 1-based page numbers. Raises EmptyDocumentError if the PDF has
    no pages, DocumentProcessingError if page count exceeds ``max_pages``, and
    ScannedPDFError if pages exist with embedded images (or no text layer) so
    OCR requirements are reported explicitly.
    """
    if not data.startswith(PDF_MAGIC_BYTES):
        raise UnsupportedFileTypeError(
            f"File '{filename}' has a .pdf extension but does not have a valid PDF signature."
        )

    pymupdf = _import_pymupdf()

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DocumentProcessingError(f"Failed to open PDF '{filename}': {exc}") from exc

    try:
        if doc.page_count == 0:
            raise EmptyDocumentError(f"PDF '{filename}' contains 0 pages.")
        if doc.page_count > max_pages:
            raise DocumentProcessingError(
                f"PDF '{filename}' has {doc.page_count} pages, exceeding the maximum allowed ({max_pages})."
            )

        pages: list[ExtractedPage] = []
        has_images = False
        total_non_ws_chars = 0

        for index in range(doc.page_count):
            page = doc.load_page(index)
            text = page.get_text("text") or ""
            stripped_len = len(text.strip())
            total_non_ws_chars += stripped_len

            if stripped_len == 0 and page.get_images(full=False):
                has_images = True

            pages.append(ExtractedPage(page_number=index + 1, text=text))

        if total_non_ws_chars == 0:
            if has_images:
                raise ScannedPDFError(
                    f"PDF '{filename}' appears to be scanned/image-only (no embedded text layer). "
                    "OCR is not supported in this version; please upload a text-searchable PDF."
                )
            raise EmptyDocumentError(
                f"PDF '{filename}' contains {doc.page_count} page(s) with no extractable text."
            )

        return pages
    finally:
        doc.close()


def process_document_bytes(
    data: bytes,
    raw_filename: str,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES,
) -> ExtractedDocument:
    """Validate and extract a PDF or TXT document from raw bytes."""
    filename = sanitize_filename(raw_filename)
    file_type = detect_file_type(filename)
    validate_file_size(len(data), max_bytes=max_bytes)

    sha256 = compute_sha256(data)
    logger.info(
        "Processing document filename=%s type=%s size_bytes=%d sha256=%s",
        filename,
        file_type,
        len(data),
        sha256[:12],
    )

    if file_type == "pdf":
        pages = extract_pdf(data, filename, max_pages=max_pdf_pages)
    else:
        pages = extract_txt(data, filename)

    extracted = ExtractedDocument(
        filename=filename,
        file_type=file_type,
        file_size_bytes=len(data),
        sha256=sha256,
        page_count=len(pages),
        pages=pages,
    )
    logger.info(
        "Extracted document filename=%s pages=%d sha256=%s",
        extracted.filename,
        extracted.page_count,
        extracted.sha256[:12],
    )
    return extracted


def process_document_path(
    file_path: Path,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> ExtractedDocument:
    """Validate and extract a PDF or TXT document from a local filesystem path."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DocumentProcessingError(f"File not found: {path}")

    size_bytes = path.stat().st_size
    validate_file_size(size_bytes, max_bytes=max_bytes)
    data = path.read_bytes()
    return process_document_bytes(data=data, raw_filename=path.name, max_bytes=max_bytes)
