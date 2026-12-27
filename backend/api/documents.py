"""Document management endpoints: upload, list, detail, chunks, and delete."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse

from backend.api.deps import check_rate_limit, get_service, resolve_workspace_id
from backend.core.service import MiniRAGService
from backend.exceptions import (
    DocumentProcessingError,
    DuplicateDocumentError,
    EmbeddingModelMismatchError,
    EmptyDocumentError,
    FileTooLargeError,
    ProviderError,
    ScannedPDFError,
    UnsupportedFileTypeError,
    WorkspaceQuotaError,
)
from backend.models import Chunk, DocumentRecord

router = APIRouter(prefix="/api/documents", tags=["documents"])

READ_CHUNK_BYTES = 64 * 1024
ALLOWED_CONTENT_TYPES = {
    "",
    "application/pdf",
    "text/plain",
    "application/octet-stream",
}


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file incrementally and stop immediately if it exceeds max_bytes."""
    buffer = bytearray()
    while True:
        chunk = await upload.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            max_mb = max_bytes / (1024 * 1024)
            raise FileTooLargeError(
                f"Uploaded file exceeds the maximum allowed size ({max_mb:.0f} MB)."
            )
    return bytes(buffer)


@router.post("/upload", response_model=DocumentRecord, status_code=status.HTTP_201_CREATED)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    workspace_id: str = Depends(resolve_workspace_id),
    service: MiniRAGService = Depends(get_service),
) -> DocumentRecord:
    """Upload, validate, chunk, embed, and store a PDF or TXT document."""
    check_rate_limit(request, "upload", workspace_id)
    settings = request.app.state.settings
    filename = file.filename or ""
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported MIME type '{content_type}'. Upload a PDF or TXT file.",
        )
    try:
        raw_bytes = await _read_upload_bounded(file, max_bytes=settings.max_upload_bytes)
        return service.ingest_bytes(
            data=raw_bytes,
            filename=filename,
            workspace_id=workspace_id,
        )
    except FileTooLargeError as exc:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)) from exc
    except UnsupportedFileTypeError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except (DuplicateDocumentError, WorkspaceQuotaError, EmbeddingModelMismatchError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (EmptyDocumentError, ScannedPDFError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except DocumentProcessingError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    finally:
        await file.close()


@router.get("", response_model=list[DocumentRecord])
def list_documents(
    workspace_id: str = Depends(resolve_workspace_id),
    service: MiniRAGService = Depends(get_service),
) -> list[DocumentRecord]:
    """List indexed documents inside the caller's workspace."""
    return service.list_documents(workspace_id=workspace_id)


@router.get("/{document_id}", response_model=DocumentRecord)
def get_document(
    document_id: str,
    workspace_id: str = Depends(resolve_workspace_id),
    service: MiniRAGService = Depends(get_service),
) -> DocumentRecord:
    """Retrieve metadata and indexing status for a single document."""
    record = service.get_document(document_id, workspace_id=workspace_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return record


@router.get("/{document_id}/chunks", response_model=list[Chunk])
def get_document_chunks(
    document_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    workspace_id: str = Depends(resolve_workspace_id),
    service: MiniRAGService = Depends(get_service),
) -> list[Chunk]:
    """Inspect stored chunks and page provenance for a document."""
    if service.get_document(document_id, workspace_id=workspace_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return service.get_document_chunks(
        document_id,
        limit=limit,
        offset=offset,
        workspace_id=workspace_id,
    )


@router.get("/{document_id}/file")
def get_document_file(
    document_id: str,
    workspace_id: str = Depends(resolve_workspace_id),
    service: MiniRAGService = Depends(get_service),
) -> FileResponse:
    """Stream the original uploaded PDF/TXT for an owned document."""
    resolved = service.get_document_file_path(document_id, workspace_id=workspace_id)
    if resolved is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source file not found.")
    path, filename, file_type = resolved
    media_type = "application/pdf" if file_type == "pdf" else "text/plain; charset=utf-8"
    return FileResponse(
        path=path,
        media_type=media_type,
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
def delete_document(
    document_id: str,
    workspace_id: str = Depends(resolve_workspace_id),
    service: MiniRAGService = Depends(get_service),
) -> dict[str, str | bool]:
    """Delete a document and cascade-delete all associated chunks, vectors, and file."""
    deleted = service.delete_document(document_id, workspace_id=workspace_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return {"deleted": True, "document_id": document_id}
