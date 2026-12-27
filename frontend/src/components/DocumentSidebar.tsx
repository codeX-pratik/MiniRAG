import { useRef, useState } from "react";
import { formatBytes } from "../api";
import type { DocumentRecord } from "../types";
import { BrandMark } from "./Navbar";

interface DocumentSidebarProps {
  documents: DocumentRecord[];
  selectedDocIds: string[];
  uploading: boolean;
  uploadProgress: number | null;
  maxDocuments: number;
  uploadError: string | null;
  onToggleSelect: (id: string) => void;
  onClearSelection: () => void;
  onUpload: (file: File) => void;
  onDelete: (id: string) => void;
  onInspectChunks: (doc: DocumentRecord) => void;
  onClearError: () => void;
  onBackHome: () => void;
  onCloseMobile?: () => void;
}

export function DocumentSidebar({
  documents,
  selectedDocIds,
  uploading,
  uploadProgress,
  maxDocuments,
  uploadError,
  onToggleSelect,
  onClearSelection,
  onUpload,
  onDelete,
  onInspectChunks,
  onClearError,
  onBackHome,
  onCloseMobile,
}: DocumentSidebarProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const handleFile = (file: File | undefined) => {
    if (!file) return;
    onUpload(file);
  };

  const quotaReached = documents.length >= maxDocuments;
  const uploadStatusLabel = uploading
    ? uploadProgress !== null && uploadProgress < 100
      ? `Uploading ${uploadProgress}%...`
      : "Indexing document..."
    : quotaReached
      ? `Quota reached (${documents.length}/${maxDocuments})`
      : "+ Upload PDF or TXT";

  return (
    <aside className="flex h-full w-72 shrink-0 flex-col border-r border-[var(--border)] bg-[var(--surface)]">
      {/* Brand header */}
      <div className="flex h-14 items-center justify-between border-b border-[var(--border)] px-4">
        <button
          type="button"
          onClick={onBackHome}
          className="flex cursor-pointer items-center gap-2 text-[var(--text)] transition hover:opacity-80"
          title="Back to overview"
        >
          <BrandMark />
          <span className="font-editorial text-[18px] tracking-tight">MiniRAG</span>
        </button>

        {onCloseMobile ? (
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close library"
            className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-md border border-[var(--border)] text-[var(--text-muted)] lg:hidden"
          >
            ×
          </button>
        ) : (
          <button
            type="button"
            onClick={onBackHome}
            className="cursor-pointer font-mono-tech text-[10px] text-[var(--text-subtle)] transition hover:text-[var(--text)]"
          >
            Overview
          </button>
        )}
      </div>

      {/* Clean upload zone */}
      <div className="p-3">
        <button
          type="button"
          disabled={uploading || quotaReached}
          onDragOver={(e) => {
            e.preventDefault();
            if (!quotaReached) setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            if (!quotaReached) handleFile(e.dataTransfer.files[0]);
          }}
          onClick={() => inputRef.current?.click()}
          className={`flex w-full cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed px-3 py-3.5 text-center transition disabled:cursor-not-allowed disabled:opacity-65 ${
            dragging
              ? "border-[var(--accent)] bg-[var(--accent-soft)]"
              : "border-[var(--border-strong)] bg-[var(--bg)] hover:border-[var(--accent)]"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,.txt"
            className="hidden"
            onChange={(e) => {
              handleFile(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          <span className="text-xs font-semibold text-[var(--text)]">{uploadStatusLabel}</span>
          <span className="mt-0.5 font-mono-tech text-[10px] text-[var(--text-subtle)]">
            Drag &amp; drop · Max 20 MB · {documents.length}/{maxDocuments} docs
          </span>
          {uploading && (
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[var(--border)]">
              {uploadProgress !== null && uploadProgress < 100 ? (
                <div
                  className="h-full rounded-full bg-[var(--accent)] transition-all duration-150"
                  style={{ width: `${uploadProgress}%` }}
                />
              ) : (
                <div className="skeleton-line h-full w-full rounded-full" />
              )}
            </div>
          )}
        </button>

        {uploadError && (
          <div className="animate-page-in mt-2 flex items-start justify-between gap-2 rounded-lg border border-[var(--danger)]/35 bg-[var(--danger-soft)] px-3 py-2 text-[11px] leading-snug text-[var(--danger)]">
            <span>{uploadError}</span>
            <button
              type="button"
              onClick={onClearError}
              className="shrink-0 cursor-pointer font-bold hover:opacity-70"
              aria-label="Dismiss upload error"
            >
              ×
            </button>
          </div>
        )}
      </div>

      {/* Library header */}
      <div className="flex items-center justify-between px-4 pb-2">
        <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-[var(--text-subtle)]">
          Documents ({documents.length}/{maxDocuments})
        </span>
        {selectedDocIds.length > 0 && (
          <button
            type="button"
            onClick={onClearSelection}
            className="cursor-pointer font-mono-tech text-[10px] font-medium text-[var(--accent)] hover:underline"
          >
            Clear filter ({selectedDocIds.length})
          </button>
        )}
      </div>

      {/* Document rows */}
      <div className="flex-1 space-y-1.5 overflow-y-auto px-3 pb-4">
        {documents.length === 0 ? (
          <div className="rounded-xl border border-[var(--border)] bg-[var(--bg)] px-4 py-6 text-center">
            <p className="text-xs font-medium text-[var(--text)]">Library is empty</p>
            <p className="mt-1 text-[11px] leading-relaxed text-[var(--text-subtle)]">
              Upload a text-searchable PDF or TXT file to start searching.
            </p>
          </div>
        ) : (
          documents.map((doc) => {
            const selected = selectedDocIds.includes(doc.id);
            return (
              <div
                key={doc.id}
                className={`group rounded-xl border p-2.5 transition ${
                  selected
                    ? "border-[var(--accent)] bg-[var(--accent-soft)]/45"
                    : "border-[var(--border)] bg-[var(--bg)] hover:border-[var(--border-strong)]"
                }`}
              >
                <div className="flex items-start gap-2.5">
                  <input
                    type="checkbox"
                    checked={selected}
                    onChange={() => onToggleSelect(doc.id)}
                    aria-label={`Search only ${doc.filename}`}
                    title="Check to filter search to this file"
                    className="mt-0.5 cursor-pointer accent-[var(--accent)]"
                  />
                  <div className="min-w-0 flex-1">
                    <p
                      className="truncate text-xs font-medium text-[var(--text)]"
                      title={doc.filename}
                    >
                      {doc.filename}
                    </p>
                    <p className="mt-0.5 font-mono-tech text-[10px] text-[var(--text-subtle)]">
                      {doc.page_count}p · {doc.chunk_count} chunks · {formatBytes(doc.file_size_bytes)}
                    </p>
                  </div>
                </div>

                <div className="mt-2 flex items-center justify-between pl-6">
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono-tech text-[9px] font-semibold uppercase ${
                      doc.status === "ready"
                        ? "bg-[var(--success-soft)] text-[var(--success)]"
                        : doc.status === "failed"
                        ? "bg-[var(--danger-soft)] text-[var(--danger)]"
                        : "bg-[var(--warning-soft)] text-[var(--warning)]"
                    }`}
                  >
                    {doc.status}
                  </span>
                  <div className="flex items-center gap-2.5 font-mono-tech text-[10px]">
                    <button
                      type="button"
                      onClick={() => onInspectChunks(doc)}
                      className="cursor-pointer text-[var(--text-muted)] transition hover:text-[var(--accent)]"
                    >
                      View
                    </button>
                    <button
                      type="button"
                      onClick={() => onDelete(doc.id)}
                      className="cursor-pointer text-[var(--text-subtle)] transition hover:text-[var(--danger)]"
                    >
                      Delete
                    </button>
                  </div>
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
