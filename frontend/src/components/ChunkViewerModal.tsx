import { useEffect, useRef, useState } from "react";
import { formatPages, openDocumentFile } from "../api";
import type { Chunk, DocumentRecord } from "../types";

interface ChunkViewerModalProps {
  doc: DocumentRecord;
  chunks: Chunk[];
  loading: boolean;
  highlightChunkId?: string | null;
  onClose: () => void;
}

export function ChunkViewerModal({
  doc,
  chunks,
  loading,
  highlightChunkId,
  onClose,
}: ChunkViewerModalProps) {
  const highlightedRef = useRef<HTMLDivElement | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);

  useEffect(() => {
    if (!loading && highlightChunkId && highlightedRef.current) {
      highlightedRef.current.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [loading, highlightChunkId, chunks]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4 backdrop-blur-[2px] sm:p-6"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-label={`Source passages for ${doc.filename}`}
        className="animate-page-in flex max-h-[85vh] w-full max-w-3xl flex-col rounded-xl border border-[var(--border-strong)] bg-[var(--surface)] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-[var(--border)] px-5 py-4">
          <div className="min-w-0">
            <h3 className="truncate text-sm font-semibold text-[var(--text)]">{doc.filename}</h3>
            <p className="mt-0.5 font-mono-tech text-[11px] text-[var(--text-muted)]">
              {doc.page_count} page(s) · {doc.chunk_count} chunk(s) · {doc.embedding_model}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="cursor-pointer rounded-md border border-[var(--border)] bg-[var(--bg)] px-3 py-1 text-xs font-medium text-[var(--text-muted)] transition hover:text-[var(--text)]"
          >
            Close
          </button>
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto bg-[var(--bg)] p-5">
          {fileError && (
            <div className="rounded-lg border border-[var(--warning)]/35 bg-[var(--warning-soft)] px-3 py-2 text-xs text-[var(--warning)]">
              {fileError}
            </div>
          )}
          {loading ? (
            <div className="space-y-3">
              {[0, 1, 2].map((i) => (
                <div
                  key={i}
                  className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4"
                >
                  <div className="skeleton-line h-3 w-40 rounded" />
                  <div className="skeleton-line mt-3 h-2.5 w-full rounded" />
                  <div className="skeleton-line mt-2 h-2.5 w-4/5 rounded" />
                </div>
              ))}
            </div>
          ) : chunks.length === 0 ? (
            <p className="text-center text-xs text-[var(--text-muted)]">
              No chunks found for this document.
            </p>
          ) : (
            chunks.map((chunk) => {
              const isHighlighted = highlightChunkId === chunk.id;
              return (
                <div
                  key={chunk.id}
                  ref={isHighlighted ? highlightedRef : null}
                  className={`rounded-lg border p-4 transition ${
                    isHighlighted
                      ? "border-[var(--accent)] bg-[var(--accent-soft)]/35 ring-1 ring-[var(--accent)]/30"
                      : "border-[var(--border)] bg-[var(--surface)]"
                  }`}
                >
                  <div className="mb-2 flex flex-wrap items-center gap-2 font-mono-tech text-[10px] text-[var(--text-muted)]">
                    <span
                      className={`rounded px-2 py-0.5 ${
                        isHighlighted
                          ? "bg-[var(--accent)] text-white"
                          : "bg-[var(--accent-soft)] text-[var(--accent)]"
                      }`}
                    >
                      Chunk #{chunk.chunk_index}
                      {isHighlighted ? " · cited" : ""}
                    </span>
                    <span>{formatPages(chunk.page_start, chunk.page_end)}</span>
                    <span>{chunk.word_count} words</span>
                    <span>~{chunk.token_estimate} tokens</span>
                    <span className="text-[var(--text-subtle)]">{chunk.chunking_config}</span>
                    {doc.file_type === "pdf" && (
                      <button
                        type="button"
                        onClick={async () => {
                          setFileError(null);
                          try {
                            await openDocumentFile(doc.id, chunk.page_start);
                          } catch (err) {
                            setFileError(
                              err instanceof Error
                                ? err.message
                                : "Original source file is not available for this document."
                            );
                          }
                        }}
                        className="ml-auto cursor-pointer rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-0.5 text-[10px] text-[var(--accent)] transition hover:border-[var(--accent)]"
                      >
                        Open PDF p.{chunk.page_start} ↗
                      </button>
                    )}
                  </div>
                  <p className="whitespace-pre-wrap text-xs leading-relaxed text-[var(--text)]">
                    {chunk.text}
                  </p>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
