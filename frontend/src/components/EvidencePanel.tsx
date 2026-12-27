import { formatPages } from "../api";
import type { SearchResult } from "../types";
import { InfoTooltip, LearnMorePanel } from "./guidance/Guidance";

interface EvidencePanelProps {
  chunks: SearchResult[];
  invalidCitations: string[];
  query: string | null;
  highlightedLabel?: string | null;
  onSelectLabel?: (label: string) => void;
  onOpenSource?: (chunk: SearchResult["chunk"]) => void;
  onCloseMobile?: () => void;
}

export function EvidencePanel({
  chunks,
  invalidCitations,
  query,
  highlightedLabel,
  onSelectLabel,
  onOpenSource,
  onCloseMobile,
}: EvidencePanelProps) {
  const selectedIndex = chunks.findIndex(
    (item, idx) => (item.citation_label ?? `C${idx + 1}`) === highlightedLabel
  );
  const selectedItem = selectedIndex >= 0 ? chunks[selectedIndex] : null;

  return (
    <aside className="flex h-full w-80 shrink-0 flex-col border-l border-[var(--border)] bg-[var(--surface)]">
      <div className="flex h-14 items-center justify-between border-b border-[var(--border)] px-4">
        <div className="min-w-0">
          <h2 className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-[var(--text)]">
            Sources ({chunks.length})
          </h2>
          {query && (
            <p className="mt-0.5 truncate text-[11px] text-[var(--text-subtle)]" title={query}>
              {query}
            </p>
          )}
        </div>
        {onCloseMobile && (
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close sources panel"
            className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-md border border-[var(--border)] text-[var(--text-muted)] xl:hidden"
          >
            ×
          </button>
        )}
      </div>

      <div className="flex-1 space-y-2.5 overflow-y-auto p-3">
        {invalidCitations.length > 0 && (
          <div className="rounded-lg border border-[var(--danger)]/35 bg-[var(--danger-soft)] p-2.5 text-[11px] text-[var(--danger)]">
            Unverified tag(s): <span className="font-mono-tech font-semibold">{invalidCitations.join(", ")}</span>
          </div>
        )}

        {selectedItem && (
          <div className="animate-page-in rounded-xl border border-[var(--accent)]/50 bg-[var(--accent-soft)]/40 p-3 text-[11px]">
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono-tech text-[10px] font-semibold text-[var(--accent)]">
                [{highlightedLabel}] Rank #{selectedIndex + 1}
              </span>
              {onOpenSource && (
                <button
                  type="button"
                  onClick={() => onOpenSource(selectedItem.chunk)}
                  className="cursor-pointer font-mono-tech text-[10px] font-medium text-[var(--text)] underline decoration-[var(--accent)] underline-offset-2 hover:text-[var(--accent)]"
                >
                  Open full page
                </button>
              )}
            </div>
            <p className="mt-1 text-[var(--text-muted)]">
              {selectedItem.chunk.filename} ·{" "}
              {formatPages(selectedItem.chunk.page_start, selectedItem.chunk.page_end)} ·{" "}
              <span className="uppercase">{selectedItem.retrieval_mode}</span>{" "}
              {selectedItem.score.toFixed(3)}
            </p>
          </div>
        )}

        {chunks.length === 0 ? (
          <div className="rounded-xl border border-[var(--border)] bg-[var(--bg)] px-4 py-8 text-center">
            <p className="text-xs font-medium text-[var(--text)]">No passages yet</p>
            <p className="mt-1 text-[11px] leading-relaxed text-[var(--text-subtle)]">
              Ask a question to inspect matched chunks, page ranges, and relevance scores.
            </p>
          </div>
        ) : (
          chunks.map((item, idx) => {
            const label = item.citation_label ?? `C${idx + 1}`;
            const active = highlightedLabel === label;
            const barWidth =
              item.retrieval_mode === "dense"
                ? Math.max(0, Math.min(100, Math.round(item.score * 100)))
                : item.retrieval_mode === "hybrid"
                ? Math.max(0, Math.min(100, Math.round((item.score / 0.04) * 100)))
                : Math.max(0, Math.min(100, Math.round((item.score / 10) * 100)));

            return (
              <div
                key={`${item.chunk.id}-${idx}`}
                onClick={() => onSelectLabel?.(label)}
                className={`cursor-pointer rounded-xl border p-3 transition ${
                  active
                    ? "border-[var(--accent)] bg-[var(--accent-soft)]/35"
                    : "border-[var(--border)] bg-[var(--bg)] hover:border-[var(--border-strong)]"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono-tech text-[10px] font-semibold ${
                      active
                        ? "bg-[var(--accent)] text-white"
                        : "bg-[var(--accent-soft)] text-[var(--accent)]"
                    }`}
                  >
                    [{label}]
                  </span>
                  <span className="font-mono-tech text-[10px] uppercase text-[var(--text-subtle)]">
                    {item.retrieval_mode}
                  </span>
                  <span className="ml-auto inline-flex items-center gap-1 font-mono-tech text-[11px] font-medium text-[var(--text)]">
                    {item.score.toFixed(3)}
                    <InfoTooltip
                      termKey={
                        item.retrieval_mode === "bm25"
                          ? "bm25"
                          : item.retrieval_mode === "hybrid"
                          ? "rrf"
                          : "cosine_similarity"
                      }
                      align="right"
                    />
                  </span>
                </div>

                <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-[var(--border)]">
                  <div
                    className="score-bar-fill h-full rounded-full bg-[var(--accent)]"
                    style={{ width: `${barWidth}%` }}
                  />
                </div>

                <div className="mt-2 flex items-center justify-between text-[11px] text-[var(--text)]">
                  <span className="truncate font-medium" title={item.chunk.filename}>
                    {item.chunk.filename}
                  </span>
                  <span className="shrink-0 pl-2 font-mono-tech text-[10px] text-[var(--text-muted)]">
                    {formatPages(item.chunk.page_start, item.chunk.page_end)}
                  </span>
                </div>

                <p className="mt-1.5 line-clamp-4 whitespace-pre-wrap text-[11px] leading-relaxed text-[var(--text-muted)]">
                  {item.chunk.text}
                </p>

                <div className="mt-2 flex items-center justify-between font-mono-tech text-[10px] text-[var(--text-subtle)]">
                  <span>{item.chunk.word_count}w</span>
                  {onOpenSource && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onOpenSource(item.chunk);
                      }}
                      className="cursor-pointer text-[var(--accent)] hover:underline"
                    >
                      Inspect
                    </button>
                  )}
                </div>
              </div>
            );
          })
        )}

        <LearnMorePanel
          title="How to read scores"
          simple="Similarity scores show match closeness—NOT the probability an answer is correct."
          whyItMatters="Dense (0–1 cosine), BM25 (keyword), and Hybrid (RRF) use different scales."
        />
      </div>
    </aside>
  );
}
