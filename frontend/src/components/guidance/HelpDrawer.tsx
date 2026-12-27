import { useEffect, useMemo, useState } from "react";
import { GLOSSARY, HELP_TOPICS } from "../../data/glossary";

interface HelpDrawerProps {
  open: boolean;
  onClose: () => void;
  onOpenWorkspace?: () => void;
  onOpenEval?: () => void;
}

export function HelpDrawer({
  open,
  onClose,
  onOpenWorkspace,
  onOpenEval,
}: HelpDrawerProps) {
  const [activeTab, setActiveTab] = useState<"guides" | "glossary">("guides");
  const [openTopic, setOpenTopic] = useState<string>("getting-started");
  const [filterText, setFilterText] = useState("");

  useEffect(() => {
    if (!open) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKey);
    };
  }, [open, onClose]);

  const query = filterText.trim().toLowerCase();

  const filteredTopics = useMemo(() => {
    if (!query) return HELP_TOPICS;
    return HELP_TOPICS.filter(
      (t) =>
        t.title.toLowerCase().includes(query) ||
        t.summary.toLowerCase().includes(query) ||
        t.points.some((p) => p.toLowerCase().includes(query))
    );
  }, [query]);

  const filteredGlossary = useMemo(() => {
    const entries = Object.values(GLOSSARY);
    if (!query) return entries;
    return entries.filter(
      (g) =>
        g.term.toLowerCase().includes(query) ||
        g.short.toLowerCase().includes(query) ||
        g.detail.toLowerCase().includes(query)
    );
  }, [query]);

  if (!open) return null;

  const hasFooterActions = Boolean(onOpenWorkspace) || Boolean(onOpenEval);

  return (
    <div
      className="fixed inset-0 z-[100] flex justify-end bg-black/45 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="MiniRAG Help and Glossary"
        onClick={(e) => e.stopPropagation()}
        className="animate-drawer-right flex h-full w-full max-w-md flex-col border-l border-[var(--border-strong)] bg-[var(--surface)] shadow-2xl"
      >
        {/* Header */}
        <div className="flex h-14 shrink-0 items-center justify-between border-b border-[var(--border)] px-5">
          <div>
            <h2 className="text-sm font-semibold text-[var(--text)]">Help &amp; Guide</h2>
            <p className="font-mono-tech text-[10px] text-[var(--text-subtle)]">
              Plain-English explanations for every feature
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close help drawer"
            className="cursor-pointer rounded-md border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1 text-xs font-medium text-[var(--text-muted)] transition hover:border-[var(--border-strong)] hover:text-[var(--text)]"
          >
            Close
          </button>
        </div>

        {/* Search + Tabs */}
        <div className="shrink-0 space-y-2 border-b border-[var(--border)] px-5 pt-3">
          <input
            type="search"
            value={filterText}
            onChange={(e) => setFilterText(e.target.value)}
            placeholder={`Search ${activeTab === "guides" ? "help topics" : "glossary terms"}...`}
            className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg)] px-3 py-1.5 text-xs text-[var(--text)] placeholder-[var(--text-subtle)] focus:border-[var(--accent)] focus:outline-none"
          />
          <div className="flex">
            {[
              { id: "guides", label: `Topic Guides (${filteredTopics.length})` },
              { id: "glossary", label: `Glossary (${filteredGlossary.length})` },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id as "guides" | "glossary")}
                className={`relative cursor-pointer px-3 py-2 text-xs font-medium transition ${
                  activeTab === tab.id
                    ? "text-[var(--text)]"
                    : "text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                {tab.label}
                {activeTab === tab.id && (
                  <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[var(--accent)]" />
                )}
              </button>
            ))}
          </div>
        </div>

        {/* Scrollable body */}
        <div className="flex-1 space-y-2.5 overflow-y-auto p-5">
          {activeTab === "guides" ? (
            filteredTopics.length === 0 ? (
              <p className="py-8 text-center text-xs text-[var(--text-muted)]">
                No topics match &ldquo;{filterText}&rdquo;.
              </p>
            ) : (
              filteredTopics.map((topic) => {
                const expanded = Boolean(query) || openTopic === topic.id;
                return (
                  <div
                    key={topic.id}
                    className="rounded-xl border border-[var(--border)] bg-[var(--bg)]"
                  >
                    <button
                      type="button"
                      onClick={() => setOpenTopic(expanded && !query ? "" : topic.id)}
                      aria-expanded={expanded}
                      className="flex w-full cursor-pointer items-center justify-between gap-2 px-3.5 py-2.5 text-left"
                    >
                      <span className="text-xs font-semibold text-[var(--text)]">
                        {topic.title}
                      </span>
                      <span className="font-mono-tech text-xs text-[var(--text-subtle)]">
                        {expanded ? "−" : "+"}
                      </span>
                    </button>
                    {expanded && (
                      <div className="border-t border-[var(--border)] px-3.5 py-3 text-xs text-[var(--text-muted)]">
                        <p className="mb-2 font-medium text-[var(--text)]">{topic.summary}</p>
                        <ul className="list-disc space-y-1.5 pl-4 text-[11px] leading-relaxed">
                          {topic.points.map((pt) => (
                            <li key={pt}>{pt}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                );
              })
            )
          ) : filteredGlossary.length === 0 ? (
            <p className="py-8 text-center text-xs text-[var(--text-muted)]">
              No glossary terms match &ldquo;{filterText}&rdquo;.
            </p>
          ) : (
            filteredGlossary.map((item) => (
              <div
                key={item.term}
                className="rounded-xl border border-[var(--border)] bg-[var(--bg)] p-3.5"
              >
                <p className="text-xs font-semibold text-[var(--text)]">{item.term}</p>
                <p className="mt-1 text-[11px] leading-relaxed text-[var(--text-muted)]">
                  {item.detail}
                </p>
                {item.example && (
                  <p className="mt-1.5 font-mono-tech text-[10px] text-[var(--accent)]">
                    e.g. {item.example}
                  </p>
                )}
              </div>
            ))
          )}
        </div>

        {/* Footer — rendered only when actions exist (never an empty gray bar) */}
        {hasFooterActions && (
          <div className="flex shrink-0 flex-wrap gap-2 border-t border-[var(--border)] bg-[var(--surface-elevated)]/65 p-4">
            {onOpenWorkspace && (
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onOpenWorkspace();
                }}
                className="flex-1 cursor-pointer rounded-lg bg-[var(--accent)] px-3 py-2 text-xs font-medium text-white transition hover:bg-[var(--accent-hover)]"
              >
                Open Workspace →
              </button>
            )}
            {onOpenEval && (
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onOpenEval();
                }}
                className="flex-1 cursor-pointer rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-3 py-2 text-xs font-medium text-[var(--text)] transition hover:border-[var(--accent)] hover:text-[var(--accent)]"
              >
                Open Eval Lab
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
