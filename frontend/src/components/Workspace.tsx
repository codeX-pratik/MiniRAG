import { FormEvent, useEffect, useState } from "react";
import {
  deleteDocument,
  fetchDocumentChunks,
  fetchDocuments,
  fetchHealth,
  formatPages,
  sendChat,
  uploadDocument,
} from "../api";
import type { Theme } from "../hooks/useTheme";
import type {
  ChatEntry,
  Chunk,
  DocumentRecord,
  HealthResponse,
  RetrievalMode,
} from "../types";
import { ChunkViewerModal } from "./ChunkViewerModal";
import { DocumentSidebar } from "./DocumentSidebar";
import { EvidencePanel } from "./EvidencePanel";
import { InfoTooltip } from "./guidance/Guidance";
import { HelpDrawer } from "./guidance/HelpDrawer";
import { ThemeToggle } from "./Navbar";
import { PaperBackground } from "./PaperBackground";

interface WorkspaceProps {
  theme: Theme;
  onToggleTheme: () => void;
  onBackHome: () => void;
  onOpenEval: () => void;
}

const STARTER_PROMPTS = [
  "What are the main topics covered in these documents?",
  "List any important numbers, limits, or error codes mentioned.",
  "What safety rules or warnings are described?",
];

function getRefusalExplanation(reason: string | null): string {
  switch (reason) {
    case "empty_collection":
      return "Upload a PDF or TXT file in the left sidebar first.";
    case "below_similarity_threshold":
      return "No chunk passed your similarity threshold, so MiniRAG skipped calling the LLM. Try rephrasing or lowering the threshold in Settings.";
    case "llm_refusal":
      return "Passages were retrieved, but the model decided they lacked enough evidence to answer safely.";
    default:
      return "Not enough grounded evidence in the uploaded documents.";
  }
}

export function Workspace({
  theme,
  onToggleTheme,
  onBackHome,
  onOpenEval,
}: WorkspaceProps) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [query, setQuery] = useState("");
  const [asking, setAsking] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [entries, setEntries] = useState<ChatEntry[]>([]);
  const [activeEntryId, setActiveEntryId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [highlightedLabel, setHighlightedLabel] = useState<string | null>(null);

  const [topK, setTopK] = useState(5);
  const [threshold, setThreshold] = useState(0.3);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid");
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [inspectDoc, setInspectDoc] = useState<DocumentRecord | null>(null);
  const [inspectChunks, setInspectChunks] = useState<Chunk[]>([]);
  const [inspectLoading, setInspectLoading] = useState(false);
  const [highlightChunkId, setHighlightChunkId] = useState<string | null>(null);

  const [mobileLibOpen, setMobileLibOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [mobileInspectorOpen, setMobileInspectorOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);

  const refreshState = async () => {
    try {
      const [h, docs] = await Promise.all([fetchHealth(), fetchDocuments()]);
      setHealth(h);
      setDocuments(docs);
    } catch {
      setHealth(null);
    }
  };

  useEffect(() => {
    void refreshState();
  }, []);

  const handleUpload = async (file: File) => {
    setUploading(true);
    setUploadProgress(0);
    setUploadError(null);
    try {
      await uploadDocument(file, (pct) => setUploadProgress(pct));
      await refreshState();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
      setUploadProgress(null);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await deleteDocument(id);
      setSelectedDocIds((prev) => prev.filter((docId) => docId !== id));
      await refreshState();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Delete failed.");
    }
  };

  const handleInspectChunks = async (doc: DocumentRecord, targetChunkId?: string) => {
    setInspectDoc(doc);
    setHighlightChunkId(targetChunkId ?? null);
    setInspectLoading(true);
    try {
      const chunks = await fetchDocumentChunks(doc.id);
      setInspectChunks(chunks);
    } catch {
      setInspectChunks([]);
    } finally {
      setInspectLoading(false);
    }
  };

  const handleOpenSourceChunk = (documentId: string, chunkId: string) => {
    const doc = documents.find((d) => d.id === documentId);
    if (doc) {
      void handleInspectChunks(doc, chunkId);
    }
  };

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // Ignore clipboard failures
    }
  };

  const submitQuery = async (rawQuery: string) => {
    const trimmed = rawQuery.trim();
    if (!trimmed || asking) return;

    setAsking(true);
    setChatError(null);
    setHighlightedLabel(null);
    try {
      const response = await sendChat({
        query: trimmed,
        top_k: topK,
        similarity_threshold: threshold,
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
        retrieval_mode: retrievalMode,
      });
      const entry: ChatEntry = {
        id: crypto.randomUUID(),
        question: trimmed,
        response,
      };
      setEntries((prev) => [...prev, entry]);
      setActiveEntryId(entry.id);
      setQuery("");
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Failed to generate answer.");
    } finally {
      setAsking(false);
    }
  };

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    void submitQuery(query);
  };

  const activeEntry =
    entries.find((e) => e.id === activeEntryId) ?? entries[entries.length - 1] ?? null;

  const maxDocuments = health?.max_documents_per_workspace ?? 5;

  return (
    <div className="animate-page-in relative flex h-screen overflow-hidden bg-[var(--bg)] text-[var(--text)]">
      <PaperBackground subtle />

      <div className="relative z-10 flex h-full w-full overflow-hidden">
        {/* Desktop left library */}
        <div className="hidden h-full lg:block">
          <DocumentSidebar
            documents={documents}
            selectedDocIds={selectedDocIds}
            uploading={uploading}
            uploadProgress={uploadProgress}
            maxDocuments={maxDocuments}
            uploadError={uploadError}
            onToggleSelect={(id) =>
              setSelectedDocIds((prev) =>
                prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
              )
            }
            onClearSelection={() => setSelectedDocIds([])}
            onUpload={handleUpload}
            onDelete={handleDelete}
            onInspectChunks={handleInspectChunks}
            onClearError={() => setUploadError(null)}
            onBackHome={onBackHome}
          />
        </div>

        {/* Mobile left drawer */}
        {mobileLibOpen && (
          <div
            className="fixed inset-0 z-50 flex bg-black/40 lg:hidden"
            onClick={() => setMobileLibOpen(false)}
          >
            <div className="animate-drawer-left h-full" onClick={(e) => e.stopPropagation()}>
              <DocumentSidebar
                documents={documents}
                selectedDocIds={selectedDocIds}
                uploading={uploading}
                uploadProgress={uploadProgress}
                maxDocuments={maxDocuments}
                uploadError={uploadError}
                onToggleSelect={(id) =>
                  setSelectedDocIds((prev) =>
                    prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
                  )
                }
                onClearSelection={() => setSelectedDocIds([])}
                onUpload={handleUpload}
                onDelete={handleDelete}
                onInspectChunks={(doc) => {
                  setMobileLibOpen(false);
                  void handleInspectChunks(doc);
                }}
                onClearError={() => setUploadError(null)}
                onBackHome={onBackHome}
                onCloseMobile={() => setMobileLibOpen(false)}
              />
            </div>
          </div>
        )}

        {/* Center Q&A column */}
        <main className="flex min-w-0 flex-1 flex-col">
          {/* Calm single-line top bar */}
          <header className="flex h-14 items-center justify-between gap-3 border-b border-[var(--border)] bg-[var(--surface)]/92 px-3 backdrop-blur-md sm:px-5">
            <div className="flex min-w-0 items-center gap-2">
              <button
                type="button"
                onClick={() => setMobileLibOpen(true)}
                className="flex h-8 shrink-0 cursor-pointer items-center rounded-md border border-[var(--border)] bg-[var(--bg)] px-2.5 font-mono-tech text-[11px] lg:hidden"
              >
                Docs ({documents.length})
              </button>

              {/* View switcher pill */}
              <div className="hidden items-center rounded-lg border border-[var(--border)] bg-[var(--bg)] p-0.5 sm:inline-flex">
                <span className="rounded-md bg-[var(--surface)] px-3 py-1 text-xs font-medium text-[var(--text)] shadow-xs">
                  Workspace
                </span>
                <button
                  type="button"
                  onClick={onOpenEval}
                  className="cursor-pointer rounded-md px-3 py-1 text-xs font-medium text-[var(--text-muted)] transition hover:text-[var(--accent)]"
                >
                  Eval Lab
                </button>
              </div>

              <div className="flex min-w-0 items-center gap-1.5 pl-1">
                <span
                  className={`h-2 w-2 shrink-0 rounded-full ${
                    health?.status === "ok" ? "bg-[var(--success)]" : "bg-[var(--danger)]"
                  }`}
                />
                <span className="truncate font-mono-tech text-[10px] text-[var(--text-subtle)]">
                  {health ? `${health.llm_model}` : "offline"}
                </span>
              </div>
            </div>

            <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
              <button
                type="button"
                onClick={onOpenEval}
                className="h-8 cursor-pointer rounded-md border border-[var(--border)] bg-[var(--bg)] px-2.5 font-mono-tech text-[10px] font-medium text-[var(--accent)] sm:hidden"
              >
                Eval
              </button>

              <button
                type="button"
                onClick={() => setSettingsOpen((prev) => !prev)}
                className={`h-8 cursor-pointer rounded-md border px-2.5 font-mono-tech text-[11px] transition ${
                  settingsOpen
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border)] bg-[var(--bg)] text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                Settings
              </button>

              {entries.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setEntries([]);
                    setActiveEntryId(null);
                    setHighlightedLabel(null);
                  }}
                  className="hidden h-8 cursor-pointer rounded-md border border-[var(--border)] bg-[var(--bg)] px-2.5 font-mono-tech text-[11px] text-[var(--text-muted)] transition hover:text-[var(--text)] sm:inline-flex sm:items-center"
                >
                  Clear
                </button>
              )}

              <button
                type="button"
                onClick={() => setHelpOpen(true)}
                className="h-8 cursor-pointer rounded-md border border-[var(--border)] bg-[var(--bg)] px-2.5 font-mono-tech text-[11px] text-[var(--text-muted)] transition hover:text-[var(--text)]"
              >
                Help
              </button>

              <ThemeToggle theme={theme} onToggle={onToggleTheme} />

              <button
                type="button"
                onClick={() => setInspectorOpen((prev) => !prev)}
                className="hidden h-8 cursor-pointer items-center rounded-md border border-[var(--border)] bg-[var(--bg)] px-2.5 font-mono-tech text-[10px] text-[var(--text-muted)] transition hover:text-[var(--text)] xl:inline-flex"
              >
                {inspectorOpen ? "Hide Sources" : "Sources"}
              </button>

              <button
                type="button"
                onClick={() => setMobileInspectorOpen(true)}
                className="inline-flex h-8 cursor-pointer items-center rounded-md border border-[var(--border)] bg-[var(--bg)] px-2.5 font-mono-tech text-[10px] text-[var(--text-muted)] xl:hidden"
              >
                Sources ({activeEntry?.response.retrieved_chunks.length ?? 0})
              </button>
            </div>
          </header>

          {/* Collapsible Retrieval Settings drawer */}
          {settingsOpen && (
            <div className="animate-page-in border-b border-[var(--border)] bg-[var(--surface-elevated)]/70 px-4 py-3 sm:px-6">
              <div className="mx-auto grid max-w-3xl grid-cols-1 gap-4 sm:grid-cols-3">
                <div>
                  <label className="mb-1 flex items-center gap-1.5 font-mono-tech text-[10px] font-semibold uppercase text-[var(--text-muted)]">
                    Search Mode
                    <InfoTooltip termKey={retrievalMode} align="left" />
                  </label>
                  <select
                    value={retrievalMode}
                    onChange={(e) => setRetrievalMode(e.target.value as RetrievalMode)}
                    className="w-full cursor-pointer rounded-md border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 py-1.5 text-xs text-[var(--text)]"
                  >
                    <option value="hybrid">Hybrid (Meaning + Keywords)</option>
                    <option value="dense">Dense (Meaning only)</option>
                    <option value="bm25">BM25 (Exact keywords)</option>
                  </select>
                </div>

                <div>
                  <label className="mb-1 flex items-center justify-between font-mono-tech text-[10px] font-semibold uppercase text-[var(--text-muted)]">
                    <span className="inline-flex items-center gap-1">
                      Top-K <InfoTooltip termKey="top_k" />
                    </span>
                    <span className="text-[var(--text)]">{topK} passages</span>
                  </label>
                  <input
                    type="range"
                    min={1}
                    max={10}
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                    className="mt-1.5 w-full cursor-pointer accent-[var(--accent)]"
                  />
                </div>

                <div>
                  <label className="mb-1 flex items-center justify-between font-mono-tech text-[10px] font-semibold uppercase text-[var(--text-muted)]">
                    <span className="inline-flex items-center gap-1">
                      Threshold <InfoTooltip termKey="similarity_threshold" align="right" />
                    </span>
                    <span className="text-[var(--text)]">{threshold.toFixed(2)}</span>
                  </label>
                  <input
                    type="range"
                    min={0}
                    max={0.9}
                    step={0.05}
                    value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                    className="mt-1.5 w-full cursor-pointer accent-[var(--accent)]"
                  />
                </div>
              </div>
            </div>
          )}

          {/* Conversation canvas */}
          <div className="flex-1 space-y-5 overflow-y-auto px-4 py-6 sm:px-6">
            {entries.length === 0 && !asking ? (
              <div className="mx-auto mt-14 max-w-xl text-center sm:mt-20">
                <p className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.18em] text-[var(--accent)]">
                  {documents.length === 0 ? "Step 1 of 2" : "Ready to ask"}
                </p>
                <h1 className="font-editorial mt-2 text-3xl text-[var(--text)] sm:text-4xl">
                  {documents.length === 0
                    ? "Upload a document to begin."
                    : "Ask anything in your library."}
                </h1>
                <p className="mx-auto mt-2.5 max-w-md text-sm leading-relaxed text-[var(--text-muted)]">
                  {documents.length === 0
                    ? "Add a PDF or TXT file on the left. MiniRAG slices it into searchable passages and verifies every source citation."
                    : `Searching ${
                        selectedDocIds.length > 0
                          ? `${selectedDocIds.length} filtered document(s)`
                          : `all ${documents.length} document(s)`
                      } using ${retrievalMode.toUpperCase()} mode.`}
                </p>

                {documents.length > 0 && (
                  <div className="mt-7 flex flex-wrap justify-center gap-2">
                    {STARTER_PROMPTS.map((prompt) => (
                      <button
                        key={prompt}
                        type="button"
                        onClick={() => void submitQuery(prompt)}
                        className="cursor-pointer rounded-full border border-[var(--border-strong)] bg-[var(--surface)] px-3.5 py-1.5 text-xs text-[var(--text-muted)] transition hover:border-[var(--accent)] hover:text-[var(--text)]"
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              entries.map((entry) => {
                const isSelected = activeEntry?.id === entry.id;
                const { response } = entry;
                return (
                  <div
                    key={entry.id}
                    onClick={() => setActiveEntryId(entry.id)}
                    className="mx-auto max-w-3xl space-y-2.5"
                  >
                    <div className="flex justify-end">
                      <div className="max-w-xl rounded-2xl rounded-tr-sm border border-[var(--border-strong)] bg-[var(--surface-elevated)] px-4 py-2.5 text-sm text-[var(--text)]">
                        {entry.question}
                      </div>
                    </div>

                    <div
                      className={`cursor-pointer rounded-2xl border bg-[var(--surface)] p-4 transition sm:p-5 ${
                        isSelected
                          ? "border-[var(--accent)]/55"
                          : "border-[var(--border)] hover:border-[var(--border-strong)]"
                      }`}
                    >
                      <div className="mb-2 flex items-center justify-between gap-2">
                        <span
                          className={`rounded-full px-2 py-0.5 font-mono-tech text-[10px] font-semibold uppercase ${
                            response.refused
                              ? "bg-[var(--warning-soft)] text-[var(--warning)]"
                              : "bg-[var(--success-soft)] text-[var(--success)]"
                          }`}
                        >
                          {response.refused ? "Refused" : "Grounded"}
                        </span>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleCopy(entry.id, response.answer);
                          }}
                          className="cursor-pointer rounded-md border border-[var(--border)] px-2 py-0.5 font-mono-tech text-[10px] text-[var(--text-muted)] transition hover:text-[var(--text)]"
                        >
                          {copiedId === entry.id ? "Copied" : "Copy"}
                        </button>
                      </div>

                      <p className="whitespace-pre-wrap text-[14.5px] leading-relaxed text-[var(--text)]">
                        {response.answer}
                      </p>

                      {response.refused && (
                        <p className="mt-3 rounded-lg border border-[var(--warning)]/30 bg-[var(--warning-soft)]/45 px-3 py-2 text-xs text-[var(--text-muted)]">
                          {getRefusalExplanation(response.refusal_reason)}
                        </p>
                      )}

                      {response.invalid_citations.length > 0 && (
                        <p className="mt-3 rounded-lg border border-[var(--danger)]/35 bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">
                          Unverified citation tag(s):{" "}
                          <span className="font-mono-tech font-semibold">
                            {response.invalid_citations.join(", ")}
                          </span>
                        </p>
                      )}

                      {response.citations.length > 0 && (
                        <div className="mt-4 flex flex-wrap gap-2 border-t border-[var(--border)] pt-3">
                          {response.citations.map((cit) => (
                            <button
                              key={`${cit.label}-${cit.chunk_id}`}
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setActiveEntryId(entry.id);
                                setHighlightedLabel(cit.label);
                                setInspectorOpen(true);
                                handleOpenSourceChunk(cit.document_id, cit.chunk_id);
                              }}
                              className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 text-left text-[11px] transition hover:border-[var(--accent)]"
                              title={cit.snippet}
                            >
                              <span className="rounded bg-[var(--accent-soft)] px-1.5 py-0.5 font-mono-tech text-[10px] font-semibold text-[var(--accent)]">
                                [{cit.label}]
                              </span>
                              <span className="font-medium text-[var(--text)]">{cit.filename}</span>
                              <span className="font-mono-tech text-[10px] text-[var(--text-subtle)]">
                                {formatPages(cit.page_start, cit.page_end)}
                              </span>
                            </button>
                          ))}
                        </div>
                      )}

                      <div className="mt-3 flex flex-wrap gap-3 font-mono-tech text-[10px] text-[var(--text-subtle)]">
                        <span>embed {response.latency_ms.embedding_ms.toFixed(0)}ms</span>
                        <span>retrieve {response.latency_ms.retrieval_ms.toFixed(1)}ms</span>
                        <span>generate {response.latency_ms.generation_ms.toFixed(0)}ms</span>
                        <span>· {response.citations.length} cited</span>
                      </div>
                    </div>
                  </div>
                );
              })
            )}

            {asking && (
              <div className="mx-auto max-w-3xl rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
                <span className="font-mono-tech text-[10px] uppercase tracking-wider text-[var(--accent)]">
                  Searching &amp; generating answer...
                </span>
                <div className="mt-3 space-y-2">
                  <div className="skeleton-line h-3 w-11/12 rounded" />
                  <div className="skeleton-line h-3 w-3/4 rounded" />
                </div>
              </div>
            )}

            {chatError && (
              <div className="mx-auto max-w-3xl rounded-lg border border-[var(--danger)]/35 bg-[var(--danger-soft)] px-4 py-3 text-xs text-[var(--danger)]">
                {chatError}
              </div>
            )}
          </div>

          {/* Clean anchored composer */}
          <form
            onSubmit={handleSubmit}
            className="border-t border-[var(--border)] bg-[var(--surface)]/92 p-3 backdrop-blur-md sm:px-6 sm:py-3.5"
          >
            <div className="mx-auto max-w-3xl">
              <div className="flex gap-2">
                <input
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder={
                    documents.length === 0
                      ? "Upload a document first..."
                      : "Ask a specific question about your documents..."
                  }
                  disabled={asking}
                  className="flex-1 rounded-xl border border-[var(--border-strong)] bg-[var(--bg)] px-4 py-2.5 text-sm text-[var(--text)] placeholder-[var(--text-subtle)] transition focus:border-[var(--accent)] focus:bg-[var(--surface)] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={asking || !query.trim()}
                  className="cursor-pointer rounded-xl bg-[var(--accent)] px-5 py-2.5 text-sm font-medium text-white transition hover:bg-[var(--accent-hover)] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-45"
                >
                  {asking ? "..." : "Ask"}
                </button>
              </div>
              <div className="mt-1.5 flex items-center justify-between px-1 font-mono-tech text-[10px] text-[var(--text-subtle)]">
                <span>
                  {retrievalMode.toUpperCase()} · Top-{topK} · τ={threshold.toFixed(2)}
                </span>
                <span>
                  {selectedDocIds.length > 0
                    ? `Filtered to ${selectedDocIds.length} doc(s)`
                    : `All ${documents.length} doc(s)`}
                </span>
              </div>
            </div>
          </form>
        </main>

        {/* Desktop right inspector */}
        {inspectorOpen && (
          <div className="hidden h-full xl:block">
            <EvidencePanel
              chunks={activeEntry?.response.retrieved_chunks ?? []}
              invalidCitations={activeEntry?.response.invalid_citations ?? []}
              query={activeEntry?.question ?? null}
              highlightedLabel={highlightedLabel}
              onSelectLabel={setHighlightedLabel}
              onOpenSource={(chunk) => handleOpenSourceChunk(chunk.document_id, chunk.id)}
            />
          </div>
        )}

        {/* Mobile/tablet right drawer */}
        {mobileInspectorOpen && (
          <div
            className="fixed inset-0 z-50 flex justify-end bg-black/40 xl:hidden"
            onClick={() => setMobileInspectorOpen(false)}
          >
            <div className="animate-drawer-right h-full" onClick={(e) => e.stopPropagation()}>
              <EvidencePanel
                chunks={activeEntry?.response.retrieved_chunks ?? []}
                invalidCitations={activeEntry?.response.invalid_citations ?? []}
                query={activeEntry?.question ?? null}
                highlightedLabel={highlightedLabel}
                onSelectLabel={setHighlightedLabel}
                onOpenSource={(chunk) => {
                  setMobileInspectorOpen(false);
                  handleOpenSourceChunk(chunk.document_id, chunk.id);
                }}
                onCloseMobile={() => setMobileInspectorOpen(false)}
              />
            </div>
          </div>
        )}
      </div>

      <HelpDrawer open={helpOpen} onClose={() => setHelpOpen(false)} />

      {inspectDoc && (
        <ChunkViewerModal
          doc={inspectDoc}
          chunks={inspectChunks}
          loading={inspectLoading}
          highlightChunkId={highlightChunkId}
          onClose={() => {
            setInspectDoc(null);
            setHighlightChunkId(null);
          }}
        />
      )}
    </div>
  );
}
