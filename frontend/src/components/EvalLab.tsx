import { FormEvent, useEffect, useMemo, useState } from "react";
import {
  createEvalQuestion,
  deleteEvalQuestion,
  deleteEvalRun,
  downloadEvalExport,
  fetchDocuments,
  fetchEvalQuestions,
  fetchEvalRun,
  fetchEvalRuns,
  fetchHealth,
  formatPages,
  generateDraftEvalQuestions,
  runEndToEndEval,
  runRetrievalEval,
  updateEvalQuestion,
} from "../api";
import type { Theme } from "../hooks/useTheme";
import type {
  DocumentRecord,
  EvalConfigSpec,
  EvalDifficulty,
  EvalQuestion,
  EvalRunDetail,
  EvalRunSummary,
  HealthResponse,
  RetrievalMode,
} from "../types";
import { HelpDrawer } from "./guidance/HelpDrawer";
import { BrandMark, ThemeToggle } from "./Navbar";
import { PaperBackground } from "./PaperBackground";

interface EvalLabProps {
  theme: Theme;
  onToggleTheme: () => void;
  onBackHome: () => void;
  onOpenWorkspace: () => void;
}

type EvalTab = "questions" | "run" | "results";
type StatusFilter = "all" | "approved" | "draft";

interface ConfigPreset extends EvalConfigSpec {
  label: string;
  hint: string;
}

const PRESETS: ConfigPreset[] = [
  {
    name: "hybrid_w160_o32",
    label: "Hybrid · Default",
    hint: "Best all-rounder (meaning + keywords, 160w)",
    chunk_size_words: 160,
    overlap_words: 32,
    top_k: 3,
    similarity_threshold: 0.25,
    retrieval_mode: "hybrid",
  },
  {
    name: "dense_w160_o32",
    label: "Dense · Meaning",
    hint: "Semantic similarity only, strong refusal gate (160w)",
    chunk_size_words: 160,
    overlap_words: 32,
    top_k: 3,
    similarity_threshold: 0.25,
    retrieval_mode: "dense",
  },
  {
    name: "bm25_w160_o32",
    label: "BM25 · Keywords",
    hint: "Exact IDs, codes & error numbers (160w)",
    chunk_size_words: 160,
    overlap_words: 32,
    top_k: 3,
    similarity_threshold: 0.0,
    retrieval_mode: "bm25",
  },
  {
    name: "hybrid_w80_o16",
    label: "Hybrid · Fine",
    hint: "Smaller focused chunks (80w / 16w overlap)",
    chunk_size_words: 80,
    overlap_words: 16,
    top_k: 3,
    similarity_threshold: 0.25,
    retrieval_mode: "hybrid",
  },
  {
    name: "dense_w500_o100",
    label: "Dense · Large (500w)",
    hint: "Tests >256-token MiniLM truncation impact",
    chunk_size_words: 500,
    overlap_words: 100,
    top_k: 3,
    similarity_threshold: 0.25,
    retrieval_mode: "dense",
  },
];

const fmt = (v: number | null | undefined) =>
  v === null || v === undefined ? "—" : v.toFixed(3);

export function EvalLab({
  theme,
  onToggleTheme,
  onBackHome,
  onOpenWorkspace,
}: EvalLabProps) {
  const [tab, setTab] = useState<EvalTab>("questions");
  const [helpOpen, setHelpOpen] = useState(false);

  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [questions, setQuestions] = useState<EvalQuestion[]>([]);
  const [runs, setRuns] = useState<EvalRunSummary[]>([]);
  const [activeRun, setActiveRun] = useState<EvalRunDetail | null>(null);

  const [loading, setLoading] = useState(true);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [generating, setGenerating] = useState(false);
  const [runningStage2, setRunningStage2] = useState(false);
  const [runningStage3, setRunningStage3] = useState(false);

  // Questions UX
  const [showAddForm, setShowAddForm] = useState(false);
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [qText, setQText] = useState("");
  const [qAnswerable, setQAnswerable] = useState(true);
  const [qDifficulty, setQDifficulty] = useState<EvalDifficulty>("medium");
  const [qDocId, setQDocId] = useState("");
  const [qPages, setQPages] = useState("");
  const [qEvidence, setQEvidence] = useState("");

  // Run UX
  const [selectedPresets, setSelectedPresets] = useState<string[]>([
    "hybrid_w160_o32",
    "dense_w160_o32",
    "bm25_w160_o32",
  ]);
  const [stage3Mode, setStage3Mode] = useState<RetrievalMode>("hybrid");
  const [stage3Chunk, setStage3Chunk] = useState(160);
  const [stage3Threshold, setStage3Threshold] = useState(0.25);

  // Results UX
  const [failuresOnly, setFailuresOnly] = useState(false);

  const refreshAll = async () => {
    try {
      const [docs, qs, rs, h] = await Promise.all([
        fetchDocuments(),
        fetchEvalQuestions(),
        fetchEvalRuns(),
        fetchHealth().catch(() => null),
      ]);
      setDocuments(docs);
      setQuestions(qs);
      setRuns(rs);
      setHealth(h);
      if (rs.length > 0 && !activeRun) {
        const latest = await fetchEvalRun(rs[0].id);
        setActiveRun(latest);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Eval Lab.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void refreshAll();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const approvedCount = questions.filter((q) => q.status === "approved").length;
  const draftCount = questions.filter((q) => q.status === "draft").length;

  const visibleQuestions = useMemo(() => {
    if (statusFilter === "all") return questions;
    return questions.filter((q) => q.status === statusFilter);
  }, [questions, statusFilter]);

  const visibleResults = useMemo(() => {
    if (!activeRun) return [];
    return failuresOnly
      ? activeRun.results.filter((r) => !r.passed)
      : activeRun.results;
  }, [activeRun, failuresOnly]);

  const bestMrr = runs.length ? Math.max(...runs.map((r) => r.mrr)) : null;
  const bestP = runs.length ? Math.max(...runs.map((r) => r.precision_at_k)) : null;
  const fastestRet = runs.length ? Math.min(...runs.map((r) => r.retrieval_p95_ms)) : null;

  const handleAddQuestion = async (e: FormEvent) => {
    e.preventDefault();
    if (!qText.trim()) return;
    setError(null);
    const doc = documents.find((d) => d.id === qDocId);
    const pages = qPages
      .split(",")
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isInteger(n) && n >= 1);
    const phrases = qEvidence
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    try {
      await createEvalQuestion({
        question: qText.trim(),
        answerable: qAnswerable,
        difficulty: qAnswerable ? qDifficulty : "unanswerable",
        document_id: qAnswerable && doc ? doc.id : null,
        expected_filename: qAnswerable && doc ? doc.filename : null,
        expected_pages: qAnswerable ? pages : [],
        must_contain_any: qAnswerable ? phrases : [],
        status: "approved",
      });
      setQText("");
      setQPages("");
      setQEvidence("");
      setShowAddForm(false);
      setNotice("Question added and approved.");
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not add question.");
    }
  };

  const handleGenerateDrafts = async () => {
    setGenerating(true);
    setError(null);
    setNotice(null);
    try {
      const created = await generateDraftEvalQuestions({
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
        max_chunks: 3,
      });
      setStatusFilter("draft");
      setNotice(`Drafted ${created.length} question(s). Review and click Approve to use them.`);
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Draft generation failed.");
    } finally {
      setGenerating(false);
    }
  };

  const handleRunStage2 = async () => {
    const configs = PRESETS.filter((p) => selectedPresets.includes(p.name)).map(
      ({ label: _l, hint: _h, ...spec }) => spec
    );
    if (!configs.length) return;
    setRunningStage2(true);
    setError(null);
    setNotice(null);
    try {
      const details = await runRetrievalEval({
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
        configs,
      });
      if (details[0]) setActiveRun(details[0]);
      setTab("results");
      setNotice(`Finished comparing ${details.length} config(s) cleanly in isolation.`);
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Retrieval evaluation failed.");
    } finally {
      setRunningStage2(false);
    }
  };

  const handleRunStage3 = async () => {
    setRunningStage3(true);
    setError(null);
    setNotice(null);
    try {
      const detail = await runEndToEndEval({
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
        config: {
          name: `e2e_${stage3Mode}_w${stage3Chunk}`,
          chunk_size_words: stage3Chunk,
          overlap_words: Math.round(stage3Chunk * 0.2),
          top_k: 3,
          similarity_threshold: stage3Threshold,
          retrieval_mode: stage3Mode,
        },
      });
      setActiveRun(detail);
      setTab("results");
      setNotice(`Saved Stage 3 answer evaluation '${detail.name}'.`);
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "End-to-end eval failed.");
    } finally {
      setRunningStage3(false);
    }
  };

  return (
    <div className="animate-page-in relative min-h-screen bg-[var(--bg)] text-[var(--text)]">
      <PaperBackground subtle />

      <div className="relative z-10 flex min-h-screen flex-col">
        {/* Unified calm top bar */}
        <header className="sticky top-0 z-30 border-b border-[var(--border)] bg-[var(--surface)]/92 backdrop-blur-md">
          <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-3 px-4 sm:px-6">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={onBackHome}
                className="flex cursor-pointer items-center gap-2 text-[var(--text)] transition hover:opacity-80"
              >
                <BrandMark />
                <span className="font-editorial text-[18px]">MiniRAG</span>
              </button>

              <div className="inline-flex items-center rounded-lg border border-[var(--border)] bg-[var(--bg)] p-0.5">
                <button
                  type="button"
                  onClick={onOpenWorkspace}
                  className="cursor-pointer rounded-md px-3 py-1 text-xs font-medium text-[var(--text-muted)] transition hover:text-[var(--text)]"
                >
                  Workspace
                </button>
                <span className="rounded-md bg-[var(--surface)] px-3 py-1 text-xs font-medium text-[var(--text)] shadow-xs">
                  Eval Lab
                </span>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setHelpOpen(true)}
                className="h-8 cursor-pointer rounded-md border border-[var(--border)] bg-[var(--bg)] px-2.5 font-mono-tech text-[11px] text-[var(--text-muted)] hover:text-[var(--text)]"
              >
                Help
              </button>
              <ThemeToggle theme={theme} onToggle={onToggleTheme} />
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6">
          {/* Compact heading + step pills */}
          <div className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
            <div>
              <h1 className="font-editorial text-2xl text-[var(--text)] sm:text-3xl">
                Evaluation Lab
              </h1>
              <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                Test questions against your library, compare search settings safely, and inspect failures.
              </p>
            </div>

            <div className="inline-flex self-start rounded-xl border border-[var(--border)] bg-[var(--surface)] p-1">
              {[
                { id: "questions", label: "1. Questions", count: approvedCount },
                { id: "run", label: "2. Run Tests", count: selectedPresets.length },
                { id: "results", label: "3. Results", count: runs.length },
              ].map((s) => {
                const active = tab === s.id;
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => setTab(s.id as EvalTab)}
                    className={`flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                      active
                        ? "bg-[var(--accent)] text-white"
                        : "text-[var(--text-muted)] hover:text-[var(--text)]"
                    }`}
                  >
                    <span>{s.label}</span>
                    <span
                      className={`rounded-full px-1.5 py-0.2 font-mono-tech text-[10px] ${
                        active
                          ? "bg-white/20 text-white"
                          : "bg-[var(--surface-elevated)] text-[var(--text-subtle)]"
                      }`}
                    >
                      {s.count}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {error && (
            <div className="mt-4 flex items-start justify-between rounded-lg border border-[var(--danger)]/35 bg-[var(--danger-soft)] px-4 py-2.5 text-xs text-[var(--danger)]">
              <span>{error}</span>
              <button type="button" onClick={() => setError(null)} className="cursor-pointer font-bold">
                ×
              </button>
            </div>
          )}
          {notice && (
            <div className="mt-4 flex items-start justify-between rounded-lg border border-[var(--success)]/35 bg-[var(--success-soft)] px-4 py-2.5 text-xs text-[var(--success)]">
              <span>{notice}</span>
              <button type="button" onClick={() => setNotice(null)} className="cursor-pointer font-bold">
                ×
              </button>
            </div>
          )}

          {loading ? (
            <div className="mt-6 space-y-3">
              <div className="skeleton-line h-16 w-full rounded-xl" />
              <div className="skeleton-line h-28 w-full rounded-xl" />
            </div>
          ) : tab === "questions" ? (
            <div className="mt-6 space-y-4">
              {/* Action bar */}
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-1.5">
                  {(
                    [
                      { id: "all", label: `All (${questions.length})` },
                      { id: "approved", label: `Approved (${approvedCount})` },
                      { id: "draft", label: `Drafts (${draftCount})` },
                    ] as const
                  ).map((f) => (
                    <button
                      key={f.id}
                      type="button"
                      onClick={() => setStatusFilter(f.id)}
                      className={`cursor-pointer rounded-md border px-2.5 py-1 font-mono-tech text-[11px] transition ${
                        statusFilter === f.id
                          ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                          : "border-[var(--border)] bg-[var(--surface)] text-[var(--text-muted)]"
                      }`}
                    >
                      {f.label}
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={generating || documents.length === 0}
                    onClick={() => void handleGenerateDrafts()}
                    className="cursor-pointer rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-3 py-1.5 text-xs font-medium text-[var(--text)] transition hover:border-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    {generating ? "Drafting..." : "Draft 3 with AI"}
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowAddForm((p) => !p)}
                    className="cursor-pointer rounded-lg bg-[var(--accent)] px-3.5 py-1.5 text-xs font-medium text-white transition hover:bg-[var(--accent-hover)]"
                  >
                    {showAddForm ? "Cancel" : "+ Add Question"}
                  </button>
                  {approvedCount > 0 && (
                    <button
                      type="button"
                      onClick={() => setTab("run")}
                      className="cursor-pointer rounded-lg bg-[var(--text)] px-3.5 py-1.5 text-xs font-medium text-[var(--bg)] transition hover:opacity-88"
                    >
                      Next: Run Tests →
                    </button>
                  )}
                </div>
              </div>

              {/* Collapsible Add form */}
              {showAddForm && (
                <form
                  onSubmit={handleAddQuestion}
                  className="animate-page-in rounded-xl border border-[var(--accent)]/50 bg-[var(--surface)] p-4"
                >
                  <div className="grid grid-cols-1 gap-3 md:grid-cols-12">
                    <div className="md:col-span-6">
                      <label className="mb-1 block font-mono-tech text-[10px] uppercase text-[var(--text-subtle)]">
                        Question
                      </label>
                      <input
                        required
                        type="text"
                        value={qText}
                        onChange={(e) => setQText(e.target.value)}
                        placeholder="e.g., What code tags a failed oxygen optode sensor?"
                        className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg)] px-3 py-2 text-xs focus:border-[var(--accent)] focus:outline-none"
                      />
                    </div>
                    <div className="md:col-span-2">
                      <label className="mb-1 block font-mono-tech text-[10px] uppercase text-[var(--text-subtle)]">
                        Type
                      </label>
                      <select
                        value={qAnswerable ? qDifficulty : "unanswerable"}
                        onChange={(e) => {
                          const v = e.target.value as EvalDifficulty;
                          if (v === "unanswerable") {
                            setQAnswerable(false);
                          } else {
                            setQAnswerable(true);
                            setQDifficulty(v);
                          }
                        }}
                        className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2.5 py-2 text-xs"
                      >
                        <option value="easy">Easy</option>
                        <option value="medium">Medium</option>
                        <option value="hard">Hard</option>
                        <option value="unanswerable">Unanswerable</option>
                      </select>
                    </div>
                    {qAnswerable && (
                      <>
                        <div className="md:col-span-2">
                          <label className="mb-1 block font-mono-tech text-[10px] uppercase text-[var(--text-subtle)]">
                            Source Doc
                          </label>
                          <select
                            value={qDocId}
                            onChange={(e) => setQDocId(e.target.value)}
                            className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2 py-2 text-xs"
                          >
                            <option value="">Any</option>
                            {documents.map((d) => (
                              <option key={d.id} value={d.id}>
                                {d.filename}
                              </option>
                            ))}
                          </select>
                        </div>
                        <div className="md:col-span-2">
                          <label className="mb-1 block font-mono-tech text-[10px] uppercase text-[var(--text-subtle)]">
                            Page(s)
                          </label>
                          <input
                            type="text"
                            value={qPages}
                            onChange={(e) => setQPages(e.target.value)}
                            placeholder="e.g. 2"
                            className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2.5 py-2 text-xs"
                          />
                        </div>
                      </>
                    )}
                  </div>
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                    {qAnswerable ? (
                      <input
                        type="text"
                        value={qEvidence}
                        onChange={(e) => setQEvidence(e.target.value)}
                        placeholder="Optional key phrase to verify (e.g., CAL-FAIL-09)"
                        className="w-full max-w-sm rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-1.5 text-xs"
                      />
                    ) : (
                      <span className="text-[11px] text-[var(--text-muted)]">
                        MiniRAG should refuse this question because the answer is not in your docs.
                      </span>
                    )}
                    <button
                      type="submit"
                      className="cursor-pointer rounded-lg bg-[var(--accent)] px-4 py-1.5 text-xs font-medium text-white hover:bg-[var(--accent-hover)]"
                    >
                      Save Question
                    </button>
                  </div>
                </form>
              )}

              {/* Question list */}
              {visibleQuestions.length === 0 ? (
                <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] px-6 py-12 text-center">
                  <p className="text-sm font-semibold text-[var(--text)]">
                    No {statusFilter === "all" ? "" : statusFilter} questions yet
                  </p>
                  <p className="mt-1 text-xs text-[var(--text-muted)]">
                    Click <strong>+ Add Question</strong> or <strong>Draft 3 with AI</strong> to build your test set.
                  </p>
                </div>
              ) : (
                <div className="overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--surface)] divide-y divide-[var(--border)]">
                  {visibleQuestions.map((q) => (
                    <div
                      key={q.id}
                      className="flex flex-col gap-2 px-4 py-3 sm:flex-row sm:items-center sm:justify-between"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className={`rounded px-1.5 py-0.5 font-mono-tech text-[9px] font-semibold uppercase ${
                              q.status === "approved"
                                ? "bg-[var(--success-soft)] text-[var(--success)]"
                                : "bg-[var(--warning-soft)] text-[var(--warning)]"
                            }`}
                          >
                            {q.status}
                          </span>
                          <span className="font-mono-tech text-[10px] text-[var(--text-subtle)]">
                            {q.answerable ? q.difficulty : "unanswerable"}
                            {q.expected_filename ? ` · ${q.expected_filename}` : ""}
                            {q.expected_pages.length > 0 ? ` p.${q.expected_pages.join(",")}` : ""}
                          </span>
                        </div>
                        <p className="mt-1 text-xs font-medium text-[var(--text)]">{q.question}</p>
                      </div>

                      <div className="flex shrink-0 items-center gap-2 font-mono-tech text-[10px]">
                        <button
                          type="button"
                          onClick={async () => {
                            await updateEvalQuestion(q.id, {
                              status: q.status === "approved" ? "draft" : "approved",
                            });
                            await refreshAll();
                          }}
                          className={`cursor-pointer rounded-md border px-2.5 py-1 transition ${
                            q.status === "draft"
                              ? "border-[var(--success)] bg-[var(--success-soft)] text-[var(--success)]"
                              : "border-[var(--border)] text-[var(--text-muted)] hover:text-[var(--text)]"
                          }`}
                        >
                          {q.status === "draft" ? "Approve" : "Set draft"}
                        </button>
                        <button
                          type="button"
                          onClick={async () => {
                            await deleteEvalQuestion(q.id);
                            await refreshAll();
                          }}
                          className="cursor-pointer rounded-md px-2 py-1 text-[var(--text-subtle)] hover:text-[var(--danger)]"
                        >
                          Delete
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : tab === "run" ? (
            <div className="mt-6 space-y-5">
              {/* Doc picker */}
              <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[var(--text)]">
                    Documents to test
                  </span>
                  <span className="font-mono-tech text-[10px] text-[var(--text-subtle)]">
                    {selectedDocIds.length === 0
                      ? `All ${documents.length} selected`
                      : `${selectedDocIds.length} selected`}
                  </span>
                </div>
                {documents.length === 0 ? (
                  <p className="mt-2 text-xs text-[var(--text-muted)]">
                    No files uploaded yet.{" "}
                    <button
                      type="button"
                      onClick={onOpenWorkspace}
                      className="cursor-pointer text-[var(--accent)] underline"
                    >
                      Go to Workspace →
                    </button>
                  </p>
                ) : (
                  <div className="mt-2.5 flex flex-wrap gap-2">
                    {documents.map((d) => {
                      const active = selectedDocIds.includes(d.id);
                      return (
                        <button
                          key={d.id}
                          type="button"
                          onClick={() =>
                            setSelectedDocIds((prev) =>
                              prev.includes(d.id)
                                ? prev.filter((x) => x !== d.id)
                                : [...prev, d.id]
                            )
                          }
                          className={`cursor-pointer rounded-full border px-3 py-1 text-xs transition ${
                            active
                              ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                              : "border-[var(--border)] bg-[var(--bg)] text-[var(--text-muted)] hover:text-[var(--text)]"
                          }`}
                        >
                          {d.filename}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>

              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                {/* Fast Stage 2 */}
                <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-7">
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-[var(--text)]">
                        Fast Retrieval Test
                      </h2>
                      <p className="text-[11px] text-[var(--text-muted)]">
                        Compares search accuracy in ~1–2 seconds (skips LLM, safe in isolation).
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setSelectedPresets(PRESETS.map((p) => p.name))}
                      className="cursor-pointer font-mono-tech text-[10px] text-[var(--accent)] hover:underline"
                    >
                      Select all
                    </button>
                  </div>

                  <div className="mt-4 space-y-2">
                    {PRESETS.map((p) => {
                      const checked = selectedPresets.includes(p.name);
                      return (
                        <label
                          key={p.name}
                          className={`flex cursor-pointer items-center justify-between rounded-xl border px-3.5 py-2.5 transition ${
                            checked
                              ? "border-[var(--accent)]/60 bg-[var(--accent-soft)]/35"
                              : "border-[var(--border)] bg-[var(--bg)] hover:border-[var(--border-strong)]"
                          }`}
                        >
                          <div className="flex items-start gap-2.5">
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() =>
                                setSelectedPresets((prev) =>
                                  prev.includes(p.name)
                                    ? prev.filter((x) => x !== p.name)
                                    : [...prev, p.name]
                                )
                              }
                              className="mt-0.5 accent-[var(--accent)]"
                            />
                            <div>
                              <p className="text-xs font-semibold text-[var(--text)]">{p.label}</p>
                              <p className="text-[11px] text-[var(--text-subtle)]">{p.hint}</p>
                            </div>
                          </div>
                          <span className="hidden font-mono-tech text-[10px] text-[var(--text-subtle)] sm:inline">
                            {p.chunk_size_words}w · τ={p.similarity_threshold}
                          </span>
                        </label>
                      );
                    })}
                  </div>

                  <button
                    type="button"
                    disabled={
                      runningStage2 ||
                      approvedCount === 0 ||
                      documents.length === 0 ||
                      selectedPresets.length === 0
                    }
                    onClick={() => void handleRunStage2()}
                    className="mt-4 w-full cursor-pointer rounded-xl bg-[var(--accent)] px-4 py-2.5 text-sm font-medium text-white transition hover:bg-[var(--accent-hover)] disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    {runningStage2
                      ? "Comparing configs..."
                      : `Run Comparison (${selectedPresets.length} configs · ${approvedCount} Q)`}
                  </button>
                </div>

                {/* Optional Stage 3 */}
                <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-5">
                  <h2 className="text-sm font-semibold text-[var(--text)]">
                    Full Answer Check (Optional)
                  </h2>
                  <p className="mt-0.5 text-[11px] leading-relaxed text-[var(--text-muted)]">
                    Calls your LLM on <strong>one</strong> config to check citation tags, refusals,
                    and answer coverage.
                  </p>

                  <div className="mt-3 rounded-lg bg-[var(--warning-soft)]/65 px-3 py-2 text-[11px] text-[var(--warning)]">
                    {health?.llm_provider === "groq"
                      ? `Estimated time: ~${Math.max(1, Math.round(approvedCount * 0.4))}–${Math.max(2, Math.round(approvedCount * 1.2))}s via ${health.llm_provider} (${health.llm_model}).`
                      : "Calls your configured Groq LLM (1 request per question)."}
                  </div>

                  <div className="mt-4 space-y-3 text-xs">
                    <label className="block">
                      <span className="mb-1 block font-mono-tech text-[10px] uppercase text-[var(--text-subtle)]">
                        Search Mode
                      </span>
                      <select
                        value={stage3Mode}
                        onChange={(e) => setStage3Mode(e.target.value as RetrievalMode)}
                        className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2.5 py-2"
                      >
                        <option value="hybrid">Hybrid (Recommended)</option>
                        <option value="dense">Dense</option>
                        <option value="bm25">BM25</option>
                      </select>
                    </label>
                    <div className="grid grid-cols-2 gap-2.5">
                      <label className="block">
                        <span className="mb-1 block font-mono-tech text-[10px] uppercase text-[var(--text-subtle)]">
                          Chunk words
                        </span>
                        <input
                          type="number"
                          min={40}
                          max={600}
                          value={stage3Chunk}
                          onChange={(e) => setStage3Chunk(Number(e.target.value))}
                          className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2.5 py-2"
                        />
                      </label>
                      <label className="block">
                        <span className="mb-1 block font-mono-tech text-[10px] uppercase text-[var(--text-subtle)]">
                          Threshold
                        </span>
                        <input
                          type="number"
                          min={0}
                          max={0.95}
                          step={0.05}
                          value={stage3Threshold}
                          onChange={(e) => setStage3Threshold(Number(e.target.value))}
                          className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2.5 py-2"
                        />
                      </label>
                    </div>
                  </div>

                  <button
                    type="button"
                    disabled={runningStage3 || approvedCount === 0 || documents.length === 0}
                    onClick={() => void handleRunStage3()}
                    className="mt-5 w-full cursor-pointer rounded-xl bg-[var(--text)] px-4 py-2.5 text-sm font-medium text-[var(--bg)] transition hover:opacity-88 disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    {runningStage3 ? "Generating & grading..." : "Run Full Answer Eval"}
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="mt-6 space-y-5">
              {/* Top KPI strip */}
              {runs.length > 0 && (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  {[
                    { k: "Best MRR", v: fmt(bestMrr) },
                    { k: "Best Precision@K", v: fmt(bestP) },
                    { k: "Fastest Retrieval P95", v: fastestRet !== null ? `${fastestRet.toFixed(2)} ms` : "—" },
                  ].map((m) => (
                    <div
                      key={m.k}
                      className="rounded-xl border border-[var(--border)] bg-[var(--surface)] px-4 py-3"
                    >
                      <span className="font-mono-tech text-[10px] uppercase text-[var(--text-subtle)]">
                        {m.k}
                      </span>
                      <p className="font-editorial mt-0.5 text-2xl text-[var(--text)]">{m.v}</p>
                    </div>
                  ))}
                </div>
              )}

              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                {/* Saved runs sidebar */}
                <div className="space-y-2 lg:col-span-4">
                  {runs.length === 0 ? (
                    <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-6 text-center text-xs text-[var(--text-muted)]">
                      No saved runs yet. Go to <strong>2. Run Tests</strong>.
                    </div>
                  ) : (
                    runs.map((r) => {
                      const active = activeRun?.id === r.id;
                      return (
                        <div
                          key={r.id}
                          onClick={() => void fetchEvalRun(r.id).then(setActiveRun)}
                          className={`cursor-pointer rounded-xl border p-3 transition ${
                            active
                              ? "border-[var(--accent)] bg-[var(--accent-soft)]/40"
                              : "border-[var(--border)] bg-[var(--surface)] hover:border-[var(--border-strong)]"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="truncate font-mono-tech text-xs font-semibold text-[var(--text)]">
                              {r.name}
                            </span>
                            <span className="rounded bg-[var(--surface-elevated)] px-1.5 py-0.5 font-mono-tech text-[9px] uppercase text-[var(--text-muted)]">
                              {r.stage === "end_to_end" ? "E2E" : "RET"}
                            </span>
                          </div>
                          <p className="mt-1 font-mono-tech text-[10px] text-[var(--text-muted)]">
                            P@K {fmt(r.precision_at_k)} · MRR {fmt(r.mrr)} · {r.retrieval_p95_ms.toFixed(2)}ms
                          </p>
                          <div className="mt-2 flex items-center gap-3 font-mono-tech text-[10px]">
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                void downloadEvalExport(r.id, "csv", r.name);
                              }}
                              className="cursor-pointer text-[var(--accent)] hover:underline"
                            >
                              CSV
                            </button>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                void downloadEvalExport(r.id, "json", r.name);
                              }}
                              className="cursor-pointer text-[var(--accent)] hover:underline"
                            >
                              JSON
                            </button>
                            <button
                              type="button"
                              onClick={async (e) => {
                                e.stopPropagation();
                                await deleteEvalRun(r.id);
                                if (activeRun?.id === r.id) setActiveRun(null);
                                await refreshAll();
                              }}
                              className="ml-auto cursor-pointer text-[var(--text-subtle)] hover:text-[var(--danger)]"
                            >
                              Delete
                            </button>
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>

                {/* Failure inspector */}
                <div className="space-y-3 lg:col-span-8">
                  {!activeRun ? (
                    <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-8 text-center text-xs text-[var(--text-muted)]">
                      Select a run on the left to inspect pass/fail diagnostics.
                    </div>
                  ) : (
                    <>
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] px-4 py-3">
                        <div>
                          <p className="font-mono-tech text-xs font-semibold text-[var(--text)]">
                            {activeRun.name}
                          </p>
                          <p className="font-mono-tech text-[10px] text-[var(--text-muted)]">
                            Page Hit {fmt(activeRun.page_hit_rate)} · Refusal P/R{" "}
                            {fmt(activeRun.refusal_precision)}/{fmt(activeRun.refusal_recall)}
                            {activeRun.truncated_chunks > 0
                              ? ` · ${activeRun.truncated_chunks} truncated`
                              : ""}
                          </p>
                        </div>
                        <label className="flex cursor-pointer items-center gap-1.5 font-mono-tech text-[11px] text-[var(--text-muted)]">
                          <input
                            type="checkbox"
                            checked={failuresOnly}
                            onChange={(e) => setFailuresOnly(e.target.checked)}
                            className="accent-[var(--accent)]"
                          />
                          Failures only
                        </label>
                      </div>

                      {visibleResults.length === 0 ? (
                        <div className="rounded-xl border border-[var(--success)]/35 bg-[var(--success-soft)]/50 p-6 text-center text-xs text-[var(--success)]">
                          All questions passed in this run.
                        </div>
                      ) : (
                        visibleResults.map((item) => (
                          <div
                            key={item.question_id}
                            className={`rounded-xl border bg-[var(--surface)] p-4 ${
                              item.passed ? "border-[var(--border)]" : "border-[var(--danger)]/45"
                            }`}
                          >
                            <div className="flex flex-wrap items-center gap-2">
                              <span
                                className={`rounded px-1.5 py-0.5 font-mono-tech text-[10px] font-semibold uppercase ${
                                  item.passed
                                    ? "bg-[var(--success-soft)] text-[var(--success)]"
                                    : "bg-[var(--danger-soft)] text-[var(--danger)]"
                                }`}
                              >
                                {item.passed ? "PASS" : item.failure_bucket}
                              </span>
                              {item.expected_filename && (
                                <span className="font-mono-tech text-[10px] text-[var(--text-muted)]">
                                  Expected {item.expected_filename}
                                  {item.expected_pages.length > 0
                                    ? ` p.${item.expected_pages.join(",")}`
                                    : ""}
                                </span>
                              )}
                            </div>
                            <p className="mt-2 text-xs font-semibold text-[var(--text)]">
                              {item.question}
                            </p>
                            <p className="mt-1 text-[11px] text-[var(--text-muted)]">
                              {item.diagnostic}
                            </p>
                            {item.generated_answer && (
                              <div className="mt-2 rounded-lg border border-[var(--border)] bg-[var(--bg)] p-2.5 text-xs text-[var(--text)]">
                                {item.generated_answer}
                              </div>
                            )}
                            {item.retrieved_sources.length > 0 && (
                              <div className="mt-2 flex flex-wrap gap-1.5 font-mono-tech text-[10px]">
                                {item.retrieved_sources.map((src) => (
                                  <span
                                    key={src.chunk_id}
                                    className="rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-0.5 text-[var(--text-muted)]"
                                  >
                                    #{src.rank} {src.filename}{" "}
                                    {formatPages(src.page_start, src.page_end)} ({src.score.toFixed(3)})
                                  </span>
                                ))}
                              </div>
                            )}
                          </div>
                        ))
                      )}
                    </>
                  )}
                </div>
              </div>
            </div>
          )}
        </main>
      </div>

      <HelpDrawer open={helpOpen} onClose={() => setHelpOpen(false)} />
    </div>
  );
}
