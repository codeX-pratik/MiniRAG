import { useMemo, useState } from "react";
import { BENCHMARK_DATA, type BenchmarkRow } from "../data/benchmarks";
import { useInView } from "../hooks/useInView";
import { InfoTooltip, LearnMorePanel } from "./guidance/Guidance";

type ModeFilter = "all" | "dense" | "bm25" | "hybrid";
type ChunkFilter = "all" | 80 | 160 | 500;

export function BenchmarkDashboard({ onOpenWorkspace }: { onOpenWorkspace: () => void }) {
  const { ref, isVisible } = useInView<HTMLElement>(0.1);
  const [modeFilter, setModeFilter] = useState<ModeFilter>("all");
  const [chunkFilter, setChunkFilter] = useState<ChunkFilter>("all");
  const [selectedExp, setSelectedExp] = useState<string>("dense_w500_o100");

  const filtered = useMemo(() => {
    return BENCHMARK_DATA.filter((row) => {
      if (modeFilter !== "all" && row.retrievalMode !== modeFilter) return false;
      if (chunkFilter !== "all" && row.chunkSizeWords !== chunkFilter) return false;
      return true;
    });
  }, [modeFilter, chunkFilter]);

  const activeRow: BenchmarkRow | undefined =
    filtered.find((r) => r.experiment === selectedExp) ??
    BENCHMARK_DATA.find((r) => r.experiment === selectedExp) ??
    filtered[0];

  const dense160 = BENCHMARK_DATA.find((r) => r.experiment === "dense_w160_o32")!;
  const dense500 = BENCHMARK_DATA.find((r) => r.experiment === "dense_w500_o100")!;

  return (
    <section
      id="benchmarks"
      ref={ref}
      className={`reveal-section border-t border-[var(--border)] py-20 lg:py-24 ${
        isVisible ? "is-visible" : ""
      }`}
    >
      <div className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="flex flex-col justify-between gap-4 md:flex-row md:items-end">
          <div className="max-w-2xl">
            <p className="font-mono-tech text-[11px] font-medium uppercase tracking-[0.18em] text-[var(--accent)]">
              Synthetic Development Benchmark · all-MiniLM-L6-v2 (384-d)
            </p>
            <h2 className="font-editorial mt-2 text-[clamp(1.75rem,3vw,2.4rem)] leading-tight text-[var(--text)]">
              Measure retrieval. Don&apos;t guess.
            </h2>
            <p className="mt-2.5 text-sm leading-relaxed text-[var(--text-muted)]">
              Verbatim metrics from{" "}
              <code className="font-mono-tech text-xs text-[var(--text)]">
                evaluation/results/eval_20261226_205144.csv
              </code>{" "}
              comparing chunk sizes and dense, lexical, and hybrid search.
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenWorkspace}
            className="cursor-pointer self-start rounded-md border border-[var(--border-strong)] bg-[var(--surface)] px-4 py-2 text-xs font-medium text-[var(--text)] transition hover:border-[var(--accent)] hover:text-[var(--accent)] md:self-auto"
          >
            Test live in Workspace →
          </button>
        </div>

        {/* Preliminary notice banner */}
        <div className="mt-6 flex items-start gap-3 rounded-lg border border-[var(--border)] bg-[var(--warning-soft)]/55 px-4 py-3 text-xs leading-relaxed text-[var(--text)]">
          <span className="mt-0.5 font-mono-tech text-[11px] font-semibold text-[var(--warning)]">
            NOTE
          </span>
          <p className="text-[var(--text-muted)]">
            <strong className="text-[var(--text)]">
              Synthetic development benchmark (12 questions: 9 answerable, 3 unanswerable).
            </strong>{" "}
            Controlled baseline for debugging chunking and ranking — not a real-world
            evaluation guarantee. With 3 unanswerable questions, refusal{" "}
            <span className="font-mono-tech">0.333</span> = 1/3 refused and{" "}
            <span className="font-mono-tech">0.667</span> = 2/3 refused. Track 2 (real-world
            technical PDFs with 50–100 verified questions) is scaffolded under{" "}
            <code className="font-mono-tech text-[var(--text)]">evaluation/real_world/</code>.
          </p>
        </div>

        {/* Beginner guide for reading benchmarks */}
        <LearnMorePanel
          className="mt-4"
          title="How to read these results"
          simple="Each row tests a different combination of search method (Dense, BM25, or Hybrid) and passage size (80, 160, or 500 words) on the same 12 questions. A higher number is not always better without knowing what it trades off."
          implementation="BM25 matches exact words, dense retrieval matches meaning with MiniLM vectors, and RRF combines both rankings. Click any row below to inspect its exact configuration."
          whyItMatters="Notice hybrid_w80_o16 achieved the highest P@3 (0.8148) but only refused 1/3 unanswerable questions (0.3333), while dense_w160_o32 refused 2/3 (0.6667)."
        />

        {/* Filters */}
        <div className="mt-7 flex flex-wrap items-center gap-x-6 gap-y-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 font-mono-tech text-[10px] uppercase tracking-wider text-[var(--text-subtle)]">
              Mode
            </span>
            {(["all", "dense", "bm25", "hybrid"] as ModeFilter[]).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => setModeFilter(mode)}
                className={`cursor-pointer rounded-md border px-2.5 py-1 font-mono-tech text-[11px] uppercase transition ${
                  modeFilter === mode
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border)] bg-[var(--surface)] text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                {mode}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 font-mono-tech text-[10px] uppercase tracking-wider text-[var(--text-subtle)]">
              Chunk size
            </span>
            {(["all", 80, 160, 500] as ChunkFilter[]).map((size) => (
              <button
                key={String(size)}
                type="button"
                onClick={() => setChunkFilter(size)}
                className={`cursor-pointer rounded-md border px-2.5 py-1 font-mono-tech text-[11px] transition ${
                  chunkFilter === size
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border)] bg-[var(--surface)] text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                {size === "all" ? "ALL" : `${size}w`}
              </button>
            ))}
          </div>
        </div>

        {/* Comparison Table */}
        <div className="mt-4 overflow-x-auto rounded-xl border border-[var(--border)] bg-[var(--surface)]">
          <table className="w-full min-w-[780px] text-left text-xs">
            <thead className="border-b border-[var(--border)] bg-[var(--surface-elevated)] font-mono-tech text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
              <tr>
                <th className="px-4 py-3 font-medium">Experiment</th>
                <th className="px-3 py-3 font-medium">Mode</th>
                <th className="px-3 py-3 text-right font-medium">Chunks</th>
                <th className="px-4 py-3 font-medium">
                  <span className="inline-flex items-center gap-1">
                    Precision@3 <InfoTooltip termKey="precision_at_k" />
                  </span>
                </th>
                <th className="px-3 py-3 text-right font-medium">
                  <span className="inline-flex items-center gap-1">
                    Recall@3 <InfoTooltip termKey="recall_at_k" />
                  </span>
                </th>
                <th className="px-3 py-3 text-right font-medium">
                  <span className="inline-flex items-center gap-1">
                    MRR <InfoTooltip termKey="mrr" />
                  </span>
                </th>
                <th className="px-3 py-3 text-right font-medium">
                  <span className="inline-flex items-center gap-1">
                    Refusal <InfoTooltip termKey="refusal_accuracy" align="right" />
                  </span>
                </th>
                <th className="px-3 py-3 text-right font-medium">
                  <span className="inline-flex items-center gap-1">
                    Ret P95 <InfoTooltip termKey="p95_latency" align="right" />
                  </span>
                </th>
                <th className="px-4 py-3 text-right font-medium">
                  <span className="inline-flex items-center gap-1">
                    Embed P50{" "}
                    <InfoTooltip
                      label="Query Embedding P50"
                      text="Median CPU time to convert a question into a 384-d vector (0.0 ms for keyword-only BM25)."
                      align="right"
                    />
                  </span>
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {filtered.length === 0 ? (
                <tr>
                  <td colSpan={9} className="px-4 py-8 text-center text-[var(--text-muted)]">
                    No experiments match the selected filters.
                  </td>
                </tr>
              ) : (
                filtered.map((row) => {
                  const selected = activeRow?.experiment === row.experiment;
                  return (
                    <tr
                      key={row.experiment}
                      onClick={() => setSelectedExp(row.experiment)}
                      className={`cursor-pointer transition-colors ${
                        selected
                          ? "bg-[var(--accent-soft)]/55"
                          : row.isTruncationCase
                          ? "bg-[var(--warning-soft)]/35 hover:bg-[var(--warning-soft)]/60"
                          : "hover:bg-[var(--surface-elevated)]/65"
                      }`}
                    >
                      <td className="px-4 py-3 font-mono-tech font-medium text-[var(--text)]">
                        {row.experiment}
                        {row.isTruncationCase && (
                          <span className="ml-2 rounded bg-[var(--warning-soft)] px-1.5 py-0.5 text-[9px] uppercase text-[var(--warning)]">
                            truncated
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-3 font-mono-tech uppercase text-[var(--text-muted)]">
                        {row.retrievalMode}
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tech text-[var(--text-muted)]">
                        {row.totalChunks}
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex items-center gap-2.5">
                          <div className="h-1.5 w-24 overflow-hidden rounded-full bg-[var(--border)]">
                            <div
                              className="score-bar-fill h-full rounded-full"
                              style={{
                                width: `${row.precisionAtK * 100}%`,
                                backgroundColor: row.isTruncationCase
                                  ? "var(--warning)"
                                  : "var(--accent)",
                              }}
                            />
                          </div>
                          <span className="font-mono-tech font-medium text-[var(--text)]">
                            {row.precisionAtK.toFixed(4)}
                          </span>
                        </div>
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tech text-[var(--text)]">
                        {row.recallAtK.toFixed(4)}
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tech text-[var(--text)]">
                        {row.mrr.toFixed(4)}
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tech text-[var(--text-muted)]">
                        {row.refusalAccuracy.toFixed(4)}{" "}
                        <span className="text-[10px] text-[var(--text-subtle)]">
                          ({row.refusedCount}/{row.unanswerableTotal})
                        </span>
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tech text-[var(--text-muted)]">
                        {row.retrievalP95Ms.toFixed(3)} ms
                      </td>
                      <td className="px-4 py-3 text-right font-mono-tech text-[var(--text-muted)]">
                        {row.embeddingP50Ms.toFixed(2)} ms
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Bottom grid: Selected experiment inspector + 256-token discovery card */}
        <div className="mt-6 grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Selected row config inspector */}
          {activeRow && (
            <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-6">
              <div className="flex items-center justify-between border-b border-[var(--border)] pb-3">
                <div>
                  <span className="font-mono-tech text-[10px] uppercase tracking-wider text-[var(--text-subtle)]">
                    Selected Experiment Config
                  </span>
                  <h3 className="mt-0.5 font-mono-tech text-sm font-semibold text-[var(--text)]">
                    {activeRow.experiment}
                  </h3>
                </div>
                <span className="rounded-md bg-[var(--surface-elevated)] px-2 py-1 font-mono-tech text-[10px] uppercase text-[var(--text-muted)]">
                  {activeRow.retrievalMode}
                </span>
              </div>

              <div className="mt-4 grid grid-cols-2 gap-3 text-xs sm:grid-cols-3">
                {[
                  { k: "Chunk Size", v: `${activeRow.chunkSizeWords} words` },
                  { k: "Overlap", v: `${activeRow.overlapWords} words` },
                  { k: "Top-K", v: String(activeRow.topK) },
                  { k: "Threshold", v: String(activeRow.threshold) },
                  { k: "Ret P50", v: `${activeRow.retrievalP50Ms.toFixed(3)} ms` },
                  { k: "Embed P50", v: `${activeRow.embeddingP50Ms.toFixed(3)} ms` },
                ].map((stat) => (
                  <div
                    key={stat.k}
                    className="rounded-lg border border-[var(--border)] bg-[var(--bg)] p-2.5"
                  >
                    <p className="font-mono-tech text-[10px] uppercase text-[var(--text-subtle)]">
                      {stat.k}
                    </p>
                    <p className="mt-1 font-mono-tech text-xs font-medium text-[var(--text)]">
                      {stat.v}
                    </p>
                  </div>
                ))}
              </div>
              <p className="mt-3.5 text-xs text-[var(--text-muted)]">
                Takeaway: <span className="text-[var(--text)]">{activeRow.note}</span>
              </p>
            </div>
          )}

          {/* 256-Token Truncation Discovery */}
          <div className="rounded-xl border border-[var(--warning)]/35 bg-[var(--surface)] p-5 lg:col-span-6">
            <div className="flex items-center justify-between border-b border-[var(--border)] pb-3">
              <div>
                <span className="font-mono-tech text-[10px] uppercase tracking-wider text-[var(--warning)]">
                  Key Discovery · 256-Token Limit
                </span>
                <h3 className="mt-0.5 text-sm font-semibold text-[var(--text)]">
                  Why 500-word chunks degraded dense retrieval
                </h3>
              </div>
            </div>

            <p className="mt-3 text-xs leading-relaxed text-[var(--text-muted)]">
              <code className="font-mono-tech text-[var(--text)]">all-MiniLM-L6-v2</code>{" "}
              silently truncates inputs past <strong>256 WordPiece tokens</strong> (~180
              words). In <code className="font-mono-tech text-[var(--text)]">dense_w500_o100</code>,
              over half of each chunk was discarded before embedding:
            </p>

            <div className="mt-4 space-y-3 text-xs">
              {[
                {
                  label: "Precision@3",
                  a: dense160.precisionAtK,
                  b: dense500.precisionAtK,
                },
                {
                  label: "Recall@3",
                  a: dense160.recallAtK,
                  b: dense500.recallAtK,
                },
                { label: "MRR", a: dense160.mrr, b: dense500.mrr },
              ].map((cmp) => (
                <div key={cmp.label}>
                  <div className="mb-1 flex justify-between font-mono-tech text-[10px]">
                    <span className="text-[var(--text-muted)]">{cmp.label}</span>
                    <span>
                      <span className="text-[var(--text)]">160w: {cmp.a.toFixed(4)}</span>
                      <span className="mx-2 text-[var(--text-subtle)]">→</span>
                      <span className="text-[var(--warning)]">500w: {cmp.b.toFixed(4)}</span>
                    </span>
                  </div>
                  <div className="space-y-1">
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--border)]">
                      <div
                        className="score-bar-fill h-full rounded-full bg-[var(--accent)]"
                        style={{ width: `${cmp.a * 100}%` }}
                      />
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--border)]">
                      <div
                        className="score-bar-fill h-full rounded-full bg-[var(--warning)]"
                        style={{ width: `${cmp.b * 100}%` }}
                      />
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Latency clarification footer */}
        <p className="mt-5 font-mono-tech text-[11px] leading-relaxed text-[var(--text-subtle)]">
          Latency scope: <strong className="text-[var(--text-muted)]">Ret P95</strong> measures
          NumPy search over cached vectors only (0.304 ms dense) — excluding query embedding
          (7.89 ms P50) and LLM generation (~10–33 s on CPU with phi4-mini; ~0.25–2 s on hosted APIs).
        </p>
      </div>
    </section>
  );
}
