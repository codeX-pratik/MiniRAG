import { useState } from "react";
import { useInView } from "../hooks/useInView";

type DemoTab = "grounded" | "refusal" | "invalid";

interface DemoChunk {
  label: string;
  doc: string;
  page: string;
  score: number;
  mode: string;
  text: string;
  cited: boolean;
}

const GROUNDED_CHUNKS: DemoChunk[] = [
  {
    label: "C1",
    doc: "document.pdf",
    page: "Page 12",
    score: 0.82,
    mode: "cosine",
    text: "Retrieval-augmented generation combines information retrieval with text generation to provide responses grounded in external knowledge.",
    cited: true,
  },
  {
    label: "C2",
    doc: "document.pdf",
    page: "Page 14",
    score: 0.71,
    mode: "cosine",
    text: "Retrieved documents provide relevant contextual information to the language model so answers can be traced back to source passages.",
    cited: true,
  },
  {
    label: "C3",
    doc: "appendix.pdf",
    page: "Page 3",
    score: 0.34,
    mode: "cosine",
    text: "Local embeddings can run entirely on CPU with quantized or compact transformer models.",
    cited: false,
  },
];

export function InteractiveDemo() {
  const { ref, isVisible } = useInView<HTMLElement>(0.12);
  const [tab, setTab] = useState<DemoTab>("grounded");
  const [selectedLabel, setSelectedLabel] = useState<string>("C1");

  return (
    <section
      id="demo"
      ref={ref}
      className={`reveal-section mx-auto max-w-6xl px-4 py-20 sm:px-6 lg:py-24 ${
        isVisible ? "is-visible" : ""
      }`}
    >
      <div className="flex flex-col justify-between gap-4 md:flex-row md:items-end">
        <div className="max-w-2xl">
          <p className="font-mono-tech text-[11px] font-medium uppercase tracking-[0.18em] text-[var(--accent)]">
            Interactive Walkthrough
          </p>
          <h2 className="font-editorial mt-2 text-[clamp(1.75rem,3vw,2.35rem)] leading-tight text-[var(--text)]">
            How MiniRAG finds and verifies an answer.
          </h2>
          <p className="mt-2.5 text-sm leading-relaxed text-[var(--text-muted)]">
            Select a scenario below to inspect how retrieved chunks, similarity thresholds,
            and citation checks behave before anything reaches the user.
          </p>
        </div>

        <span className="self-start rounded-md border border-[var(--border)] bg-[var(--surface-elevated)] px-2.5 py-1 font-mono-tech text-[10px] uppercase tracking-wider text-[var(--text-muted)] md:self-auto">
          Illustrative example · not a live eval run
        </span>
      </div>

      {/* Tabs */}
      <div className="mt-8 flex flex-wrap gap-2 border-b border-[var(--border)]">
        {[
          { id: "grounded", label: "Grounded Answer" },
          { id: "refusal", label: "Refusal Gate" },
          { id: "invalid", label: "Invalid Citation Flag" },
        ].map((item) => {
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setTab(item.id as DemoTab)}
              className={`relative cursor-pointer px-3.5 py-2.5 text-xs font-medium transition-colors ${
                active
                  ? "text-[var(--text)]"
                  : "text-[var(--text-muted)] hover:text-[var(--text)]"
              }`}
            >
              {item.label}
              {active && (
                <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[var(--accent)]" />
              )}
            </button>
          );
        })}
      </div>

      {/* Demo panel */}
      <div
        key={tab}
        className="animate-page-in mt-6 grid grid-cols-1 gap-5 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:grid-cols-12 lg:p-6"
      >
        {tab === "grounded" && (
          <>
            {/* Left: Query & Retrieved passages */}
            <div className="space-y-4 lg:col-span-7">
              <div>
                <span className="font-mono-tech text-[10px] uppercase tracking-wider text-[var(--text-subtle)]">
                  User Question
                </span>
                <p className="mt-1 rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3.5 py-2.5 text-sm font-medium text-[var(--text)]">
                  What is the purpose of retrieval-augmented generation?
                </p>
              </div>

              <div className="space-y-2.5">
                <span className="font-mono-tech text-[10px] uppercase tracking-wider text-[var(--text-subtle)]">
                  Retrieved Passages (click a chunk to trace)
                </span>
                {GROUNDED_CHUNKS.map((chunk, idx) => {
                  const selected = selectedLabel === chunk.label;
                  return (
                    <button
                      key={chunk.label}
                      type="button"
                      onClick={() => setSelectedLabel(chunk.label)}
                      className={`w-full cursor-pointer rounded-lg border p-3.5 text-left transition ${
                        selected
                          ? "border-[var(--accent)] bg-[var(--accent-soft)]/50"
                          : "border-[var(--border)] bg-[var(--bg)] hover:border-[var(--border-strong)]"
                      }`}
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono-tech text-[11px] font-semibold ${
                            selected
                              ? "bg-[var(--accent)] text-white"
                              : "bg-[var(--surface-elevated)] text-[var(--text)]"
                          }`}
                        >
                          [{chunk.label}]
                        </span>
                        <span className="font-mono-tech text-[10px] text-[var(--text-subtle)]">
                          rank #{idx + 1}
                        </span>
                        <span className="text-xs font-medium text-[var(--text)]">
                          {chunk.doc} · {chunk.page}
                        </span>
                        <span className="ml-auto font-mono-tech text-[11px] font-medium text-[var(--text)]">
                          {chunk.score.toFixed(2)} {chunk.mode}
                        </span>
                      </div>
                      <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[var(--border)]">
                        <div
                          className="score-bar-fill h-full rounded-full"
                          style={{
                            width: `${Math.round(chunk.score * 100)}%`,
                            backgroundColor: chunk.cited
                              ? "var(--accent)"
                              : "var(--text-subtle)",
                          }}
                        />
                      </div>
                      <p className="mt-2 text-xs leading-relaxed text-[var(--text-muted)]">
                        {chunk.text}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Right: Generated Answer & Validated Source */}
            <div className="flex flex-col justify-between gap-4 border-t border-[var(--border)] pt-5 lg:col-span-5 lg:border-l lg:border-t-0 lg:pl-6 lg:pt-0">
              <div>
                <span className="font-mono-tech text-[10px] uppercase tracking-wider text-[var(--text-subtle)]">
                  Generated Answer
                </span>
                <div className="mt-2 rounded-lg border border-[var(--border)] bg-[var(--bg)] p-4 text-sm leading-relaxed text-[var(--text)]">
                  RAG retrieves relevant external information and supplies it to a language
                  model as context{" "}
                  <button
                    type="button"
                    onClick={() => setSelectedLabel("C1")}
                    className={`mx-0.5 cursor-pointer rounded px-1.5 py-0.5 font-mono-tech text-[11px] font-semibold transition ${
                      selectedLabel === "C1"
                        ? "bg-[var(--accent)] text-white"
                        : "bg-[var(--accent-soft)] text-[var(--accent)]"
                    }`}
                  >
                    [C1]
                  </button>
                  , helping ground its response in verifiable source documents{" "}
                  <button
                    type="button"
                    onClick={() => setSelectedLabel("C2")}
                    className={`mx-0.5 cursor-pointer rounded px-1.5 py-0.5 font-mono-tech text-[11px] font-semibold transition ${
                      selectedLabel === "C2"
                        ? "bg-[var(--accent)] text-white"
                        : "bg-[var(--accent-soft)] text-[var(--accent)]"
                    }`}
                  >
                    [C2]
                  </button>
                  .
                </div>

                <div className="mt-4 space-y-2">
                  <div className="flex items-center gap-2 rounded-md bg-[var(--success-soft)] px-3 py-2 text-xs font-medium text-[var(--success)]">
                    <span>✓</span>
                    <span>Citation [C1] &amp; [C2] validated against retrieved chunk IDs</span>
                  </div>

                  {selectedLabel === "C3" ? (
                    <p className="rounded-md border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-2 text-[11px] text-[var(--text-muted)]">
                      [C3] was retrieved (score 0.34) but not cited in the final answer.
                    </p>
                  ) : (
                    <p className="rounded-md border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-2 text-[11px] text-[var(--text-muted)]">
                      Active trace: <span className="font-mono-tech text-[var(--text)]">[{selectedLabel}]</span>{" "}
                      →{" "}
                      {GROUNDED_CHUNKS.find((c) => c.label === selectedLabel)?.doc} (
                      {GROUNDED_CHUNKS.find((c) => c.label === selectedLabel)?.page})
                    </p>
                  )}
                </div>
              </div>

              <p className="border-t border-[var(--border)] pt-3 text-[11px] leading-relaxed text-[var(--text-subtle)]">
                Citation validation confirms source-reference integrity only. It does not
                prove that every generated claim is factually entailed.
              </p>
            </div>
          </>
        )}

        {tab === "refusal" && (
          <div className="col-span-full grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div>
              <span className="font-mono-tech text-[10px] uppercase tracking-wider text-[var(--text-subtle)]">
                Out-of-domain Question
              </span>
              <p className="mt-1 rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3.5 py-2.5 text-sm font-medium text-[var(--text)]">
                What is the enterprise SaaS pricing of MiniRAG?
              </p>

              <div className="mt-4 rounded-lg border border-[var(--border)] bg-[var(--bg)] p-4">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-[var(--text-muted)]">Highest cosine score</span>
                  <span className="font-mono-tech font-medium text-[var(--warning)]">
                    0.14 &lt; 0.30 threshold
                  </span>
                </div>
                <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-[var(--border)]">
                  <div
                    className="score-bar-fill h-full rounded-full bg-[var(--warning)]"
                    style={{ width: "14%" }}
                  />
                </div>
                <p className="mt-3 text-xs text-[var(--text-muted)]">
                  Zero chunks cleared the similarity threshold, so MiniRAG short-circuited
                  before calling the LLM.
                </p>
              </div>
            </div>

            <div className="flex flex-col justify-between rounded-lg border border-[var(--border)] bg-[var(--warning-soft)]/60 p-4">
              <div>
                <span className="inline-block rounded-full bg-[var(--warning-soft)] px-2.5 py-0.5 font-mono-tech text-[10px] font-semibold uppercase text-[var(--warning)]">
                  Refused · below_similarity_threshold
                </span>
                <p className="mt-3 text-sm leading-relaxed text-[var(--text)]">
                  “I cannot answer this question based on the uploaded documents.”
                </p>
              </div>
              <div className="mt-4 flex flex-wrap gap-4 border-t border-[var(--border)] pt-3 font-mono-tech text-[11px] text-[var(--text-muted)]">
                <span>LLM calls: 0</span>
                <span>generation_ms: 0.0</span>
                <span>invalid_citations: []</span>
              </div>
            </div>
          </div>
        )}

        {tab === "invalid" && (
          <div className="col-span-full grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div>
              <span className="font-mono-tech text-[10px] uppercase tracking-wider text-[var(--text-subtle)]">
                Raw Model Output (Simulated Failure Case)
              </span>
              <div className="mt-2 rounded-lg border border-[var(--border)] bg-[var(--bg)] p-4 text-sm leading-relaxed text-[var(--text)]">
                The upload limit is 20 MB{" "}
                <span className="rounded bg-[var(--success-soft)] px-1.5 py-0.5 font-mono-tech text-[11px] font-semibold text-[var(--success)]">
                  [C1]
                </span>{" "}
                and enterprise backups run hourly{" "}
                <span className="rounded bg-[var(--danger-soft)] px-1.5 py-0.5 font-mono-tech text-[11px] font-semibold text-[var(--danger)] line-through">
                  [C7]
                </span>
                .
              </div>
            </div>

            <div className="space-y-3 rounded-lg border border-[var(--border)] bg-[var(--bg)] p-4 text-xs">
              <p className="font-mono-tech text-[10px] uppercase tracking-wider text-[var(--text-subtle)]">
                Validator Output (Retrieved Set: [C1], [C2])
              </p>
              <div className="flex items-center justify-between rounded-md bg-[var(--success-soft)] px-3 py-2 text-[var(--success)]">
                <span className="font-mono-tech font-semibold">[C1]</span>
                <span>Mapped to retrieved chunk ID &amp; real page</span>
              </div>
              <div className="flex items-center justify-between rounded-md bg-[var(--danger-soft)] px-3 py-2 text-[var(--danger)]">
                <span className="font-mono-tech font-semibold">[C7]</span>
                <span>Flagged in invalid_citations (never fabricated)</span>
              </div>
              <p className="text-[11px] text-[var(--text-muted)]">
                MiniRAG refuses to invent page numbers for missing citation tags and reports
                them explicitly so evaluation scripts and UI users catch them immediately.
              </p>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
