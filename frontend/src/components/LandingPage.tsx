import { useEffect, useState } from "react";
import { fetchHealth } from "../api";
import { LIMITATIONS, TECH_STACK } from "../data/benchmarks";
import { useInView } from "../hooks/useInView";
import type { Theme } from "../hooks/useTheme";
import type { HealthResponse } from "../types";
import { ArchitectureStages } from "./ArchitectureStages";
import { BenchmarkDashboard } from "./BenchmarkDashboard";
import { LearnMorePanel } from "./guidance/Guidance";
import { HelpDrawer } from "./guidance/HelpDrawer";
import { InteractiveDemo } from "./InteractiveDemo";
import { MetricsStrip } from "./MetricsStrip";
import { BrandMark, Navbar } from "./Navbar";
import { PaperBackground } from "./PaperBackground";
import { PipelineDiagram } from "./PipelineDiagram";

interface LandingPageProps {
  theme: Theme;
  onToggleTheme: () => void;
  onEnterApp: () => void;
  onOpenEval: () => void;
}

export function LandingPage({ theme, onToggleTheme, onEnterApp, onOpenEval }: LandingPageProps) {
  const stackView = useInView<HTMLElement>(0.12);
  const limitView = useInView<HTMLElement>(0.12);
  const [helpOpen, setHelpOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    let active = true;
    void fetchHealth()
      .then((res) => {
        if (active) setHealth(res);
      })
      .catch(() => {
        if (active) setHealth(null);
      });
    return () => {
      active = false;
    };
  }, []);

  const providerLabel = health
    ? `${health.llm_provider} (${health.llm_model})`
    : "Groq (qwen/qwen3.8-27b)";
  const heroEmbedTag = health
    ? health.embedding_model.includes("gemini")
      ? "Gemini Embeddings"
      : health.embedding_model
    : "Gemini Embeddings";
  const heroProviderTag = health
    ? `${health.llm_provider.toUpperCase()} · ${health.llm_model}`
    : "Groq LLM";
  const diagramEmbedLabel = health ? `float32 · ${health.embedding_dim}-d` : "float32 · 768-d";
  const diagramLlmLabel = health
    ? health.llm_model.length > 18
      ? `${health.llm_provider} · live`
      : `${health.llm_provider} · ${health.llm_model}`
    : "Groq · live API";

  return (
    <>
      <div className="animate-page-in relative min-h-screen bg-[var(--bg)] text-[var(--text)]">
        <PaperBackground />

        <div className="relative z-10 flex min-h-screen flex-col">
        <Navbar
          theme={theme}
          onToggleTheme={onToggleTheme}
          onOpenWorkspace={onEnterApp}
          onOpenEval={onOpenEval}
          onOpenHelp={() => setHelpOpen(true)}
        />

        {/* 1. Hero */}
        <section
          id="overview"
          className="mx-auto grid w-full max-w-6xl grid-cols-1 items-center gap-10 px-4 pb-16 pt-12 sm:px-6 lg:grid-cols-12 lg:gap-12 lg:pb-20 lg:pt-16"
        >
          <div className="lg:col-span-6">
            <p className="font-mono-tech text-[11px] font-medium uppercase tracking-[0.18em] text-[var(--accent)]">
              Python · NumPy · SQLite · {heroEmbedTag} · {heroProviderTag}
            </p>
            <h1 className="font-editorial mt-4 text-[clamp(2.4rem,4.6vw,3.65rem)] leading-[1.06] tracking-tight text-[var(--text)]">
              Know where every answer comes from.
            </h1>
            <p className="mt-5 max-w-xl text-[15px] leading-relaxed text-[var(--text-muted)]">
              A custom Retrieval-Augmented Generation engine with a built-in Evaluation Lab.
              Upload PDFs, inspect retrieval decisions, compare search algorithms, diagnose
              failures, and trace every generated answer back to its source page.
            </p>
            <p className="mt-3 max-w-xl text-xs leading-relaxed text-[var(--text-subtle)]">
              Built from scratch without LangChain, LlamaIndex, ChromaDB, or FAISS.
            </p>

            <div className="mt-7 flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                onClick={onEnterApp}
                className="cursor-pointer rounded-md bg-[var(--accent)] px-5 py-2.5 text-sm font-medium text-white transition hover:bg-[var(--accent-hover)] active:scale-[0.98]"
              >
                Open Workspace →
              </button>
              <a
                href="#benchmarks"
                className="rounded-md border border-[var(--border-strong)] bg-[var(--surface)] px-4 py-2.5 text-sm font-medium text-[var(--text)] transition hover:border-[var(--text-muted)]"
              >
                Explore Benchmarks
              </a>
            </div>

            <LearnMorePanel
              className="mt-5 max-w-xl"
              title="New to RAG? How does MiniRAG work?"
              simple="MiniRAG lets you upload documents, ask questions about them, and inspect exactly which passages were used to generate each answer."
              implementation="Files are split into 160-word passages, turned into 768-number meaning vectors with Gemini embeddings (gemini-embedding-001), and searched with NumPy cosine similarity or BM25 keywords before calling Groq."
              example="Ask 'When does battery derating trigger?' → MiniRAG pulls the exact paragraph mentioning 46°C and cites it as [C1]."
              whyItMatters="You can verify every source passage yourself—and if nothing matches, MiniRAG refuses instead of guessing."
            />
          </div>

          <div className="lg:col-span-6">
            <PipelineDiagram embedLabel={diagramEmbedLabel} llmLabel={diagramLlmLabel} />
          </div>
        </section>

        {/* 2. Metrics */}
        <MetricsStrip
          embeddingDim={health?.embedding_dim}
          embeddingModel={health?.embedding_model}
        />

        {/* 3. Interactive Demonstration */}
        <InteractiveDemo />

        {/* 4. Six Architecture Stages */}
        <ArchitectureStages />

        {/* 5 & 6. Evaluation Dashboard & 256-Token Discovery */}
        <BenchmarkDashboard onOpenWorkspace={onEnterApp} />

        {/* 7. Technical Stack */}
        <section
          ref={stackView.ref}
          className={`reveal-section border-t border-[var(--border)] bg-[var(--surface)]/55 py-20 ${
            stackView.isVisible ? "is-visible" : ""
          }`}
        >
          <div className="mx-auto max-w-6xl px-4 sm:px-6">
            <div className="max-w-2xl">
              <p className="font-mono-tech text-[11px] font-medium uppercase tracking-[0.18em] text-[var(--accent)]">
                Technical Stack
              </p>
              <h2 className="font-editorial mt-2 text-[clamp(1.75rem,3vw,2.25rem)] leading-tight text-[var(--text)]">
                Intentional dependencies, CPU-first.
              </h2>
            </div>

            <div className="mt-10 grid grid-cols-1 gap-x-8 gap-y-6 sm:grid-cols-2 lg:grid-cols-3">
              {TECH_STACK.map((entry) => (
                <div
                  key={entry.layer}
                  className="border-t border-[var(--border-strong)] pt-4"
                >
                  <p className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-[var(--text-subtle)]">
                    {entry.layer}
                  </p>
                  <p className="mt-1.5 text-sm font-semibold text-[var(--text)]">
                    {entry.items}
                  </p>
                  <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-muted)]">
                    {entry.why}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* 8. Limitations & Engineering Decisions */}
        <section
          id="limitations"
          ref={limitView.ref}
          className={`reveal-section border-t border-[var(--border)] py-20 ${
            limitView.isVisible ? "is-visible" : ""
          }`}
        >
          <div className="mx-auto max-w-6xl px-4 sm:px-6">
            <div className="max-w-2xl">
              <p className="font-mono-tech text-[11px] font-medium uppercase tracking-[0.18em] text-[var(--accent)]">
                Engineering Honesty
              </p>
              <h2 className="font-editorial mt-2 text-[clamp(1.75rem,3vw,2.25rem)] leading-tight text-[var(--text)]">
                Known limitations and design decisions.
              </h2>
              <p className="mt-2.5 text-sm leading-relaxed text-[var(--text-muted)]">
                Explicit boundaries keep a lightweight RAG engine trustworthy and debuggable.
              </p>
            </div>

            <div className="mt-10 grid grid-cols-1 gap-4 md:grid-cols-2">
              {LIMITATIONS.map((item) => (
                <div
                  key={item.title}
                  className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5"
                >
                  <h3 className="text-sm font-semibold text-[var(--text)]">{item.title}</h3>
                  <p className="mt-2 text-xs leading-relaxed text-[var(--text-muted)]">
                    {item.detail}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* 9. Final CTA & Footer */}
        <footer className="mt-auto border-t border-[var(--border)] bg-[var(--surface)]">
          <div className="mx-auto max-w-6xl px-4 py-12 sm:px-6">
            <div className="flex flex-col items-start justify-between gap-6 border-b border-[var(--border)] pb-10 sm:flex-row sm:items-center">
              <div>
                <h2 className="font-editorial text-2xl text-[var(--text)]">
                  Inspect your own PDFs in the workspace.
                </h2>
                <p className="mt-1 text-xs text-[var(--text-muted)]">
                  Powered by Gemini embeddings and {providerLabel}.
                </p>
              </div>
              <div className="flex flex-wrap gap-2.5">
                <button
                  type="button"
                  onClick={onOpenEval}
                  className="cursor-pointer rounded-md border border-[var(--border-strong)] bg-[var(--bg)] px-4 py-2 text-xs font-medium text-[var(--text)] transition hover:border-[var(--accent)] hover:text-[var(--accent)]"
                >
                  Open Eval Lab
                </button>
                <button
                  type="button"
                  onClick={onEnterApp}
                  className="cursor-pointer rounded-md bg-[var(--accent)] px-4 py-2 text-xs font-medium text-white transition hover:bg-[var(--accent-hover)]"
                >
                  Launch Workspace →
                </button>
              </div>
            </div>

            <div className="mt-6 flex flex-col items-start justify-between gap-2 text-xs text-[var(--text-subtle)] sm:flex-row sm:items-center">
              <div className="flex items-center gap-2 text-[var(--text)]">
                <BrandMark />
                <span className="font-editorial text-sm">MiniRAG</span>
                <span className="text-[var(--text-subtle)]">
                  · Python · FastAPI · NumPy · SQLite · React
                </span>
              </div>
              <span className="font-mono-tech text-[11px]">
                v0.2.0 · preliminary eval saved 2026-12-26
              </span>
            </div>
          </div>
        </footer>
        </div>
      </div>

      <HelpDrawer
        open={helpOpen}
        onClose={() => setHelpOpen(false)}
        onOpenWorkspace={onEnterApp}
        onOpenEval={onOpenEval}
      />
    </>
  );
}
