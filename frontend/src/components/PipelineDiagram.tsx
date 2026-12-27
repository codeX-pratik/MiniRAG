import { useEffect, useState } from "react";

const STAGES = [
  { key: "doc", label: "01 Document", caption: "PDF / TXT pages extracted with PyMuPDF" },
  { key: "chunk", label: "02 Chunking", caption: "Split into 160-word overlapping blocks" },
  { key: "embed", label: "03 Embeddings", caption: "768-dim L2-normalized Gemini vectors" },
  { key: "retrieve", label: "04 Retrieval", caption: "Query matched via NumPy cosine & BM25" },
  { key: "llm", label: "05 LLM", caption: "Grounded prompt sent only if >= threshold" },
  { key: "cite", label: "06 Citation", caption: "[C1] verified against retrieved chunk IDs" },
];

/**
 * Technical SVG system diagram illustrating the real MiniRAG pipeline.
 * Cycles smoothly through the 6 stages; respects prefers-reduced-motion.
 */
export function PipelineDiagram({
  embedLabel = "float32 · 768-d",
  llmLabel = "Groq · live API",
}: {
  embedLabel?: string;
  llmLabel?: string;
}) {
  const [step, setStep] = useState(0);
  const [paused, setPaused] = useState(false);

  useEffect(() => {
    if (paused) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setStep(5);
      return;
    }
    const id = window.setInterval(() => {
      setStep((prev) => (prev + 1) % STAGES.length);
    }, 1850);
    return () => window.clearInterval(id);
  }, [paused]);

  const active = (idx: number) => step === idx;
  const reached = (idx: number) => step >= idx;

  return (
    <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:p-5">
      <div className="mb-3 flex items-center justify-between gap-2 border-b border-[var(--border)] pb-2.5">
        <span className="font-mono-tech text-[10px] font-medium uppercase tracking-[0.16em] text-[var(--text-muted)]">
          System Pipeline Diagram
        </span>
        <div className="flex items-center gap-2">
          <span className="font-mono-tech text-[10px] text-[var(--accent)]">
            {STAGES[step].label}
          </span>
          <button
            type="button"
            onClick={() => setPaused((p) => !p)}
            className="cursor-pointer rounded border border-[var(--border)] px-1.5 py-0.5 font-mono-tech text-[10px] text-[var(--text-muted)] transition hover:text-[var(--text)]"
          >
            {paused ? "Play" : "Pause"}
          </button>
        </div>
      </div>

      {/* Crisp schematic SVG */}
      <svg
        viewBox="0 0 460 278"
        className="h-auto w-full select-none"
        role="img"
        aria-label="Animated MiniRAG pipeline: Document to Chunking to Embeddings to Retrieval to LLM to Citation"
      >
        <defs>
          <marker
            id="arrow-muted"
            viewBox="0 0 6 6"
            refX="5"
            refY="3"
            markerWidth="5"
            markerHeight="5"
            orient="auto-start-reverse"
          >
            <path d="M0,0 L6,3 L0,6 z" fill="var(--border-strong)" />
          </marker>
          <marker
            id="arrow-accent"
            viewBox="0 0 6 6"
            refX="5"
            refY="3"
            markerWidth="5"
            markerHeight="5"
            orient="auto-start-reverse"
          >
            <path d="M0,0 L6,3 L0,6 z" fill="var(--accent)" />
          </marker>
        </defs>

        {/* Row 1 connectors */}
        <line
          x1="126"
          y1="62"
          x2="164"
          y2="62"
          stroke={reached(1) ? "var(--accent)" : "var(--border-strong)"}
          strokeWidth={active(1) ? 1.8 : 1.1}
          markerEnd={reached(1) ? "url(#arrow-accent)" : "url(#arrow-muted)"}
          style={{ transition: "stroke 280ms ease" }}
        />
        <line
          x1="294"
          y1="62"
          x2="332"
          y2="62"
          stroke={reached(2) ? "var(--accent)" : "var(--border-strong)"}
          strokeWidth={active(2) ? 1.8 : 1.1}
          markerEnd={reached(2) ? "url(#arrow-accent)" : "url(#arrow-muted)"}
          style={{ transition: "stroke 280ms ease" }}
        />
        {/* Vertical turn down to Row 2 */}
        <path
          d="M 392 108 L 392 150"
          stroke={reached(3) ? "var(--accent)" : "var(--border-strong)"}
          strokeWidth={active(3) ? 1.8 : 1.1}
          markerEnd={reached(3) ? "url(#arrow-accent)" : "url(#arrow-muted)"}
          fill="none"
          style={{ transition: "stroke 280ms ease" }}
        />
        {/* Row 2 connectors (right to left flow) */}
        <line
          x1="332"
          y1="196"
          x2="294"
          y2="196"
          stroke={reached(4) ? "var(--accent)" : "var(--border-strong)"}
          strokeWidth={active(4) ? 1.8 : 1.1}
          markerEnd={reached(4) ? "url(#arrow-accent)" : "url(#arrow-muted)"}
          style={{ transition: "stroke 280ms ease" }}
        />
        <line
          x1="164"
          y1="196"
          x2="126"
          y2="196"
          stroke={reached(5) ? "var(--accent)" : "var(--border-strong)"}
          strokeWidth={active(5) ? 1.8 : 1.1}
          markerEnd={reached(5) ? "url(#arrow-accent)" : "url(#arrow-muted)"}
          style={{ transition: "stroke 280ms ease" }}
        />

        {/* Node 01: Document */}
        <g
          onClick={() => {
            setStep(0);
            setPaused(true);
          }}
          className="cursor-pointer"
        >
          <rect
            x="10"
            y="18"
            width="116"
            height="88"
            rx="6"
            fill="var(--surface)"
            stroke={active(0) ? "var(--accent)" : "var(--border)"}
            strokeWidth={active(0) ? 1.6 : 1}
            style={{ transition: "stroke 250ms ease" }}
          />
          <text x="20" y="34" fontSize="8.5" fontFamily="IBM Plex Mono, monospace" fill={active(0) ? "var(--accent)" : "var(--text-subtle)"}>
            01 DOCUMENT
          </text>
          {/* Mini document illustration */}
          <rect x="44" y="42" width="44" height="52" rx="2" fill="var(--surface-elevated)" stroke="var(--border-strong)" strokeWidth="1" />
          <line x1="51" y1="53" x2="81" y2="53" stroke="var(--text-muted)" strokeWidth="1.2" />
          <line x1="51" y1="61" x2="81" y2="61" stroke="var(--text-subtle)" strokeWidth="1" />
          <line x1="51" y1="69" x2="77" y2="69" stroke="var(--text-subtle)" strokeWidth="1" />
          <line x1="51" y1="77" x2="79" y2="77" stroke="var(--text-subtle)" strokeWidth="1" />
          <text x="51" y="88" fontSize="6.5" fontFamily="IBM Plex Mono, monospace" fill="var(--text-subtle)">p. 1–3</text>
        </g>

        {/* Node 02: Chunking */}
        <g
          onClick={() => {
            setStep(1);
            setPaused(true);
          }}
          className="cursor-pointer"
        >
          <rect
            x="170"
            y="18"
            width="120"
            height="88"
            rx="6"
            fill="var(--surface)"
            stroke={active(1) ? "var(--accent)" : "var(--border)"}
            strokeWidth={active(1) ? 1.6 : 1}
            style={{ transition: "stroke 250ms ease" }}
          />
          <text x="180" y="34" fontSize="8.5" fontFamily="IBM Plex Mono, monospace" fill={active(1) ? "var(--accent)" : "var(--text-subtle)"}>
            02 CHUNKING
          </text>
          {[0, 1, 2].map((i) => {
            const sep = reached(1) ? i * 3 : 0;
            return (
              <rect
                key={i}
                x="184"
                y={45 + i * 16 + sep * 0.6}
                width="92"
                height="11"
                rx="2"
                fill={active(1) && i === 0 ? "var(--accent-soft)" : "var(--surface-elevated)"}
                stroke={active(1) && i === 0 ? "var(--accent)" : "var(--border-strong)"}
                strokeWidth="0.9"
                style={{ transition: "all 320ms cubic-bezier(0.22,1,0.36,1)" }}
              />
            );
          })}
          <text x="184" y="99" fontSize="6.5" fontFamily="IBM Plex Mono, monospace" fill="var(--text-subtle)">160w / 32w overlap</text>
        </g>

        {/* Node 03: Embeddings */}
        <g
          onClick={() => {
            setStep(2);
            setPaused(true);
          }}
          className="cursor-pointer"
        >
          <rect
            x="336"
            y="18"
            width="114"
            height="88"
            rx="6"
            fill="var(--surface)"
            stroke={active(2) ? "var(--accent)" : "var(--border)"}
            strokeWidth={active(2) ? 1.6 : 1}
            style={{ transition: "stroke 250ms ease" }}
          />
          <text x="346" y="34" fontSize="8.5" fontFamily="IBM Plex Mono, monospace" fill={active(2) ? "var(--accent)" : "var(--text-subtle)"}>
            03 VECTORS
          </text>
          {[0, 1, 2].map((row) => (
            <g key={row}>
              {[0, 1, 2, 3, 4, 5].map((col) => {
                const filled = (row + col) % 3 === 0 || (active(2) && row === 0);
                return (
                  <rect
                    key={col}
                    x={348 + col * 14}
                    y={46 + row * 15}
                    width="10"
                    height="9"
                    rx="1.5"
                    fill={
                      filled
                        ? active(2)
                          ? "var(--accent)"
                          : "var(--text-muted)"
                        : "var(--surface-elevated)"
                    }
                    opacity={filled ? (active(2) ? 0.85 : 0.45) : 1}
                    style={{ transition: "fill 260ms ease, opacity 260ms ease" }}
                  />
                );
              })}
            </g>
          ))}
          <text x="348" y="99" fontSize="6.5" fontFamily="IBM Plex Mono, monospace" fill="var(--text-subtle)">{embedLabel}</text>
        </g>

        {/* Node 04: Retrieval */}
        <g
          onClick={() => {
            setStep(3);
            setPaused(true);
          }}
          className="cursor-pointer"
        >
          <rect
            x="336"
            y="152"
            width="114"
            height="88"
            rx="6"
            fill="var(--surface)"
            stroke={active(3) ? "var(--accent)" : "var(--border)"}
            strokeWidth={active(3) ? 1.6 : 1}
            style={{ transition: "stroke 250ms ease" }}
          />
          <text x="346" y="168" fontSize="8.5" fontFamily="IBM Plex Mono, monospace" fill={active(3) ? "var(--accent)" : "var(--text-subtle)"}>
            04 RETRIEVAL
          </text>
          {[
            { label: "C1", w: 72, hi: true },
            { label: "C2", w: 48, hi: true },
            { label: "C3", w: 22, hi: false },
          ].map((b, i) => (
            <g key={b.label}>
              <text x="348" y={189 + i * 16} fontSize="7" fontFamily="IBM Plex Mono, monospace" fill="var(--text-muted)">
                {b.label}
              </text>
              <rect
                x="363"
                y={182 + i * 16}
                width="74"
                height="8"
                rx="1.5"
                fill="var(--surface-elevated)"
              />
              <rect
                x="363"
                y={182 + i * 16}
                width={reached(3) ? b.w : 8}
                height="8"
                rx="1.5"
                fill={b.hi && reached(3) ? "var(--accent)" : "var(--border-strong)"}
                style={{ transition: "width 380ms cubic-bezier(0.22,1,0.36,1), fill 260ms ease" }}
              />
            </g>
          ))}
          <text x="348" y="232" fontSize="6.5" fontFamily="IBM Plex Mono, monospace" fill="var(--text-subtle)">cosine · BM25 · RRF</text>
        </g>

        {/* Node 05: LLM */}
        <g
          onClick={() => {
            setStep(4);
            setPaused(true);
          }}
          className="cursor-pointer"
        >
          <rect
            x="170"
            y="152"
            width="120"
            height="88"
            rx="6"
            fill="var(--surface)"
            stroke={active(4) ? "var(--accent)" : "var(--border)"}
            strokeWidth={active(4) ? 1.6 : 1}
            style={{ transition: "stroke 250ms ease" }}
          />
          <text x="180" y="168" fontSize="8.5" fontFamily="IBM Plex Mono, monospace" fill={active(4) ? "var(--accent)" : "var(--text-subtle)"}>
            05 LLM GATE
          </text>
          <rect x="184" y="180" width="92" height="36" rx="3" fill="var(--surface-elevated)" stroke="var(--border-strong)" strokeWidth="0.9" />
          <text x="192" y="195" fontSize="7" fontFamily="IBM Plex Mono, monospace" fill={active(4) ? "var(--text)" : "var(--text-muted)"}>
            score ≥ threshold
          </text>
          <text x="192" y="207" fontSize="6.6" fontFamily="IBM Plex Mono, monospace" fill={active(4) ? "var(--accent)" : "var(--text-subtle)"}>
            {llmLabel}
          </text>
          <text x="184" y="232" fontSize="6.5" fontFamily="IBM Plex Mono, monospace" fill="var(--text-subtle)">strict context prompt</text>
        </g>

        {/* Node 06: Citation */}
        <g
          onClick={() => {
            setStep(5);
            setPaused(true);
          }}
          className="cursor-pointer"
        >
          <rect
            x="10"
            y="152"
            width="116"
            height="88"
            rx="6"
            fill="var(--surface)"
            stroke={active(5) ? "var(--success)" : "var(--border)"}
            strokeWidth={active(5) ? 1.6 : 1}
            style={{ transition: "stroke 250ms ease" }}
          />
          <text x="20" y="168" fontSize="8.5" fontFamily="IBM Plex Mono, monospace" fill={active(5) ? "var(--success)" : "var(--text-subtle)"}>
            06 CITATION
          </text>
          <line x1="22" y1="184" x2="108" y2="184" stroke="var(--text-muted)" strokeWidth="1.2" />
          <line x1="22" y1="194" x2="82" y2="194" stroke="var(--text-muted)" strokeWidth="1.2" />
          <rect
            x="87"
            y="187"
            width="23"
            height="13"
            rx="2.5"
            fill={active(5) ? "var(--success-soft)" : "var(--surface-elevated)"}
            stroke={active(5) ? "var(--success)" : "var(--border-strong)"}
            strokeWidth="0.9"
          />
          <text x="91" y="196.5" fontSize="6.8" fontFamily="IBM Plex Mono, monospace" fill={active(5) ? "var(--success)" : "var(--text-muted)"}>
            [C1]
          </text>
          <rect
            x="22"
            y="212"
            width="90"
            height="16"
            rx="3"
            fill={active(5) ? "var(--success-soft)" : "var(--surface-elevated)"}
          />
          <text x="29" y="223" fontSize="6.8" fontFamily="IBM Plex Mono, monospace" fill={active(5) ? "var(--success)" : "var(--text-subtle)"}>
            ✓ source verified
          </text>
        </g>

        {/* Bottom progress rail */}
        {STAGES.map((s, idx) => (
          <g
            key={s.key}
            onClick={() => {
              setStep(idx);
              setPaused(true);
            }}
            className="cursor-pointer"
          >
            <rect
              x={10 + idx * 74}
              y="260"
              width="66"
              height="3"
              rx="1.5"
              fill={idx === step ? "var(--accent)" : idx < step ? "var(--border-strong)" : "var(--surface-elevated)"}
              style={{ transition: "fill 250ms ease" }}
            />
          </g>
        ))}
      </svg>

      <p className="mt-2.5 text-xs text-[var(--text-muted)]">{STAGES[step].caption}</p>
    </div>
  );
}
