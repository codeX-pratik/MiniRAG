import { useState } from "react";
import { ARCHITECTURE_STAGES } from "../data/benchmarks";
import { useInView } from "../hooks/useInView";

const STAGE_IO: Record<string, { input: string; output: string }> = {
  extract: { input: "PDF / TXT file", output: "Page text + metadata" },
  chunk: { input: "Clean page text", output: "160w overlapping chunks" },
  embed: { input: "Chunk / query text", output: "768-d float32 vectors" },
  retrieve: { input: "Query + index", output: "Top-K ranked passages" },
  ground: { input: "Passages + threshold", output: "Answer or 0ms refusal" },
  cite: { input: "Draft answer + IDs", output: "Validated [C#] / flags" },
};

function StageMiniDiagram({
  id,
  active,
}: {
  id: string;
  active: boolean;
}) {
  const stroke = active ? "var(--accent)" : "var(--text-muted)";
  const accentFill = active ? "var(--accent-soft)" : "var(--surface-elevated)";

  if (id === "extract") {
    return (
      <svg viewBox="0 0 220 90" className="h-20 w-full" aria-hidden="true">
        <rect x="24" y="14" width="46" height="62" rx="3" fill="var(--surface-elevated)" stroke="var(--border-strong)" />
        <text x="33" y="31" fontSize="8" fontFamily="IBM Plex Mono, monospace" fill="var(--text-muted)">%PDF-</text>
        <line x1="32" y1="42" x2="62" y2="42" stroke="var(--text-subtle)" strokeWidth="1.2" />
        <line x1="32" y1="51" x2="58" y2="51" stroke="var(--text-subtle)" strokeWidth="1.2" />
        <line x1="32" y1="60" x2="60" y2="60" stroke="var(--text-subtle)" strokeWidth="1.2" />
        <path d="M80 45 H114" stroke={stroke} strokeWidth="1.4" strokeDasharray="3 3" />
        <rect x="122" y="20" width="72" height="16" rx="2" fill={accentFill} stroke={stroke} strokeWidth="1" />
        <text x="130" y="31" fontSize="7.5" fontFamily="IBM Plex Mono, monospace" fill="var(--text)">page: 1</text>
        <rect x="122" y="40" width="72" height="16" rx="2" fill="var(--surface-elevated)" stroke="var(--border-strong)" strokeWidth="1" />
        <text x="130" y="51" fontSize="7.5" fontFamily="IBM Plex Mono, monospace" fill="var(--text-muted)">page: 2</text>
        <rect x="122" y="60" width="72" height="14" rx="2" fill="var(--surface-elevated)" stroke="var(--border-strong)" strokeWidth="1" />
        <text x="130" y="70" fontSize="6.5" fontFamily="IBM Plex Mono, monospace" fill="var(--text-subtle)">sha256 ok</text>
      </svg>
    );
  }
  if (id === "chunk") {
    return (
      <svg viewBox="0 0 220 90" className="h-20 w-full" aria-hidden="true">
        <rect x="18" y="28" width="90" height="22" rx="2" fill="var(--surface-elevated)" stroke="var(--border-strong)" />
        <rect x="86" y="28" width="22" height="22" rx="1" fill={accentFill} stroke={stroke} />
        <rect x="86" y="52" width="98" height="22" rx="2" fill="var(--surface-elevated)" stroke="var(--border-strong)" />
        <rect x="86" y="52" width="22" height="22" rx="1" fill={accentFill} stroke={stroke} />
        <text x="24" y="42" fontSize="7.5" fontFamily="IBM Plex Mono, monospace" fill="var(--text-muted)">160w chunk 0</text>
        <text x="115" y="66" fontSize="7.5" fontFamily="IBM Plex Mono, monospace" fill="var(--text-muted)">160w chunk 1</text>
        <text x="86" y="20" fontSize="7" fontFamily="IBM Plex Mono, monospace" fill={stroke}>32w overlap</text>
      </svg>
    );
  }
  if (id === "embed") {
    return (
      <svg viewBox="0 0 220 90" className="h-20 w-full" aria-hidden="true">
        {Array.from({ length: 12 }).map((_, idx) => {
          const h = 14 + ((idx * 17) % 44);
          return (
            <rect
              key={idx}
              x={22 + idx * 14.5}
              y={70 - h}
              width="9"
              height={h}
              rx="1.5"
              fill={idx % 3 === 0 ? stroke : "var(--border-strong)"}
              opacity={idx % 3 === 0 ? 0.88 : 0.6}
            />
          );
        })}
        <text x="22" y="84" fontSize="7" fontFamily="IBM Plex Mono, monospace" fill="var(--text-subtle)">
          L2-normalized float32 · 768 dimensions
        </text>
      </svg>
    );
  }
  if (id === "retrieve") {
    return (
      <svg viewBox="0 0 220 90" className="h-20 w-full" aria-hidden="true">
        {[
          { l: "Cosine", w: 112, c: stroke },
          { l: "BM25", w: 84, c: "var(--text-muted)" },
          { l: "RRF", w: 132, c: stroke },
        ].map((r, i) => (
          <g key={r.l}>
            <text x="18" y={30 + i * 22} fontSize="7.5" fontFamily="IBM Plex Mono, monospace" fill="var(--text-muted)">
              {r.l}
            </text>
            <rect x="62" y={22 + i * 22} width="136" height="10" rx="2" fill="var(--surface-elevated)" />
            <rect x="62" y={22 + i * 22} width={r.w} height="10" rx="2" fill={r.c} opacity="0.85" />
          </g>
        ))}
      </svg>
    );
  }
  if (id === "ground") {
    return (
      <svg viewBox="0 0 220 90" className="h-20 w-full" aria-hidden="true">
        <rect x="18" y="28" width="66" height="34" rx="4" fill={accentFill} stroke={stroke} />
        <text x="26" y="48" fontSize="7.5" fontFamily="IBM Plex Mono, monospace" fill="var(--text)">score ≥ τ</text>
        <path d="M84 37 H124" stroke="var(--success)" strokeWidth="1.2" />
        <text x="130" y="40" fontSize="7.5" fontFamily="IBM Plex Mono, monospace" fill="var(--success)">→ call LLM</text>
        <path d="M84 54 H124" stroke="var(--warning)" strokeWidth="1.2" strokeDasharray="3 2" />
        <text x="130" y="57" fontSize="7.5" fontFamily="IBM Plex Mono, monospace" fill="var(--warning)">→ refuse (0ms)</text>
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 220 90" className="h-20 w-full" aria-hidden="true">
      <rect x="20" y="18" width="84" height="24" rx="3" fill="var(--success-soft)" stroke="var(--success)" strokeWidth="0.9" />
      <text x="30" y="33" fontSize="8" fontFamily="IBM Plex Mono, monospace" fill="var(--success)">[C1] valid</text>
      <rect x="116" y="18" width="84" height="24" rx="3" fill="var(--danger-soft)" stroke="var(--danger)" strokeWidth="0.9" />
      <text x="125" y="33" fontSize="8" fontFamily="IBM Plex Mono, monospace" fill="var(--danger)">[C7] flagged</text>
      <line x1="20" y1="58" x2="200" y2="58" stroke="var(--border)" strokeWidth="1" />
      <text x="20" y="74" fontSize="7" fontFamily="IBM Plex Mono, monospace" fill="var(--text-subtle)">
        source integrity checked · never fabricated
      </text>
    </svg>
  );
}

export function ArchitectureStages() {
  const { ref, isVisible } = useInView<HTMLElement>(0.08);
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  return (
    <section
      id="architecture"
      ref={ref}
      className="border-t border-[var(--border)] bg-[var(--surface)]/55 py-20 lg:py-24"
    >
      <div className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="max-w-2xl">
          <p className="font-mono-tech text-[11px] font-medium uppercase tracking-[0.18em] text-[var(--accent)]">
            Architecture
          </p>
          <h2 className="font-editorial mt-2 text-[clamp(1.75rem,3vw,2.4rem)] leading-tight text-[var(--text)]">
            Six transparent stages. Zero hidden magic.
          </h2>
          <p className="mt-3 text-sm leading-relaxed text-[var(--text-muted)]">
            Every step lives in a small, typed, independently tested Python module. Hover a
            stage to inspect its schematic and module path.
          </p>
        </div>

        {/* Connected vertical timeline with alternating content/diagram */}
        <div className="relative mt-14">
          {/* Center vertical spine (desktop) */}
          <div
            className="absolute bottom-4 left-4 top-4 w-px bg-[var(--border)] lg:left-1/2"
            aria-hidden="true"
          >
            <div
              className="w-full bg-[var(--accent)] transition-all duration-700 ease-out"
              style={{ height: isVisible ? "100%" : "0%", opacity: 0.45 }}
            />
          </div>

          <div className="space-y-8 lg:space-y-12">
            {ARCHITECTURE_STAGES.map((stage, idx) => {
              const reversed = idx % 2 === 1;
              const isHovered = hoveredId === stage.id;
              return (
                <div
                  key={stage.id}
                  onMouseEnter={() => setHoveredId(stage.id)}
                  onMouseLeave={() => setHoveredId(null)}
                  className={`reveal-section relative grid grid-cols-1 items-center gap-5 pl-11 lg:grid-cols-2 lg:gap-14 lg:pl-0 ${
                    isVisible ? "is-visible" : ""
                  }`}
                  style={{ transitionDelay: `${Math.min(idx * 60, 320)}ms` }}
                >
                  {/* Node marker */}
                  <span
                    aria-hidden="true"
                    className={`absolute left-[11px] top-6 h-2.5 w-2.5 rounded-full border-2 transition lg:left-1/2 lg:top-1/2 lg:-translate-x-1/2 lg:-translate-y-1/2 ${
                      isHovered
                        ? "border-[var(--accent)] bg-[var(--accent)] scale-125"
                        : "border-[var(--border-strong)] bg-[var(--surface)]"
                    }`}
                  />

                  {/* Text block */}
                  <div className={reversed ? "lg:order-2 lg:pl-6" : "lg:order-1 lg:pr-6 lg:text-right"}>
                    <div
                      className={`inline-flex items-baseline gap-3 ${
                        reversed ? "" : "lg:flex-row-reverse"
                      }`}
                    >
                      <span className="font-editorial text-3xl text-[var(--accent)]/85">
                        {stage.num}
                      </span>
                      <h3 className="text-lg font-semibold tracking-tight text-[var(--text)]">
                        {stage.title}
                      </h3>
                    </div>
                    <p className="mt-1 font-mono-tech text-[11px] text-[var(--text-subtle)]">
                      {stage.module}
                    </p>
                    <p className="mt-2.5 text-sm leading-relaxed text-[var(--text-muted)]">
                      {stage.description}
                    </p>
                    <p className="mt-1.5 text-xs text-[var(--text-subtle)]">{stage.detail}</p>
                    {STAGE_IO[stage.id] && (
                      <div
                        className={`mt-3 flex flex-wrap gap-2 font-mono-tech text-[10px] ${
                          reversed ? "" : "lg:justify-end"
                        }`}
                      >
                        <span className="rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-0.5 text-[var(--text-muted)]">
                          In: {STAGE_IO[stage.id].input}
                        </span>
                        <span className="rounded border border-[var(--border)] bg-[var(--surface-elevated)] px-2 py-0.5 text-[var(--text)]">
                          Out: {STAGE_IO[stage.id].output}
                        </span>
                      </div>
                    )}
                  </div>

                  {/* Schematic card */}
                  <div className={reversed ? "lg:order-1 lg:pr-6" : "lg:order-2 lg:pl-6"}>
                    <div
                      className={`rounded-xl border bg-[var(--surface)] p-4 transition-colors duration-200 ${
                        isHovered
                          ? "border-[var(--accent)]/60"
                          : "border-[var(--border)]"
                      }`}
                    >
                      <StageMiniDiagram id={stage.id} active={isHovered} />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
}
