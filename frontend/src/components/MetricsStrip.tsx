import { useEffect, useState } from "react";
import { useInView } from "../hooks/useInView";
import { InfoTooltip } from "./guidance/Guidance";

interface MetricItem {
  target: number;
  decimals: number;
  suffix: string;
  label: string;
  sub: string;
  tooltip: string;
}

const BASE_METRICS: MetricItem[] = [
  {
    target: 0.3,
    decimals: 2,
    suffix: " ms",
    label: "Dense retrieval P95",
    sub: "Retrieval-only on sample corpus",
    tooltip:
      "NumPy cosine search over cached float32 vectors only (exact value: 0.304 ms). Excludes embedding API call, LLM inference, and network latency.",
  },
  {
    target: 768,
    decimals: 0,
    suffix: "-d",
    label: "Embedding dimensions",
    sub: "gemini-embedding-001 · L2-normalized",
    tooltip:
      "Each chunk and query is encoded into a 768-dimensional float32 vector via Gemini REST API (or 384-d when running optional local MiniLM benchmarks).",
  },
  {
    target: 78,
    decimals: 0,
    suffix: "/78",
    label: "Automated tests passing",
    sub: "pytest · Python 3.14.11",
    tooltip:
      "Covers PDF/TXT extraction, page limits, MIME guard, chunk overlap, cosine math, SQLite migration & cascades, BM25/RRF, citation validation, prompt-injection delimiters, Gemini embeddings, Groq retries & auth fail-fast, workspace isolation, rate limits, concurrency, Eval Lab, and FastAPI errors.",
  },
];

function CountValue({
  item,
  active,
}: {
  item: MetricItem;
  active: boolean;
}) {
  const [value, setValue] = useState(0);

  useEffect(() => {
    if (!active) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setValue(item.target);
      return;
    }

    const duration = 680;
    const start = performance.now();
    let raf = 0;

    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      setValue(item.target * eased);
      if (progress < 1) {
        raf = requestAnimationFrame(tick);
      } else {
        setValue(item.target);
      }
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [active, item.target]);

  return (
    <span>
      {value.toFixed(item.decimals)}
      {item.suffix}
    </span>
  );
}

export function MetricsStrip({
  embeddingDim,
  embeddingModel,
}: {
  embeddingDim?: number;
  embeddingModel?: string;
}) {
  const { ref, isVisible } = useInView<HTMLElement>(0.2);

  const metrics: MetricItem[] = BASE_METRICS.map((item, idx) =>
    idx === 1 && embeddingDim
      ? {
          ...item,
          target: embeddingDim,
          sub: `${(embeddingModel ?? "gemini-embedding-001").replace(/^gemini:|:?\d+$/g, "")} · L2-normalized`,
        }
      : item
  );

  return (
    <section
      ref={ref}
      aria-label="Measured project metrics"
      className="border-y border-[var(--border)] bg-[var(--surface)]/75"
    >
      <div className="mx-auto grid max-w-6xl grid-cols-1 divide-y divide-[var(--border)] sm:grid-cols-3 sm:divide-x sm:divide-y-0">
        {metrics.map((item) => (
          <div key={item.label} className="group relative px-6 py-7 sm:px-8">
            <div className="flex items-baseline justify-between gap-2">
              <div className="font-editorial text-[clamp(2rem,3.6vw,2.75rem)] leading-none tracking-tight text-[var(--text)]">
                <CountValue item={item} active={isVisible} />
              </div>
              <InfoTooltip label={item.label} text={item.tooltip} align="right" />
            </div>
            <p className="mt-2.5 text-sm font-medium text-[var(--text)]">{item.label}</p>
            <p className="mt-0.5 font-mono-tech text-[11px] text-[var(--text-muted)]">
              {item.sub}
            </p>
          </div>
        ))}
      </div>
    </section>
  );
}
