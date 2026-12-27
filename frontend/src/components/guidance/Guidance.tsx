import { useEffect, useId, useRef, useState } from "react";
import { GLOSSARY } from "../../data/glossary";

/* -------------------------------------------------------------------------- */
/* InfoTooltip                                                                */
/* -------------------------------------------------------------------------- */

interface InfoTooltipProps {
  termKey?: keyof typeof GLOSSARY;
  label?: string;
  text?: string;
  align?: "left" | "right" | "center";
  className?: string;
}

export function InfoTooltip({
  termKey,
  label,
  text,
  align = "center",
  className = "",
}: InfoTooltipProps) {
  const entry = termKey ? GLOSSARY[termKey] : undefined;
  const resolvedLabel = label ?? entry?.term ?? "Info";
  const resolvedText = text ?? entry?.short ?? "";
  const [open, setOpen] = useState(false);
  const tooltipId = useId();
  const wrapperRef = useRef<HTMLSpanElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    const onOutside = (e: MouseEvent) => {
      if (wrapperRef.current && !wrapperRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("mousedown", onOutside);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("mousedown", onOutside);
    };
  }, [open]);

  if (!resolvedText) return null;

  const posClass =
    align === "left"
      ? "left-0"
      : align === "right"
      ? "right-0"
      : "left-1/2 -translate-x-1/2";

  return (
    <span
      ref={wrapperRef}
      className={`relative inline-flex items-center align-middle ${className}`}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        aria-label={`About ${resolvedLabel}`}
        aria-expanded={open}
        aria-describedby={open ? tooltipId : undefined}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((prev) => !prev);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        className="inline-flex h-4 w-4 cursor-help items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--surface)] font-mono-tech text-[9px] font-semibold leading-none text-[var(--text-subtle)] transition hover:border-[var(--accent)] hover:text-[var(--accent)]"
      >
        i
      </button>

      {open && (
        <span
          id={tooltipId}
          role="tooltip"
          className={`animate-page-in absolute bottom-full z-50 mb-2 w-64 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] p-3 text-left text-[11px] font-normal normal-case tracking-normal leading-relaxed text-[var(--text-muted)] shadow-xl ${posClass}`}
        >
          <span className="mb-1 block font-sans text-[11px] font-semibold text-[var(--text)]">
            {resolvedLabel}
          </span>
          {resolvedText}
        </span>
      )}
    </span>
  );
}

/* -------------------------------------------------------------------------- */
/* LearnMorePanel                                                             */
/* -------------------------------------------------------------------------- */

interface LearnMorePanelProps {
  title: string;
  simple: string;
  implementation?: string;
  example?: string;
  whyItMatters?: string;
  className?: string;
}

export function LearnMorePanel({
  title,
  simple,
  implementation,
  example,
  whyItMatters,
  className = "",
}: LearnMorePanelProps) {
  const [open, setOpen] = useState(false);

  return (
    <div
      className={`rounded-lg border border-[var(--border)] bg-[var(--surface)] ${className}`}
    >
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
        className="flex w-full cursor-pointer items-center justify-between gap-2 px-3.5 py-2.5 text-left text-xs font-medium text-[var(--text)] transition hover:bg-[var(--surface-elevated)]/50"
      >
        <span className="flex items-center gap-2">
          <span className="inline-flex h-4 w-4 items-center justify-center rounded-full bg-[var(--accent-soft)] font-mono-tech text-[10px] font-semibold text-[var(--accent)]">
            ?
          </span>
          {title}
        </span>
        <span className="font-mono-tech text-[10px] text-[var(--text-subtle)]">
          {open ? "Hide" : "Learn more"}
        </span>
      </button>

      {open && (
        <div className="animate-page-in space-y-2.5 border-t border-[var(--border)] px-3.5 py-3 text-xs leading-relaxed text-[var(--text-muted)]">
          <div>
            <p className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-[var(--text-subtle)]">
              In simple terms
            </p>
            <p className="mt-0.5 text-[var(--text)]">{simple}</p>
          </div>
          {implementation && (
            <div>
              <p className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-[var(--text-subtle)]">
                How MiniRAG does it
              </p>
              <p className="mt-0.5">{implementation}</p>
            </div>
          )}
          {example && (
            <div className="rounded-md border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-[11px]">
              <span className="font-mono-tech text-[10px] font-semibold uppercase text-[var(--accent)]">
                Example:{" "}
              </span>
              {example}
            </div>
          )}
          {whyItMatters && (
            <div>
              <p className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-[var(--text-subtle)]">
                Why it matters
              </p>
              <p className="mt-0.5">{whyItMatters}</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
