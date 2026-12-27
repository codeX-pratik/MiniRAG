import { useEffect, useState } from "react";
import type { Theme } from "../hooks/useTheme";

interface NavbarProps {
  theme: Theme;
  onToggleTheme: () => void;
  onOpenWorkspace: () => void;
  onOpenEval: () => void;
  onOpenHelp: () => void;
}

const NAV_ITEMS = [
  { id: "overview", label: "Overview" },
  { id: "architecture", label: "Architecture" },
  { id: "benchmarks", label: "Benchmarks" },
  { id: "limitations", label: "Docs" },
];

export function BrandMark() {
  return (
    <svg
      width="20"
      height="20"
      viewBox="0 0 20 20"
      fill="none"
      className="shrink-0"
      aria-hidden="true"
    >
      <rect
        x="2"
        y="2"
        width="16"
        height="16"
        rx="2.5"
        stroke="currentColor"
        strokeWidth="1.4"
      />
      <line x1="5.5" y1="6.5" x2="14.5" y2="6.5" stroke="currentColor" strokeWidth="1.2" />
      <line x1="5.5" y1="10" x2="11.5" y2="10" stroke="var(--accent)" strokeWidth="1.6" />
      <line x1="5.5" y1="13.5" x2="13.5" y2="13.5" stroke="currentColor" strokeWidth="1.2" />
      <circle cx="14.2" cy="10" r="1.2" fill="var(--accent)" />
    </svg>
  );
}

export function ThemeToggle({
  theme,
  onToggle,
}: {
  theme: Theme;
  onToggle: () => void;
}) {
  return (
    <button
      onClick={onToggle}
      type="button"
      aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
      title={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
      className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-md border border-[var(--border)] bg-[var(--surface)] text-[var(--text-muted)] transition hover:border-[var(--border-strong)] hover:text-[var(--text)] active:scale-95"
    >
      {theme === "light" ? (
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
          <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
        </svg>
      ) : (
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
        </svg>
      )}
    </button>
  );
}

export function Navbar({ theme, onToggleTheme, onOpenWorkspace, onOpenEval, onOpenHelp }: NavbarProps) {
  const [scrolled, setScrolled] = useState(false);
  const [activeId, setActiveId] = useState("overview");
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    const elements = NAV_ITEMS.map((item) => document.getElementById(item.id)).filter(
      (el): el is HTMLElement => el !== null
    );
    if (!elements.length) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible[0]?.target.id) {
          setActiveId(visible[0].target.id);
        }
      },
      { rootMargin: "-25% 0px -55% 0px", threshold: [0.1, 0.35, 0.6] }
    );

    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, []);

  return (
    <header
      className={`sticky top-0 z-40 transition-colors duration-200 ${
        scrolled
          ? "border-b border-[var(--border)] bg-[var(--bg)]/92 backdrop-blur-md"
          : "border-b border-transparent bg-transparent"
      }`}
    >
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-4 sm:px-6">
        {/* Left: Wordmark */}
        <a
          href="#overview"
          className="flex items-center gap-2.5 text-[var(--text)] transition hover:opacity-80"
        >
          <BrandMark />
          <span className="font-editorial text-[19px] tracking-tight">MiniRAG</span>
        </a>

        {/* Center: Nav links with active underline */}
        <nav className="hidden items-center gap-1 md:flex" aria-label="Primary">
          {NAV_ITEMS.map((item) => {
            const isActive = activeId === item.id;
            return (
              <a
                key={item.id}
                href={`#${item.id}`}
                onClick={() => setActiveId(item.id)}
                className={`relative px-3 py-1.5 text-[13px] font-medium transition-colors ${
                  isActive
                    ? "text-[var(--text)]"
                    : "text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                {item.label}
                <span
                  className={`absolute bottom-0 left-3 right-3 h-[1.5px] bg-[var(--accent)] transition-transform duration-200 ${
                    isActive ? "scale-x-100" : "scale-x-0"
                  }`}
                  style={{ transformOrigin: "left center" }}
                />
              </a>
            );
          })}
        </nav>

        {/* Right: Actions */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onOpenEval}
            className="hidden h-8 cursor-pointer items-center rounded-md border border-[var(--border)] bg-[var(--surface)] px-2.5 font-mono-tech text-[11px] font-medium text-[var(--accent)] transition hover:border-[var(--accent)] sm:inline-flex"
          >
            Eval Lab
          </button>
          <button
            type="button"
            onClick={onOpenHelp}
            aria-label="Open help and glossary"
            className="hidden h-8 cursor-pointer items-center gap-1 rounded-md border border-[var(--border)] bg-[var(--surface)] px-2.5 font-mono-tech text-[11px] font-medium text-[var(--text-muted)] transition hover:border-[var(--border-strong)] hover:text-[var(--text)] sm:inline-flex"
          >
            Help
          </button>
          <ThemeToggle theme={theme} onToggle={onToggleTheme} />
          <button
            type="button"
            onClick={onOpenWorkspace}
            className="hidden h-8 cursor-pointer items-center rounded-md bg-[var(--text)] px-3.5 text-xs font-medium text-[var(--bg)] transition hover:opacity-88 active:scale-[0.98] sm:inline-flex"
          >
            Open Workspace
          </button>

          {/* Mobile menu button */}
          <button
            type="button"
            aria-label="Toggle navigation menu"
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen((prev) => !prev)}
            className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-md border border-[var(--border)] bg-[var(--surface)] text-[var(--text)] md:hidden"
          >
            {mobileOpen ? (
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                <path d="M18 6 6 18M6 6l12 12" />
              </svg>
            ) : (
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                <path d="M4 7h16M4 12h16M4 17h16" />
              </svg>
            )}
          </button>
        </div>
      </div>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="animate-page-in border-t border-[var(--border)] bg-[var(--surface)] px-4 pb-4 pt-3 md:hidden">
          <nav className="flex flex-col gap-1">
            {NAV_ITEMS.map((item) => (
              <a
                key={item.id}
                href={`#${item.id}`}
                onClick={() => {
                  setActiveId(item.id);
                  setMobileOpen(false);
                }}
                className={`rounded-md px-3 py-2 text-sm font-medium ${
                  activeId === item.id
                    ? "bg-[var(--surface-elevated)] text-[var(--text)]"
                    : "text-[var(--text-muted)]"
                }`}
              >
                {item.label}
              </a>
            ))}
          </nav>
          <div className="mt-3 flex gap-2 border-t border-[var(--border)] pt-3">
            <button
              type="button"
              onClick={() => {
                setMobileOpen(false);
                onOpenEval();
              }}
              className="flex-1 cursor-pointer rounded-md border border-[var(--accent)]/50 py-2 text-center text-xs font-medium text-[var(--accent)]"
            >
              Eval Lab
            </button>
            <button
              type="button"
              onClick={() => {
                setMobileOpen(false);
                onOpenHelp();
              }}
              className="flex-1 cursor-pointer rounded-md border border-[var(--border)] py-2 text-center text-xs font-medium text-[var(--text-muted)]"
            >
              Help
            </button>
            <button
              type="button"
              onClick={() => {
                setMobileOpen(false);
                onOpenWorkspace();
              }}
              className="flex-1 cursor-pointer rounded-md bg-[var(--text)] py-2 text-xs font-medium text-[var(--bg)]"
            >
              Workspace
            </button>
          </div>
        </div>
      )}
    </header>
  );
}
