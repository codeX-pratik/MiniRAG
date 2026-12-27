/**
 * Subtle static archival paper texture & drafting grid.
 * Uses CSS variables so it stays calm and legible in both light and dark modes
 * with zero glowing orbs or distracting continuous motion.
 */
export function PaperBackground({ subtle = false }: { subtle?: boolean }) {
  return (
    <div
      className="pointer-events-none fixed inset-0 z-0 overflow-hidden bg-[var(--bg)]"
      aria-hidden="true"
    >
      <div className="lab-grain absolute inset-0" style={{ opacity: subtle ? 0.55 : 0.9 }} />
      <div
        className="absolute inset-0"
        style={{
          backgroundImage:
            "linear-gradient(to right, var(--line-ink) 1px, transparent 1px), linear-gradient(to bottom, var(--line-ink) 1px, transparent 1px)",
          backgroundSize: "72px 72px",
          opacity: subtle ? 0.35 : 0.65,
          maskImage:
            "radial-gradient(ellipse 90% 80% at 50% 35%, black 30%, transparent 100%)",
          WebkitMaskImage:
            "radial-gradient(ellipse 90% 80% at 50% 35%, black 30%, transparent 100%)",
        }}
      />
    </div>
  );
}
