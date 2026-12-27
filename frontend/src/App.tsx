import { useEffect, useState } from "react";
import { EvalLab } from "./components/EvalLab";
import { LandingPage } from "./components/LandingPage";
import { Workspace } from "./components/Workspace";
import { useTheme } from "./hooks/useTheme";

type AppView = "landing" | "workspace" | "eval";

function getViewFromHash(): AppView {
  if (typeof window === "undefined") return "landing";
  if (window.location.hash === "#workspace") return "workspace";
  if (window.location.hash === "#eval") return "eval";
  return "landing";
}

function App() {
  const { theme, toggleTheme } = useTheme();
  const [view, setView] = useState<AppView>(getViewFromHash);

  useEffect(() => {
    const onHashChange = () => setView(getViewFromHash());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const navigate = (next: AppView) => {
    setView(next);
    if (next === "landing") {
      window.history.pushState(null, "", window.location.pathname);
    } else {
      window.location.hash = next;
    }
    window.scrollTo({ top: 0, behavior: "auto" });
  };

  if (view === "workspace") {
    return (
      <Workspace
        theme={theme}
        onToggleTheme={toggleTheme}
        onBackHome={() => navigate("landing")}
        onOpenEval={() => navigate("eval")}
      />
    );
  }

  if (view === "eval") {
    return (
      <EvalLab
        theme={theme}
        onToggleTheme={toggleTheme}
        onBackHome={() => navigate("landing")}
        onOpenWorkspace={() => navigate("workspace")}
      />
    );
  }

  return (
    <LandingPage
      theme={theme}
      onToggleTheme={toggleTheme}
      onEnterApp={() => navigate("workspace")}
      onOpenEval={() => navigate("eval")}
    />
  );
}

export default App;
