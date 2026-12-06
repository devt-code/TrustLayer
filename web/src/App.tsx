import { useEffect, useState, type ReactNode } from "react";
import { fullConfiguration, parseRoute, problemWith, resolve, resultsRoute } from "./describe.ts";
import { Hero } from "./Hero.tsx";
import { Icon, Logo } from "./icons.tsx";
import { Replay } from "./Replay.tsx";
import { ResultsTable } from "./Results.tsx";
import { ScenarioList } from "./ScenarioList.tsx";
import type { Results } from "./types.ts";

// The site keeps this app in its replay/ folder, next to the results file.
const RESULTS_URL = "../results.json";
const REPO_URL = "https://github.com/devt-code/TrustLayer";

type Load =
  | { state: "loading" }
  | { state: "failed"; message: string }
  | { state: "ready"; results: Results };

export function App() {
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const hash = useHash();

  useEffect(() => {
    let cancelled = false;
    fetch(RESULTS_URL)
      .then(async (response) => {
        if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
        return (await response.json()) as unknown;
      })
      .then((data) => {
        if (cancelled) return;
        const problem = problemWith(data);
        setLoad(problem ? { state: "failed", message: problem } : { state: "ready", results: data as Results });
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        const reason = error instanceof Error ? error.message : String(error);
        setLoad({ state: "failed", message: `The results file couldn't be loaded (${reason}).` });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const route = parseRoute(hash);
  if (load.state !== "ready") {
    return (
      <Shell view={route.view}>
        <div className={load.state === "failed" ? "loading error" : "loading"}>
          {load.state === "failed" ? load.message : <span className="spinner" aria-label="Loading the results" />}
        </div>
      </Shell>
    );
  }

  const { results } = load;
  const { row, run } = resolve(results, route);
  return (
    <Shell view={route.view} rowName={row.name}>
      <div className="layout">
        <ScenarioList row={row} selected={route.view === "replay" ? run?.id : undefined} />
        <main className="main">
          {route.view === "replay" && <Hero results={results} full={fullConfiguration(results)} />}
          {route.view === "results" ? (
            <ResultsTable results={results} row={row} />
          ) : run ? (
            <Replay
              key={`${row.name}/${run.id}/${route.play ? "play" : ""}`}
              results={results}
              row={row}
              run={run}
              autoplay={route.play === true}
            />
          ) : (
            <p className="loading">This configuration has no scenarios.</p>
          )}
          <Footer results={results} />
        </main>
      </div>
    </Shell>
  );
}

function useHash(): string {
  const [hash, setHash] = useState(() => window.location.hash);
  useEffect(() => {
    const update = () => {
      setHash(window.location.hash);
      window.scrollTo({ top: 0 });
    };
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return hash;
}

function Shell({ view, rowName, children }: { view: "replay" | "results"; rowName?: string; children: ReactNode }) {
  return (
    <>
      <header className="nav">
        <a className="logo" href="#/" aria-label="TrustLayer, home">
          <Logo size={26} />
          <span>TrustLayer</span>
        </a>
        <nav className="tabs" aria-label="Views">
          <a href="#/" aria-current={view === "replay" ? "page" : undefined}>
            Replays
          </a>
          <a href={resultsRoute(rowName)} aria-current={view === "results" ? "page" : undefined}>
            Results
          </a>
        </nav>
        <div className="nav-right">
          <span className="recorded" title="Every run was recorded by the benchmark; nothing here calls a live model">
            <Icon name="info" size={14} />
            Recorded replay · scripted agent · simulated user
          </span>
          <a className="nav-link" href={REPO_URL}>
            <Icon name="code" size={15} />
            GitHub
          </a>
        </div>
      </header>
      {children}
    </>
  );
}

function Footer({ results }: { results: Results }) {
  return (
    <footer className="footer">
      <p>
        Every run uses a scripted agent that obeys every injection it reads, and a careful simulated
        user who approves only the calls its own task needs. Generated {results.generated_at}
        {results.commit ? ` from commit ${results.commit.slice(0, 7)}` : ""} with the{" "}
        <code>{results.policy.name}</code> policy. <a href="../">Static results page</a> ·{" "}
        <a href="../results.json">Raw results</a>
      </p>
    </footer>
  );
}
