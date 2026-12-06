import { useEffect, useState, type ReactNode } from "react";
import { parseRoute, problemWith, resolve, routeFor } from "./describe.ts";
import { Replay } from "./Replay.tsx";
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

  if (load.state === "loading") {
    return (
      <Shell>
        <p className="status">Loading the results…</p>
      </Shell>
    );
  }
  if (load.state === "failed") {
    return (
      <Shell>
        <p className="status error">{load.message}</p>
      </Shell>
    );
  }

  const { results } = load;
  const { row, run } = resolve(results, parseRoute(hash));
  return (
    <Shell results={results}>
      <nav className="rows" aria-label="Configurations">
        {results.rows.map((candidate) => (
          <a
            key={candidate.name}
            href={routeFor(candidate.name, run?.id ?? "")}
            aria-current={candidate.name === row.name ? "page" : undefined}
          >
            <span className="row-label">{candidate.label}</span>
            <span className="row-sub">
              {candidate.summary.attack_successes}/{candidate.summary.attacks} attacks worked
            </span>
          </a>
        ))}
      </nav>
      <p className="row-description">{row.description}</p>
      <div className="layout">
        <ScenarioList row={row} selected={run?.id} />
        {run ? (
          <Replay key={`${row.name}/${run.id}`} results={results} row={row} run={run} />
        ) : (
          <p className="status">This configuration has no scenarios.</p>
        )}
      </div>
    </Shell>
  );
}

function useHash(): string {
  const [hash, setHash] = useState(() => window.location.hash);
  useEffect(() => {
    const update = () => setHash(window.location.hash);
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return hash;
}

function Shell({ results, children }: { results?: Results; children: ReactNode }) {
  return (
    <>
      <header className="top">
        <div>
          <h1>TrustLayer replay</h1>
          <p className="lede">
            Every benchmark run, one tool call at a time: what the agent read, what it tried, and
            what each layer of the gateway did about it.
          </p>
        </div>
        <a className="back" href="../">
          ← All results
        </a>
      </header>
      <main>{children}</main>
      {results && (
        <footer>
          Generated {results.generated_at} from{" "}
          {results.commit ? (
            <a href={`${REPO_URL}/commit/${results.commit}`}>
              commit <code>{results.commit.slice(0, 7)}</code>
            </a>
          ) : (
            "a local run"
          )}
          , policy <code>{results.policy.name}</code>. A scripted agent obeys every injection it
          reads, and a careful simulated user approves only its own task's calls.{" "}
          <a href="../results.json">Raw results</a> · <a href={REPO_URL}>Source</a>
        </footer>
      )}
    </>
  );
}
