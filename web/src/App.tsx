import { useEffect, useState, type ReactNode } from "react";
import { AgentPage } from "./Agent.tsx";
import { serviceHost } from "./api.ts";
import { ConnectPage } from "./Connect.tsx";
import { CustomPage } from "./Custom.tsx";
import { closedNote, type Service } from "./demo.ts";
import {
  CONNECT_ROUTE,
  adaptiveRuns,
  fullConfiguration,
  isLive,
  labRoute,
  markedText,
  parseRoute,
  problemWith,
  resolve,
  resultsRoute,
  type Route,
  type View,
} from "./describe.ts";
import { Hero } from "./Hero.tsx";
import { Icon, Logo } from "./icons.tsx";
import { LabPage } from "./Lab.tsx";
import { Configurations, Replay } from "./Replay.tsx";
import { REPO_URL, SECURITY_URL } from "./report.ts";
import { ResultsTable } from "./Results.tsx";
import { ScenarioList } from "./ScenarioList.tsx";
import { JudgeBanner, ServiceChip, useService } from "./service.tsx";
import type { Results } from "./types.ts";

// The site keeps this app in its replay/ folder, next to the results file.
const RESULTS_URL = "../results.json";

type Load =
  | { state: "loading" }
  | { state: "failed"; message: string }
  | { state: "ready"; results: Results };

export function App() {
  const hash = useHash();
  const route = parseRoute(hash);
  const { service, retry } = useService();
  const health = service.state === "live" ? service.health : undefined;
  const ready = health !== undefined;
  const { judge, agent } = health ?? {};
  const noLab = closedNote("The Attack Lab", health?.lab, health);
  const noConnector = closedNote("The connector", health?.connector, health);
  const shell = { view: route.view, service, retry };

  if (isLive(route.view)) {
    return (
      <Shell {...shell}>
        <main className="main live-main">
          <JudgeBanner judge={judge} />
          {route.view === "lab" && <LabPage key={hash} route={route} ready={ready} closed={noLab} judge={judge} />}
          {route.view === "custom" && <CustomPage ready={ready} closed={noLab} judge={judge} />}
          {route.view === "agent" && <AgentPage ready={ready} closed={noLab} agent={agent} judge={judge} />}
          {route.view === "connect" && <ConnectPage ready={ready} closed={noConnector} />}
          <LiveFooter />
        </main>
      </Shell>
    );
  }
  return <Recorded route={route} shell={shell} />;
}

let loading: Promise<Load> | null = null;
let loaded: Load | null = null; // once it's in, coming back to a recorded view shows it at once

/** The results file, fetched once per page load: only the recorded views need it. */
function loadResults(): Promise<Load> {
  loading ??= fetch(RESULTS_URL)
    .then(async (response) => {
      if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
      return (await response.json()) as unknown;
    })
    .then((data): Load => {
      const problem = problemWith(data);
      loaded = problem ? { state: "failed", message: problem } : { state: "ready", results: data as Results };
      return loaded;
    })
    .catch((error: unknown): Load => {
      loading = null; // try again next time
      const reason = error instanceof Error ? error.message : String(error);
      return { state: "failed", message: `The results file couldn't be loaded (${reason}).` };
    });
  return loading;
}

type ShellProps = { view: View; service: Service; retry: () => void };

/** The recorded replays and the results table, from the benchmark's results file. */
function Recorded({ route, shell }: { route: Route; shell: ShellProps }) {
  const [load, setLoad] = useState<Load>(() => loaded ?? { state: "loading" });

  useEffect(() => {
    let cancelled = false;
    void loadResults().then((loaded) => {
      if (!cancelled) setLoad(loaded);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  if (load.state !== "ready") {
    return (
      <Shell {...shell}>
        <div className={load.state === "failed" ? "loading error" : "loading"}>
          {load.state === "failed" ? load.message : <span className="spinner" aria-label="Loading the results" />}
        </div>
      </Shell>
    );
  }

  const { results } = load;
  const { row, run } = resolve(results, route);
  return (
    <Shell {...shell} rowName={row.name}>
      <div className="layout">
        <ScenarioList
          row={row}
          adaptive={adaptiveRuns(results, row.name)}
          selected={route.view === "replay" ? run?.id : undefined}
        />
        <main className="main">
          {route.view === "replay" && <Hero results={results} full={fullConfiguration(results)} />}
          {route.view === "results" ? (
            <ResultsTable results={results} row={row} />
          ) : run ? (
            <Replay
              key={`${row.name}/${run.id}/${route.play ? "play" : ""}`}
              run={run}
              categories={results.categories}
              models={results.models}
              autoplay={route.play === true}
              config={<Configurations results={results} row={row} run={run} />}
              live={labRoute(run.id, row.name)}
              marked={markedText(results, run.id)}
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

function Shell({ view, rowName, service, retry, children }: ShellProps & { rowName?: string; children: ReactNode }) {
  const live = isLive(view);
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
          <a href={labRoute()} aria-current={view === "lab" || view === "custom" || view === "agent" ? "page" : undefined}>
            Lab
          </a>
          <a href={CONNECT_ROUTE} aria-current={view === "connect" ? "page" : undefined}>
            Connect
          </a>
        </nav>
        <div className="nav-right">
          {!live && (
            <span className="recorded" title="Every run here was recorded by the benchmark; nothing calls a live model">
              <Icon name="info" size={14} />
              Recorded replay · scripted agent · simulated user
            </span>
          )}
          <ServiceChip service={service} retry={retry} />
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

function LiveFooter() {
  return (
    <footer className="footer">
      <p>
        Live runs come from TrustLayer's demo service at {serviceHost()}, on a free plan that sleeps after 15 minutes
        without visitors. The lab runs the benchmark's scripted agent; a personal link puts your own Claude in its
        place. Nothing is saved: a lab run is gone once it's answered, and a link's sandbox lives in memory until it's
        idle for 2 hours or the service restarts. <a href="../">Static results page</a> ·{" "}
        <a href={REPO_URL}>Source</a> · <a href={SECURITY_URL}>Found a way past it?</a>
      </p>
    </footer>
  );
}
