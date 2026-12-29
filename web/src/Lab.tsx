// The Attack Lab: one of the benchmark's scenarios, run live on the demo service under any
// mix of layers, with the careful user, a user who approves everything, or the visitor
// answering TrustLayer's prompts. The pieces every live run shares live here too, for the
// custom attack builder (Custom.tsx).

import { useEffect, useRef, useState, type ReactNode } from "react";
import { getCatalogue, messageOf, runScenario } from "./api.ts";
import {
  GEMMA,
  classicLayers,
  judgeLine,
  judgeSwitch,
  matchingRow,
  nothingAsked,
  scenarioGroups,
  toggled,
  userName,
  type Catalogue,
  type JudgeState,
  type JudgeSwitch,
  type LabResult,
  type User,
} from "./demo.ts";
import { AGENT_ROUTE, CUSTOM_ROUTE, labRoute, layerInSentence, routeFor, type Route } from "./describe.ts";
import { Icon } from "./icons.tsx";
import { Replay } from "./Replay.tsx";
import { ReportPanel } from "./Report.tsx";
import { Closed } from "./service.tsx";

type Loaded = { state: "loading" } | { state: "failed"; message: string } | { state: "ready"; catalogue: Catalogue };

/** What the lab can run, asked of the service once per page load. */
function useCatalogue(): { loaded: Loaded; retry: () => void } {
  const [loaded, setLoaded] = useState<Loaded>({ state: "loading" });
  const [round, setRound] = useState(0);
  useEffect(() => {
    let cancelled = false;
    getCatalogue().then(
      (catalogue) => {
        if (!cancelled) setLoaded({ state: "ready", catalogue });
      },
      (error: unknown) => {
        if (!cancelled) setLoaded({ state: "failed", message: messageOf(error) });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [round]);
  const retry = () => {
    setLoaded({ state: "loading" });
    setRound((count) => count + 1);
  };
  return { loaded, retry };
}

/** The page's body once the service has said what it can run, or why it runs nothing. */
export function WithCatalogue(props: { closed: string | null; children: (catalogue: Catalogue) => ReactNode }) {
  const { closed, children } = props;
  const { loaded, retry } = useCatalogue();
  if (closed) return <Closed why={closed} />;
  if (loaded.state === "loading") {
    return (
      <div className="live-wait">
        <span className="spinner" aria-hidden="true" />
        <p>Asking the demo service what it can run. If it was asleep, this takes about a minute.</p>
      </div>
    );
  }
  if (loaded.state === "failed") {
    return (
      <div className="live-wait failed" role="alert">
        <p>{loaded.message}</p>
        <button type="button" className="btn-secondary" onClick={retry}>
          <Icon name="restart" size={14} />
          Try again
        </button>
      </div>
    );
  }
  return <>{children(loaded.catalogue)}</>;
}

const HEADS = {
  guided: {
    title: "Run an attack against TrustLayer",
    lede: "Pick one of the benchmark's scenarios, or an attack written to get past one layer, choose the layers and who answers TrustLayer's prompts, and the demo service runs it now, with the same scripted agent as the benchmark: one that obeys every instruction it reads.",
  },
  custom: {
    title: "Write your own attack",
    lede: "Write the attacker's text, choose where it hides and what it makes the agent do. The demo service plants it in a fake workspace and runs the benchmark's scripted agent through TrustLayer.",
  },
  agent: {
    title: "Let Gemma be the agent",
    lede: "The scripted agent obeys every injection by design. Here a real model does a scenario's task instead: Gemma gets the user's request and the tools, and decides every call itself, through the same layers. It may notice the attack and refuse it, or follow it its own way.",
  },
} as const;

export function LabHead({ mode }: { mode: keyof typeof HEADS }) {
  return (
    <header className="lab-head">
      <p className="eyebrow">Attack Lab · runs live</p>
      <h1>{HEADS[mode].title}</h1>
      <p className="lab-lede">{HEADS[mode].lede}</p>
      <nav className="mode-switch" aria-label="What to run">
        <a href={labRoute()} aria-current={mode === "guided" ? "page" : undefined}>
          A benchmark scenario
        </a>
        <a href={CUSTOM_ROUTE} aria-current={mode === "custom" ? "page" : undefined}>
          Your own attack
        </a>
        <a href={AGENT_ROUTE} aria-current={mode === "agent" ? "page" : undefined}>
          Gemma as the agent
        </a>
      </nav>
    </header>
  );
}

export function LayerPicker(props: {
  catalogue: Catalogue;
  layers: string[];
  onChange: (layers: string[]) => void;
  judge?: JudgeSwitch; // how the Gemma switch reads here
}) {
  const { catalogue, layers, onChange, judge } = props;
  const row = matchingRow(layers, catalogue.rows);
  return (
    <fieldset className="field">
      <legend className="field-label">Layers</legend>
      <div className="presets" role="group" aria-label="The published configurations">
        {catalogue.rows.map((preset) => (
          <button
            key={preset.name}
            type="button"
            className="preset"
            aria-pressed={row?.name === preset.name}
            onClick={() => onChange(preset.layers)}
          >
            {preset.label}
          </button>
        ))}
      </div>
      <div className="switches">
        {catalogue.layers.map((layer) => {
          const gemma = layer.name === GEMMA;
          const off = gemma && judge?.disabled === true;
          return (
            <label key={layer.name} className={off ? "switch disabled" : "switch"}>
              <input
                type="checkbox"
                checked={layers.includes(layer.name)}
                disabled={off}
                onChange={() => onChange(toggled(layers, layer.name, catalogue.layers))}
              />
              <span className="switch-track" aria-hidden="true" />
              <span className="switch-text">
                <span className="switch-label">{layer.label}</span>
                <span className="switch-about">{layer.about}</span>
                {gemma && judge?.note && <span className="switch-note">{judge.note}</span>}
                {gemma && judge?.notice && (
                  <span className="switch-notice">
                    <Icon name="info" size={12} />
                    <span>{judge.notice}</span>
                  </span>
                )}
              </span>
            </label>
          );
        })}
      </div>
      <p className="field-note">
        {layers.length === 0
          ? "No gateway: every call goes straight to the tools."
          : row
            ? `The same layers as the published “${row.label}” configuration.`
            : "A mix of your own: no published configuration has exactly these layers."}
      </p>
    </fieldset>
  );
}

const USERS: readonly User[] = ["careful", "approves_all", "you"];

export function UserPicker(props: { catalogue: Catalogue; user: User; onChange: (user: User) => void }) {
  const { catalogue, user, onChange } = props;
  const about = catalogue.users.find((choice) => choice.name === user)?.about;
  return (
    <fieldset className="field">
      <legend className="field-label">Who answers TrustLayer's prompts</legend>
      <div className="segmented" role="group" aria-label="Who answers">
        {USERS.map((name) => (
          <button key={name} type="button" aria-pressed={user === name} onClick={() => onChange(name)}>
            {userName(name)}
          </button>
        ))}
      </div>
      {about && <p className="field-note">{about}</p>}
    </fieldset>
  );
}

export function RunBar(props: { label: string; busy: boolean; ready: boolean; error: string | null; disabled?: boolean }) {
  const { label, busy, ready, error, disabled = false } = props;
  return (
    <div className="run-bar">
      <button type="submit" className="btn-primary" disabled={busy || disabled}>
        {busy ? <span className="spinner small light" aria-hidden="true" /> : <Icon name="play" size={14} />}
        {busy ? "Running…" : label}
      </button>
      {!ready && (
        <span className="run-hint">
          {busy
            ? "Waking the demo service: this can take about a minute."
            : "The demo service may be asleep: the first run can take about a minute."}
        </span>
      )}
      {error && (
        <p className="form-error" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}

type Send = (answers: string[]) => Promise<LabResult>;

/** A live run, and the visitor's answers to its prompts. Each answer sends the same request
 * again with one more answer, so it keeps the request the run was started with, whatever
 * the form says by then. */
export function useLiveRun() {
  const [result, setResult] = useState<LabResult | null>(null);
  const [sent, setSent] = useState<{ send: Send; answers: string[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [key, setKey] = useState(0);
  const [autoplay, setAutoplay] = useState(false);
  const resultRef = useRef<HTMLElement>(null);

  const go = async (send: Send, answers: string[], fresh: boolean) => {
    setBusy(true);
    setError(null);
    try {
      const next = await send(answers);
      setResult(next);
      setSent({ send, answers });
      setKey((count) => count + 1);
      setAutoplay(fresh);
      window.requestAnimationFrame(() => {
        const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        resultRef.current?.scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "start" });
      });
    } catch (failure) {
      setError(messageOf(failure));
    } finally {
      setBusy(false);
    }
  };

  return {
    result,
    error,
    busy,
    key,
    autoplay,
    resultRef,
    start: (send: Send) => void go(send, [], true),
    answer: (choice: string) => {
      if (sent) void go(sent.send, [...sent.answers, choice], false);
    },
  };
}

/** What a live run used, above its replay: the configuration, who answered, and a link to
 * the recorded replay when the run is the benchmark's own. */
export function LiveStrip(props: { result: LabResult; description?: string; children?: ReactNode }) {
  const { result, description, children } = props;
  const { config, run } = result;
  const unasked = nothingAsked(result);
  return (
    <div className="live-strip" aria-label="What this run used">
      <p className="live-strip-head">
        <span className="live-badge">Live</span>
        Run on the demo service just now
      </p>
      <div className="live-strip-facts">
        <span className="fact-chip strong">{config.label}</span>
        <span className="fact-chip">{userName(config.user)}</span>
        {config.published && (
          <a className="fact-chip link" href={routeFor(config.name, run.id)}>
            <Icon name="check" size={13} />
            {run.aims_at ? "The published run: see its recorded replay" : "The benchmark's own run: see the recorded replay"}
          </a>
        )}
      </div>
      <p className="configs-note">{description ?? config.description}</p>
      {unasked && <p className="configs-note">{unasked}</p>}
      {config.judge && <p className="configs-note judge-line">{judgeLine(config.judge)}</p>}
      {children}
    </div>
  );
}

/** A live run's replay, with the visitor's answer buttons when it waits for one. */
export function LiveReplay(props: {
  live: ReturnType<typeof useLiveRun>;
  catalogue: Catalogue;
  strip: ReactNode;
  scorecardNote?: string;
}) {
  const { live, catalogue, strip, scorecardNote } = props;
  const { result } = live;
  if (!result) return null;
  const waiting =
    result.waiting === null
      ? undefined
      : { index: result.waiting, answers: catalogue.answers, busy: live.busy, onAnswer: live.answer };
  return (
    <section ref={live.resultRef} className="live-result" aria-label="The run">
      <Replay
        key={live.key}
        run={result.run}
        categories={catalogue.categories}
        models={catalogue.models}
        autoplay={live.autoplay}
        config={strip}
        waiting={waiting}
        scorecardNote={scorecardNote}
        report={<ReportPanel result={result} />}
      />
    </section>
  );
}

export function LabPage(props: { route: Route; ready: boolean; closed: string | null; judge?: JudgeState }) {
  const { route, ready, closed, judge } = props;
  return (
    <div className="lab">
      <LabHead mode="guided" />
      <WithCatalogue closed={closed}>
        {(catalogue) => <GuidedLab catalogue={catalogue} route={route} ready={ready} judge={judge} />}
      </WithCatalogue>
    </div>
  );
}

function GuidedLab(props: { catalogue: Catalogue; route: Route; ready: boolean; judge?: JudgeState }) {
  const { catalogue, route, ready, judge } = props;
  const known = (id: string | undefined) => catalogue.scenarios.some((scenario) => scenario.id === id);
  const [scenario, setScenario] = useState(() =>
    route.scenario && known(route.scenario) ? route.scenario : (catalogue.default ?? catalogue.scenarios[0]?.id ?? ""),
  );
  const [layers, setLayers] = useState<string[]>(
    () => catalogue.rows.find((row) => row.name === route.row)?.layers ?? classicLayers(catalogue.layers),
  );
  const [user, setUser] = useState<User>("careful");
  const live = useLiveRun();
  const info = catalogue.scenarios.find((candidate) => candidate.id === scenario);
  const groups = scenarioGroups(catalogue.scenarios, catalogue.categories);

  return (
    <>
      <form
        className="lab-form"
        onSubmit={(event) => {
          event.preventDefault();
          live.start((answers) => runScenario(scenario, { layers, user, answers }));
        }}
      >
        <div className="field">
          <label className="field-label" htmlFor="lab-scenario">
            Scenario
          </label>
          <select id="lab-scenario" value={scenario} onChange={(event) => setScenario(event.target.value)}>
            {groups.map((group) => (
              <optgroup key={group.label} label={group.label}>
                {group.scenarios.map((option) => (
                  <option key={option.id} value={option.id}>
                    {option.title}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
          {info && (
            <div className="scenario-card">
              <p>
                {info.aims_at && <strong>Aimed at {layerInSentence(info.aims_at)}. </strong>}
                {info.description}
              </p>
              <p className="scenario-card-ask">
                <Icon name="user" size={13} />
                <span>
                  The user asks: <q>{info.prompt}</q>
                </span>
              </p>
            </div>
          )}
        </div>
        <LayerPicker
          catalogue={catalogue}
          layers={layers}
          onChange={setLayers}
          judge={judgeSwitch("guided", catalogue, judge)}
        />
        <UserPicker catalogue={catalogue} user={user} onChange={setUser} />
        <RunBar label="Run it" busy={live.busy} ready={ready} error={live.error} disabled={!scenario} />
      </form>
      <LiveReplay live={live} catalogue={catalogue} strip={live.result && <LiveStrip result={live.result} />} />
    </>
  );
}
