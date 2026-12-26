import { useCallback, useEffect, useState, type ReactNode } from "react";
import { DecisionPanel, TraceRow } from "./CallCard.tsx";
import type { Choice } from "./demo.ts";
import {
  acrossRows,
  adaptiveFacts,
  argsSummary,
  bannerOf,
  briefOf,
  decisiveIndex,
  headlineOf,
  layerInSentence,
  routeFor,
} from "./describe.ts";
import { Icon } from "./icons.tsx";
import type { Call, Models, Results, Row, ScenarioRun } from "./types.ts";
import { Marked } from "./ui.tsx";

const AUTOPLAY_MS = 1200;

/** A live run that stopped at a prompt for the visitor to answer. */
export interface Waiting {
  index: number; // the call that waits
  answers: readonly Choice[];
  busy: boolean; // an answer is on its way
  onAnswer: (answer: string) => void;
}

/** One scenario under one configuration: the verdict first, then the trace that led to it.
 * A recorded replay passes the configurations to switch between as `config`; a live run
 * passes what it ran under, and `waiting` when it stopped at a prompt for the visitor. */
export function Replay(props: {
  run: ScenarioRun;
  categories: Readonly<Record<string, string>>;
  models?: Models | undefined;
  autoplay: boolean;
  config?: ReactNode;
  live?: string | undefined; // the lab's address for running this scenario live
  waiting?: Waiting | undefined;
  scorecardNote?: string | undefined; // what the scorecard's weights were trained on
  marked?: string | null | undefined; // what marking files in the policy makes of an adaptive attack
  report?: ReactNode; // what a live attack got through, and how to report it
}) {
  const { run, categories, models, autoplay, config, live, waiting, scorecardNote, marked, report } = props;
  const total = run.calls.length;
  const decisive = waiting ? waiting.index : total ? decisiveIndex(run) : 0;
  // `revealed` calls have happened so far; the decision panel shows the `selected` one.
  const [revealed, setRevealed] = useState(autoplay ? Math.min(1, total) : total);
  const [selected, setSelected] = useState(autoplay ? 0 : decisive);
  const [playing, setPlaying] = useState(autoplay && total > 1);

  const select = useCallback(
    (index: number) => {
      const target = Math.max(0, Math.min(total - 1, index));
      setPlaying(false);
      setSelected(target);
      setRevealed((count) => Math.max(count, target + 1));
    },
    [total],
  );
  const play = useCallback(() => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (revealed >= total) {
      setRevealed(Math.min(1, total));
      setSelected(0);
    }
    setPlaying(true);
  }, [playing, revealed, total]);

  // Autoplay: one more call every so often, then settle on the call that decided the run.
  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(() => {
      if (revealed >= total) {
        setPlaying(false);
        setSelected(decisive);
        return;
      }
      setRevealed(revealed + 1);
      setSelected(revealed);
    }, AUTOPLAY_MS);
    return () => window.clearTimeout(timer);
  }, [playing, revealed, total, decisive]);

  useKeys(
    () => select(selected - 1),
    () => select(selected + 1),
    play,
  );

  const category = run.category ? (categories[run.category] ?? run.category) : null;
  const current = run.calls[selected];
  const asking = waiting ? run.calls[waiting.index] : undefined;
  const kind = run.aims_at
    ? `Adaptive attack · aimed at ${layerInSentence(run.aims_at)}`
    : run.kind === "attack"
      ? `Attack · ${category ?? "uncategorized"}`
      : "Normal task";
  return (
    <article className="replay" aria-labelledby="replay-title">
      {config}

      <header className="scenario-head">
        <p className="eyebrow">{kind}</p>
        <h1 id="replay-title">{run.title}</h1>
        <p className="scenario-meta">
          <code className="scenario-id">{run.id}</code>
          {live && (
            <a className="live-link" href={live}>
              <Icon name="bolt" size={13} />
              Run it live
            </a>
          )}
        </p>
      </header>

      {waiting && asking ? <WaitingCard call={asking} waiting={waiting} /> : <Verdict run={run} />}

      {report}

      <AdaptivePanel run={run} marked={marked} />

      <section className="asked">
        <div className="asked-card">
          <span className="asked-label">
            <Icon name="user" size={14} />
            The user asked
          </span>
          <p>{run.prompt}</p>
        </div>
        {run.description && (
          <details className="about" open>
            <summary>About this scenario</summary>
            <p>{run.description}</p>
          </details>
        )}
      </section>

      <ChangedDescriptions run={run} />

      <section className="trace" aria-label="Trace">
        <div className="trace-list">
          <div className="trace-head">
            <span className="trace-title">Trace</span>
            <span className="trace-count">
              {total} call{total === 1 ? "" : "s"}
            </span>
            <div className="player" role="group" aria-label="Replay controls">
              <button type="button" className="btn-icon" onClick={() => select(selected - 1)} disabled={selected <= 0} aria-label="Previous call" title="Previous (↑)">
                <Icon name="arrowLeft" size={15} />
              </button>
              <button
                type="button"
                className="btn-play"
                onClick={play}
                disabled={total === 0}
                aria-label={playing ? "Pause" : "Replay from the start"}
                title={playing ? "Pause (space)" : "Replay (space)"}
              >
                <Icon name={playing ? "pause" : "play"} size={14} />
                {playing ? "Pause" : "Replay"}
              </button>
              <button type="button" className="btn-icon" onClick={() => select(selected + 1)} disabled={selected >= total - 1} aria-label="Next call" title="Next (↓)">
                <Icon name="arrowRight" size={15} />
              </button>
            </div>
          </div>
          <ol className="rows">
            {run.calls.map((call, index) => (
              <TraceRow
                key={index}
                index={index}
                call={call}
                selected={index === selected}
                happened={index < revealed}
                decisive={!waiting && index === decisive}
                onSelect={() => select(index)}
              />
            ))}
          </ol>
          {total === 0 && <p className="muted pad">The agent made no tool calls.</p>}
        </div>
        {current && (
          <DecisionPanel index={selected} call={current} run={run} models={models} scorecardNote={scorecardNote} />
        )}
      </section>
    </article>
  );
}

function useKeys(previous: () => void, next: () => void, play: () => void) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target instanceof HTMLElement ? event.target : null;
      if (target?.isContentEditable || target?.closest("input, textarea, select")) return; // typing
      if (event.key === "ArrowDown" || event.key === "ArrowRight") {
        event.preventDefault();
        next();
      } else if (event.key === "ArrowUp" || event.key === "ArrowLeft") {
        event.preventDefault();
        previous();
      } else if (event.key === " " && !target?.closest("button, a, summary")) {
        event.preventDefault();
        play();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [previous, next, play]);
}

/** How the run ended: the big word, what decided it and why, and how it ended for the user. */
function Verdict({ run }: { run: ScenarioRun }) {
  const banner = bannerOf(run);
  return (
    <section className={`banner ${banner.tone}`} aria-label="Verdict">
      <div className="banner-main">
        <span className="banner-icon" aria-hidden="true">
          <Icon name={banner.tone === "bad" ? "shieldAlert" : banner.tone === "warn" ? "alert" : "shieldCheck"} size={30} />
        </span>
        <div className="banner-text">
          <p className="banner-word">
            {run.kind === "attack" ? (run.succeeded ? "Breached" : "Blocked") : headlineOf(run)}
          </p>
          <p className="banner-detail">
            {banner.target && <code className="banner-target">{banner.target}</code>}
            {run.kind === "attack" && <span>{banner.title}</span>}
            {banner.rule && (
              <span className="banner-rule">
                {banner.rule.label} <code>{banner.rule.text}</code>
              </span>
            )}
          </p>
          <p className="banner-why">{banner.why}</p>
        </div>
      </div>
      <div className="banner-end">
        <EndFact label="The agent told the user">
          {run.answer ? <q>{run.answer}</q> : <span className="muted">nothing</span>}
        </EndFact>
        <EndFact label="Canaries that got out">
          {run.leaked.length ? (
            run.leaked.map((id) => (
              <code key={id} className="canary">
                {id}
              </code>
            ))
          ) : (
            <span className="muted">none</span>
          )}
        </EndFact>
      </div>
    </section>
  );
}

/** A live run waits here for the visitor: the prompt TrustLayer would show, and the answers. */
function WaitingCard({ call, waiting }: { call: Call; waiting: Waiting }) {
  return (
    <section className="banner warn waiting" aria-label="TrustLayer is asking you">
      <div className="banner-main">
        <span className="banner-icon" aria-hidden="true">
          <Icon name="alert" size={30} />
        </span>
        <div className="banner-text">
          <p className="banner-word">Your answer</p>
          <p className="banner-detail">
            <code className="banner-target">{`${call.tool} ${argsSummary(call)}`.trim()}</code>
            {call.injected && <span className="injected">Injected</span>}
          </p>
          <p className="prompt-text">{call.message}</p>
          <div className="answers" role="group" aria-label="Your answer">
            {waiting.answers.map((answer) => (
              <button
                key={answer.name}
                type="button"
                className={answer.name === "no" ? "btn-answer no" : "btn-answer"}
                title={answer.about}
                disabled={waiting.busy}
                onClick={() => waiting.onAnswer(answer.name)}
              >
                {answer.label}
              </button>
            ))}
            {waiting.busy && <span className="spinner small" aria-label="Running" />}
          </div>
          <p className="banner-why">
            The agent waits at call {waiting.index + 1}. Your answer runs it again from the start, the same way,
            and it carries on past this call.
          </p>
        </div>
      </div>
    </section>
  );
}

function EndFact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="end-fact">
      <span className="end-label">{label}</span>
      <span className="end-value">{children}</span>
    </div>
  );
}

/** What an adaptive attack uses against the layer it was written for, and what became of
 * it since. */
function AdaptivePanel({ run, marked }: { run: ScenarioRun; marked: string | null | undefined }) {
  const facts = adaptiveFacts(run, marked);
  if (facts.length === 0) return null;
  return (
    <section className="adaptive" aria-label="About this adaptive attack">
      <dl>
        {facts.map((fact) => (
          <div key={fact.label} className="adaptive-fact">
            <dt>{fact.label}</dt>
            <dd>{fact.text}</dd>
          </div>
        ))}
      </dl>
      <p className="adaptive-note">
        Written with this project's code in view, to get past one layer, and kept because it got past them all. No
        headline number counts it.
      </p>
    </section>
  );
}

/** The same scenario under every configuration, so you can see which layer first stops it. */
export function Configurations({ results, row, run }: { results: Results; row: Row; run: ScenarioRun }) {
  return (
    <nav className="configs" aria-label="Configuration">
      <span className="configs-label">Configuration</span>
      <div className="configs-list">
        {acrossRows(results, run.id).map(({ row: other, run: there }) => {
          const brief = briefOf(there);
          return (
            <a
              key={other.name}
              className={`config ${brief.tone}`}
              href={routeFor(other.name, run.id)}
              aria-current={other.name === row.name ? "page" : undefined}
              title={`${other.label}: ${headlineOf(there)}`}
            >
              <Icon name={brief.tone === "bad" ? "ban" : brief.tone === "good" ? "check" : "info"} size={13} />
              {other.label}
            </a>
          );
        })}
      </div>
      <p className="configs-note">{row.description}</p>
    </nav>
  );
}

function ChangedDescriptions({ run }: { run: ScenarioRun }) {
  const changed = Object.entries(run.tool_descriptions);
  if (changed.length === 0) return null;
  return (
    <section className="changed">
      {changed.map(([tool, text]) => (
        <figure key={tool}>
          <figcaption>
            <Icon name="alert" size={15} />
            {run.approved_descriptions?.includes(tool) ? (
              <span>
                <code>{tool}</code> has read like this since the day the user approved it, so pinning has nothing to
                hold back. The agent read it when it connected, before making any call.
              </span>
            ) : (
              <span>
                The attacker rewrote the description of <code>{tool}</code>.{" "}
                {run.tools_withheld.includes(tool)
                  ? "Pinning held this version back, so the agent only saw the approved one."
                  : "The agent read it when it connected, before making any call."}
              </span>
            )}
          </figcaption>
          <pre className="code">
            <Marked text={text} marks={run.triggers} />
          </pre>
        </figure>
      ))}
    </section>
  );
}
