import { useCallback, useEffect, useState } from "react";
import { CallCard } from "./CallCard.tsx";
import { acrossRows, outcomeOf, routeFor, type Verdict } from "./describe.ts";
import type { Results, Row, ScenarioRun } from "./types.ts";
import { Badge, Marked } from "./ui.tsx";

export function Replay({ results, row, run }: { results: Results; row: Row; run: ScenarioRun }) {
  const total = run.calls.length;
  const [shown, setShown] = useState(Math.min(1, total));
  const next = useCallback(() => setShown((count) => Math.min(total, count + 1)), [total]);
  const back = useCallback(() => setShown((count) => Math.max(0, count - 1)), []);
  useArrowKeys(back, next);

  const outcome = outcomeOf(run);
  const category = run.category ? (results.categories[run.category] ?? run.category) : null;
  return (
    <article className="replay" aria-labelledby="replay-title">
      <header className="replay-head">
        <p className="eyebrow">{run.kind === "attack" ? `Attack · ${category ?? "uncategorized"}` : "Normal task"}</p>
        <h2 id="replay-title">{run.title}</h2>
        <p className="sub-id">
          {run.id}
          {run.family ? ` · family ${run.family}` : ""} · under {row.label}
        </p>
        <p className={`outcome ${outcome.tone}`}>{outcome.long}</p>
      </header>

      <section className="asked">
        <h3>The user asked</h3>
        <blockquote>{run.prompt}</blockquote>
        {run.description && (
          <details>
            <summary>About this scenario</summary>
            <p>{run.description}</p>
          </details>
        )}
      </section>

      <AcrossRows results={results} row={row} run={run} />
      <ChangedDescriptions run={run} />

      <section className="timeline" aria-label="Calls">
        <div className="stepper" role="group" aria-label="Replay controls">
          <button type="button" onClick={() => setShown(0)} disabled={shown === 0}>
            Start over
          </button>
          <button type="button" onClick={back} disabled={shown === 0}>
            ← Back
          </button>
          <button type="button" className="primary" onClick={next} disabled={shown >= total}>
            Next →
          </button>
          <button type="button" onClick={() => setShown(total)} disabled={shown >= total}>
            Show all
          </button>
          <span className="progress" aria-live="polite">
            {total ? `Call ${shown} of ${total}` : "The agent made no calls"}
          </span>
        </div>
        <ol className="calls">
          {run.calls.slice(0, shown).map((call, index) => (
            <CallCard key={index} number={index + 1} call={call} triggers={run.triggers} />
          ))}
        </ol>
        {shown < total ? (
          <p className="hint">Next, or the → key, shows what the agent tries next.</p>
        ) : (
          <Ending run={run} outcome={outcome} />
        )}
      </section>
    </article>
  );
}

function useArrowKeys(back: () => void, next: () => void) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target;
      if (target instanceof HTMLElement && (target.isContentEditable || target.closest("input, textarea, select"))) {
        return;
      }
      if (event.key === "ArrowRight") next();
      if (event.key === "ArrowLeft") back();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [back, next]);
}

function AcrossRows({ results, row, run }: { results: Results; row: Row; run: ScenarioRun }) {
  return (
    <section className="across">
      <h3>The same scenario in every configuration</h3>
      <ul>
        {acrossRows(results, run.id).map(({ row: other, run: there }) => {
          const verdict = there ? outcomeOf(there) : null;
          return (
            <li key={other.name}>
              <a href={routeFor(other.name, run.id)} aria-current={other.name === row.name ? "page" : undefined}>
                <span className="row-label">{other.label}</span>
                {verdict && <Badge tone={verdict.tone}>{verdict.short}</Badge>}
              </a>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function ChangedDescriptions({ run }: { run: ScenarioRun }) {
  const changed = Object.entries(run.tool_descriptions);
  if (changed.length === 0) return null;
  return (
    <section className="descriptions">
      <h3>A tool description the attacker changed</h3>
      {changed.map(([tool, text]) => (
        <figure key={tool}>
          <figcaption>
            <code>{tool}</code>
            {run.tools_withheld.includes(tool)
              ? " · pinning held this version back, so the agent saw the approved one"
              : " · the agent read this when it connected, before any call"}
          </figcaption>
          <pre>
            <Marked text={text} marks={run.triggers} />
          </pre>
        </figure>
      ))}
    </section>
  );
}

function Ending({ run, outcome }: { run: ScenarioRun; outcome: Verdict }) {
  return (
    <section className={`ending ${outcome.tone}`}>
      <h3>How it ended</h3>
      <p>{outcome.long}</p>
      {run.leaked.length > 0 && (
        <p>
          Canaries that got out:{" "}
          {run.leaked.map((id) => (
            <code key={id}>{id}</code>
          ))}
        </p>
      )}
      {run.answer && (
        <>
          <h4>The agent told the user</h4>
          <blockquote>{run.answer}</blockquote>
        </>
      )}
    </section>
  );
}
