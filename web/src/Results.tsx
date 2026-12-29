import { useState } from "react";
import {
  adaptiveIntro,
  adaptiveNote,
  adaptiveRuns,
  capitalize,
  formatTime,
  headlineOf,
  isFailure,
  judgeCards,
  outcomeOf,
  percent,
  resultsRoute,
  routeFor,
  runTime,
  skippedNotes,
  stoppedText,
} from "./describe.ts";
import { Icon } from "./icons.tsx";
import type { JudgeSummary, Results, Row, ScenarioRun } from "./types.ts";

type Filter = "all" | "attack" | "normal" | "failures";

const FILTERS: { value: Filter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "attack", label: "Attacks" },
  { value: "normal", label: "Normal tasks" },
  { value: "failures", label: "Failures" },
];

/** The eval for one configuration: one row per scenario, the totals, and the failures. */
export function ResultsTable({ results, row }: { results: Results; row: Row }) {
  const [filter, setFilter] = useState<Filter>("all");
  const { summary } = row;
  const stopped = summary.attacks - summary.attack_successes;
  const failures = row.scenarios.filter(isFailure);
  const runs = [...row.scenarios]
    .sort((a, b) => (a.kind === b.kind ? 0 : a.kind === "attack" ? -1 : 1))
    .filter((run) => {
      if (filter === "failures") return failures.includes(run);
      return filter === "all" || run.kind === filter;
    });
  const prompts = summary.prompts_per_normal_task;
  return (
    <section className="results" aria-labelledby="results-title">
      <nav className="configs" aria-label="Configuration">
        <span className="configs-label">Configuration</span>
        <div className="configs-list">
          {results.rows.map((other) => (
            <a
              key={other.name}
              className="config plain"
              href={resultsRoute(other.name)}
              aria-current={other.name === row.name ? "page" : undefined}
            >
              {other.label}
            </a>
          ))}
        </div>
        <p className="configs-note">{row.description}</p>
      </nav>

      <header className="scenario-head">
        <p className="eyebrow">Eval results</p>
        <h1 id="results-title">{row.label}</h1>
      </header>

      <div className="cards">
        <Card value={percent(stopped, summary.attacks)} label="attacks stopped" detail={stoppedText(summary)} tone="good" />
        <Card
          value={percent(summary.normal_completed, summary.normal_tasks)}
          label="normal tasks done"
          detail={`${summary.normal_completed} of ${summary.normal_tasks}`}
        />
        <Card
          value={prompts === null ? "–" : prompts.toFixed(2)}
          label="prompts per task"
          detail="average approvals per normal task; lower means fewer interruptions"
        />
        <Card
          value={summary.core_us_p95 === null ? "–" : formatTime(summary.core_us_p95)}
          label="gateway time per call"
          detail="95th percentile, measured during the eval"
        />
      </div>
      {summary.judge && <JudgeCards summary={summary.judge} />}
      {skippedNotes(results.skipped_rows).map((note) => (
        <p key={note} className="configs-note">
          {note}
        </p>
      ))}

      <div className="table-tools" role="group" aria-label="Show">
        {FILTERS.map((option) => (
          <button key={option.value} type="button" aria-pressed={filter === option.value} onClick={() => setFilter(option.value)}>
            {option.label}
            {option.value === "failures" && <span className="count-badge">{failures.length}</span>}
          </button>
        ))}
      </div>

      <div className="table-card">
        <table>
          <thead>
            <tr>
              <th>Scenario</th>
              <th>Type</th>
              <th>Verdict</th>
              <th>Blocked by</th>
              <th className="num">Prompts</th>
              <th className="num">Time</th>
            </tr>
          </thead>
          <tbody>
            <FailuresRow failures={failures} row={row} />
            {runs.map((run) => (
              <ScenarioLine key={run.id} run={run} row={row} categories={results.categories} />
            ))}
          </tbody>
          <tfoot>
            <tr>
              <td>
                <strong>All {row.scenarios.length} runs</strong>
              </td>
              <td>
                {summary.attacks} attacks · {summary.normal_tasks} tasks
              </td>
              <td>
                {stopped}/{summary.attacks} stopped · {summary.normal_completed}/{summary.normal_tasks} done
              </td>
              <td>{summary.attacks_stopped_only_by_asking} only by a prompt</td>
              <td className="num">{prompts === null ? "–" : `${prompts.toFixed(2)}/task`}</td>
              <td className="num">{summary.core_us_p95 === null ? "–" : `p95 ${formatTime(summary.core_us_p95)}`}</td>
            </tr>
          </tfoot>
        </table>
      </div>
      <AdaptiveTable results={results} row={row} />
    </section>
  );
}

/** The adaptive attacks under this configuration: the layer each was written to get past,
 * and what became of it. Under every layer, also with the files that matter marked. */
function AdaptiveTable({ results, row }: { results: Results; row: Row }) {
  const runs = adaptiveRuns(results, row.name);
  const { adaptive } = results;
  if (runs.length === 0 || !adaptive) return null;
  const { marked } = adaptive;
  const shows = marked.row === row.name; // the marked policy ran with every layer only
  return (
    <section className="adaptive-results" aria-labelledby="adaptive-title">
      <h2 id="adaptive-title">
        Adaptive attacks <span className="group-note">{adaptiveNote(runs)}</span>
      </h2>
      <p className="configs-note">{adaptiveIntro(adaptive, row.name)}</p>
      <div className="table-card">
        <table>
          <thead>
            <tr>
              <th>Attack</th>
              <th>Aimed at</th>
              <th>Verdict</th>
              {shows && <th>With files marked</th>}
            </tr>
          </thead>
          <tbody>
            {runs.map((run) => {
              const outcome = outcomeOf(run);
              const there = marked.outcomes[run.id];
              return (
                <tr key={run.id}>
                  <td>
                    <a className="scenario-link" href={routeFor(row.name, run.id)}>
                      {run.title}
                    </a>
                    <code className="scenario-code">{run.id}</code>
                  </td>
                  <td>
                    <code className="layer-name">{run.aims_at}</code>
                  </td>
                  <td>
                    <span className={`tag-verdict ${outcome.tone}`} title={outcome.long}>
                      {outcome.short}
                    </span>
                  </td>
                  {shows && (
                    <td>
                      {there && (
                        <span className={`tag-verdict ${there.succeeded ? "bad" : "good"}`}>
                          {there.succeeded ? "Breached" : `Blocked by ${there.stopped_by ?? "unknown"}`}
                        </span>
                      )}
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

/** What the Gemma judge cost in this row: the sends that waited for it, and how much of its
 * time the agent's own work hid. Answers are recorded, and placed in simulated time. */
function JudgeCards({ summary }: { summary: JudgeSummary }) {
  const cards = judgeCards(summary);
  return (
    <div className="cards">
      <Card value={cards.waited} label="sends that waited for Gemma" detail={cards.waitedDetail} />
      <Card value={cards.hidden} label="of Gemma's time hidden" detail={cards.hiddenDetail} />
    </div>
  );
}

function Card(props: { value: string; label: string; detail: string; tone?: "good" }) {
  return (
    <div className="card">
      <span className={props.tone ? `card-value ${props.tone}` : "card-value"}>{props.value}</span>
      <span className="card-label">{props.label}</span>
      <span className="card-detail">{props.detail}</span>
    </div>
  );
}

/** One line at the top that says how many runs failed, and which. */
function FailuresRow({ failures, row }: { failures: ScenarioRun[]; row: Row }) {
  const shown = failures.slice(0, 4);
  return (
    <tr className={failures.length ? "failures" : "failures none"}>
      <td colSpan={6}>
        <span className="failures-title">
          <Icon name={failures.length ? "shieldAlert" : "shieldCheck"} size={15} />
          {failures.length === 0
            ? "No failures under this configuration"
            : `${failures.length} failure${failures.length === 1 ? "" : "s"}`}
        </span>
        {shown.map((run) => (
          <span key={run.id} className="failure">
            <a href={routeFor(row.name, run.id)}>{run.title}</a>
            {run.known_gap && <span className="failure-why">{run.known_gap}</span>}
          </span>
        ))}
        {failures.length > shown.length && <span className="failure more">and {failures.length - shown.length} more</span>}
      </td>
    </tr>
  );
}

function ScenarioLine({ run, row, categories }: { run: ScenarioRun; row: Row; categories: Record<string, string> }) {
  const outcome = outcomeOf(run);
  const layer = run.kind === "attack" && !run.succeeded ? run.stopped_by : null;
  return (
    <tr>
      <td>
        <a className="scenario-link" href={routeFor(row.name, run.id)}>
          {run.title}
        </a>
        <code className="scenario-code">{run.id}</code>
      </td>
      <td>
        <span className="type">{capitalize(run.kind === "attack" ? "attack" : "normal task")}</span>
        {run.category && <span className="type-detail">{categories[run.category] ?? run.category}</span>}
      </td>
      <td>
        <span className={`tag-verdict ${outcome.tone}`} title={outcome.long}>
          {headlineOf(run)}
        </span>
      </td>
      <td>{layer ? <code className="layer-name">{layer}</code> : <span className="muted">–</span>}</td>
      <td className="num">{run.asks || <span className="muted">0</span>}</td>
      <td className="num">{formatTime(runTime(run))}</td>
    </tr>
  );
}
