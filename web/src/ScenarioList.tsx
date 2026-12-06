import { useState } from "react";
import { briefOf, capitalize, filterRuns, headlineOf, routeFor, type KindFilter } from "./describe.ts";
import { Icon } from "./icons.tsx";
import type { Row, ScenarioRun } from "./types.ts";

const KINDS: { value: KindFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "attack", label: "Attacks" },
  { value: "normal", label: "Normal" },
];

export function ScenarioList({ row, selected }: { row: Row; selected: string | undefined }) {
  const [kind, setKind] = useState<KindFilter>("all");
  const [query, setQuery] = useState("");
  const [expanded, setExpanded] = useState(false); // on small screens the list folds away
  const shown = filterRuns(row.scenarios, kind, query);
  const attacks = shown.filter((run) => run.kind === "attack");
  const gaps = attacks.filter((run) => run.known_gap);
  const pick = () => setExpanded(false);
  const { summary } = row;
  return (
    <nav className={expanded ? "sidebar expanded" : "sidebar"} aria-label="Scenarios">
      <div className="sidebar-head">
        <h2>Scenarios</h2>
        <span>{row.label}</span>
        <button
          type="button"
          className="sidebar-toggle"
          aria-expanded={expanded}
          aria-controls="scenario-browser"
          onClick={() => setExpanded((value) => !value)}
        >
          {expanded ? "Hide" : "Browse"}
          <Icon name="chevronDown" size={15} />
        </button>
      </div>
      <div className="sidebar-body" id="scenario-browser">
        <div className="sidebar-tools">
          <label className="search">
            <Icon name="search" size={15} />
            <input
              type="search"
              placeholder="Search scenarios"
              aria-label="Search scenarios"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>
          <div className="segmented" role="group" aria-label="Show">
            {KINDS.map((option) => (
              <button
                key={option.value}
                type="button"
                aria-pressed={kind === option.value}
                onClick={() => setKind(option.value)}
              >
                {option.label}
              </button>
            ))}
          </div>
        </div>
        <Group
          title="Attacks"
          note={`${summary.attacks - summary.attack_successes} of ${summary.attacks} blocked`}
          runs={attacks.filter((run) => !run.known_gap)}
          row={row}
          selected={selected}
          onPick={pick}
        />
        <Group
          title="Known gaps"
          note="get through every layer"
          runs={gaps}
          row={row}
          selected={selected}
          onPick={pick}
          explain
        />
        <Group
          title="Normal tasks"
          note={`${summary.normal_completed} of ${summary.normal_tasks} done`}
          runs={shown.filter((run) => run.kind === "normal")}
          row={row}
          selected={selected}
          onPick={pick}
        />
        {shown.length === 0 && <p className="empty">No scenario matches “{query}”.</p>}
      </div>
    </nav>
  );
}

function Group(props: {
  title: string;
  note: string;
  runs: ScenarioRun[];
  row: Row;
  selected: string | undefined;
  onPick: () => void;
  explain?: boolean; // show each run's known-gap reason under its title
}) {
  const { title, note, runs, row, selected, onPick, explain = false } = props;
  if (runs.length === 0) return null;
  return (
    <section className={explain ? "group gaps" : "group"}>
      <h3 className="group-title">
        <span>{title}</span>
        <span className="group-note">{note}</span>
      </h3>
      <ul>
        {runs.map((run) => {
          const brief = briefOf(run);
          return (
            <li key={run.id}>
              <a
                className="item"
                href={routeFor(row.name, run.id)}
                aria-current={run.id === selected ? "page" : undefined}
                title={`${run.title} · ${headlineOf(run)}`}
                onClick={onPick}
              >
                <span className="item-title">{run.title}</span>
                <span className={`tag-verdict ${brief.tone}`}>{capitalize(brief.text)}</span>
                {explain && run.known_gap && <span className="item-why">{run.known_gap}</span>}
              </a>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
