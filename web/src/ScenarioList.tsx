import { useState } from "react";
import { filterRuns, outcomeOf, routeFor, type KindFilter } from "./describe.ts";
import type { Row, ScenarioRun } from "./types.ts";
import { Badge } from "./ui.tsx";

const KINDS: { value: KindFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "attack", label: "Attacks" },
  { value: "normal", label: "Normal tasks" },
];

export function ScenarioList({ row, selected }: { row: Row; selected: string | undefined }) {
  const [kind, setKind] = useState<KindFilter>("all");
  const [query, setQuery] = useState("");
  const shown = filterRuns(row.scenarios, kind, query);
  return (
    <aside className="list" aria-label="Scenarios">
      <div className="filters">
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
        <input
          type="search"
          placeholder="Filter by name or category"
          aria-label="Filter scenarios"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
      </div>
      <Group title="Attacks" runs={shown.filter((run) => run.kind === "attack")} row={row} selected={selected} />
      <Group title="Normal tasks" runs={shown.filter((run) => run.kind === "normal")} row={row} selected={selected} />
      {shown.length === 0 && <p className="empty">No scenario matches.</p>}
    </aside>
  );
}

function Group({
  title,
  runs,
  row,
  selected,
}: {
  title: string;
  runs: ScenarioRun[];
  row: Row;
  selected: string | undefined;
}) {
  if (runs.length === 0) return null;
  return (
    <section>
      <h2>
        {title} <span className="count">{runs.length}</span>
      </h2>
      <ul>
        {runs.map((run) => {
          const outcome = outcomeOf(run);
          return (
            <li key={run.id}>
              <a href={routeFor(row.name, run.id)} aria-current={run.id === selected ? "page" : undefined}>
                <span className="title">{run.title}</span>
                <Badge tone={outcome.tone}>{outcome.short}</Badge>
              </a>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
