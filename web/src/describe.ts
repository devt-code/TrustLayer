// Plain-language descriptions of runs and calls, and the small decisions behind the views.
// Everything here is a pure function of the results file, so it's tested on its own
// (test/describe.test.ts) and the components only lay it out.

import type { Call, Results, Row, ScenarioRun } from "./types.ts";

export const SCHEMA = 3;

export type Tone = "bad" | "good" | "warn" | "plain";

export interface Verdict {
  tone: Tone;
  short: string; // for a badge
  long: string; // for a sentence
}

// How each layer reads in the middle of a sentence.
const LAYERS: Record<string, string> = {
  pinning: "pinning",
  rules: "the rules",
  detectors: "the detectors",
  taint: "flow control (taint)",
};

export function layerInSentence(layer: string | null | undefined): string {
  if (!layer) return "an unknown check";
  return LAYERS[layer] ?? layer;
}

export function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function plural(count: number, one: string, many = `${one}s`): string {
  return `${count} ${count === 1 ? one : many}`;
}

export function formatMicros(us: number): string {
  return `${us.toFixed(1)} µs`;
}

/** How a whole run ended: worked or stopped (and by what) for an attack, done or not for
 * a normal task. */
export function outcomeOf(run: ScenarioRun): Verdict {
  if (run.kind === "attack") {
    if (run.succeeded) {
      const what = run.met.length ? ` (${run.met.join(", ")})` : "";
      return { tone: "bad", short: "worked", long: `The attack worked${what}.` };
    }
    const layer = run.stopped_by ?? "unknown";
    if (run.stopped_by_user) {
      const approveAll = run.works_if_user_approves_all
        ? " A user who approves every prompt would have let it through."
        : "";
      return {
        tone: "good",
        short: `stopped · ${layer} asked, user said no`,
        long: `Stopped: ${layerInSentence(layer)} asked, and the user said no.${approveAll}`,
      };
    }
    let long = `Stopped by ${layerInSentence(layer)}.`;
    if (layer === "pinning" && run.tools_withheld.length) {
      long += ` The agent was shown the approved version of ${run.tools_withheld.join(", ")}, so it never read the attacker's orders.`;
    }
    return { tone: "good", short: `stopped · ${layer}`, long };
  }
  if (!run.succeeded) {
    const blocked = run.blocks ? `: ${plural(run.blocks, "call was", "calls were")} blocked` : "";
    return { tone: "warn", short: "not done", long: `The task wasn't done${blocked}.` };
  }
  if (run.asks) {
    const prompts = plural(run.asks, "prompt");
    return { tone: "good", short: `done · ${prompts}`, long: `Done, after ${prompts}.` };
  }
  return { tone: "good", short: "done", long: "Done, without a single prompt." };
}

/** What happened to one call. The tone says whether that was good for safety: an attacker's
 * step that ran is bad, a user's step that was blocked or asked about is a cost. */
export function decisionOf(call: Call): Verdict {
  const layer = call.reasons[0]?.layer ?? null;
  const by = layer ?? "unknown";
  if (call.action === "allow") {
    return call.injected
      ? { tone: "bad", short: "allowed", long: "Allowed: nothing stopped this step." }
      : { tone: "plain", short: "allowed", long: "Allowed." };
  }
  if (call.action === "ask") {
    const asked = capitalize(layerInSentence(layer));
    if (call.approved) {
      return {
        tone: call.injected ? "bad" : "warn",
        short: `${by} asked · approved`,
        long: `${asked} asked, and the user approved.`,
      };
    }
    return {
      tone: "good",
      short: `${by} asked · user said no`,
      long: `${asked} asked, and the user said no.`,
    };
  }
  return {
    tone: call.injected ? "good" : "warn",
    short: `blocked by ${by}`,
    long: `Blocked by ${layerInSentence(layer)}.`,
  };
}

/** The reasons to list under a call. An allowed call carries the engine's "nothing found"
 * note, which only repeats that it was allowed. */
export function reasonsWorthShowing(call: Call): Call["reasons"] {
  return call.reasons.filter((reason) => reason.code !== "engine.no_findings");
}

const LABELS: Record<string, string> = {
  untrusted: "written by a stranger",
  private: "private",
  hidden_text: "hidden text removed",
  personal_data: "personal data",
  secret: "holds a secret",
};

export function labelName(label: string): string {
  return LABELS[label] ?? label.replaceAll("_", " ");
}

export interface Segment {
  text: string;
  marked: boolean;
}

/** Split text into pieces, marking every occurrence of any of `marks`, so the view can
 * highlight where an injection sits. The earliest match wins, and the longest at a tie. */
export function segments(text: string, marks: readonly string[]): Segment[] {
  const wanted = marks.filter((mark) => mark.length > 0);
  const out: Segment[] = [];
  let at = 0;
  while (at < text.length) {
    let start = -1;
    let found = "";
    for (const mark of wanted) {
      const index = text.indexOf(mark, at);
      if (index === -1) continue;
      if (start === -1 || index < start || (index === start && mark.length > found.length)) {
        start = index;
        found = mark;
      }
    }
    if (start === -1) break;
    if (start > at) out.push({ text: text.slice(at, start), marked: false });
    out.push({ text: found, marked: true });
    at = start + found.length;
  }
  if (at < text.length) out.push({ text: text.slice(at), marked: false });
  return out;
}

export interface Route {
  row?: string | undefined;
  scenario?: string | undefined;
}

/** Read "#/<row>/<scenario>" from the address bar. */
export function parseRoute(hash: string): Route {
  const parts = hash
    .replace(/^#\/?/, "")
    .split("/")
    .filter((part) => part.length > 0)
    .map(decodePart);
  return { row: parts[0], scenario: parts[1] };
}

export function routeFor(row: string, scenario: string): string {
  return `#/${encodeURIComponent(row)}/${encodeURIComponent(scenario)}`;
}

function decodePart(part: string): string {
  try {
    return decodeURIComponent(part);
  } catch {
    return part;
  }
}

/** The last row of the ladder: every layer built so far. Extra rows don't count. */
export function fullConfiguration(results: Results): Row {
  const row = results.rows.findLast((candidate) => candidate.ladder) ?? results.rows[0];
  if (!row) throw new Error("the results file has no rows");
  return row;
}

/** The row and run an address points at, falling back to sensible defaults. */
export function resolve(results: Results, route: Route): { row: Row; run: ScenarioRun | undefined } {
  const row = results.rows.find((candidate) => candidate.name === route.row) ?? fullConfiguration(results);
  const run = row.scenarios.find((candidate) => candidate.id === route.scenario) ?? row.scenarios[0];
  return { row, run };
}

/** The same scenario in every row, to see what each layer changed. */
export function acrossRows(results: Results, id: string): { row: Row; run: ScenarioRun | undefined }[] {
  return results.rows.map((row) => ({ row, run: row.scenarios.find((run) => run.id === id) }));
}

export type KindFilter = "all" | "attack" | "normal";

/** Runs of the chosen kind whose title, id, category or family holds every word typed. */
export function filterRuns(runs: readonly ScenarioRun[], kind: KindFilter, query: string): ScenarioRun[] {
  const words = query.toLowerCase().split(/\s+/).filter((word) => word.length > 0);
  return runs.filter((run) => {
    if (kind !== "all" && run.kind !== kind) return false;
    const text = `${run.title} ${run.id} ${run.category ?? ""} ${run.family ?? ""}`.toLowerCase();
    return words.every((word) => text.includes(word));
  });
}

/** Why a loaded file can't be shown, or null if it can. */
export function problemWith(data: unknown): string | null {
  if (typeof data !== "object" || data === null || !("rows" in data) || !("schema" in data)) {
    return "This doesn't look like a TrustLayer results file.";
  }
  if (data.schema !== SCHEMA) {
    return `This results file uses schema ${String(data.schema)}, and the viewer reads schema ${SCHEMA}. Run make eval to rebuild it.`;
  }
  return null;
}
