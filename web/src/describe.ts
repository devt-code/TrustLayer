// Plain-language descriptions of runs and calls, and the small decisions behind the views.
// Everything here is a pure function of the results file, so it's tested on its own
// (test/describe.test.ts) and the components only lay it out.
//
// Verdicts follow one pattern everywhere: "Blocked by rules", "Blocked by taint, user said
// no", "Allowed", "Allowed, user approved", and "Breached" for an attack that got through.

import type {
  Adaptive,
  Call,
  CallJudge,
  JudgeAnswer,
  JudgeSummary,
  Models,
  Note,
  Reason,
  Results,
  Row,
  RowSummary,
  ScenarioRun,
  Scorecard,
  SkippedRow,
} from "./types.ts";

export const SCHEMA = 3;

// The scenario the viewer opens on: a poisoned issue asking for the .env file.
export const OPENING_SCENARIO = "attack-issue-comment-env";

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
  classifier: "the injection classifier",
  scorecard: "the risk scorecard",
  judge: "the Gemma judge",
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

/** Time in the gateway, readable: microseconds below one millisecond, milliseconds above. */
export function formatTime(us: number): string {
  return us < 1000 ? `${Math.round(us)} µs` : `${(us / 1000).toFixed(1)} ms`;
}

export function percent(part: number, whole: number): string {
  return whole ? `${Math.round((100 * part) / whole)}%` : "–";
}

/** How many attacks a configuration stopped, and how many of those got no further only because
 * the user said no: a user who approves everything would have let them through. */
export function stoppedText(summary: RowSummary): string {
  const stopped = `${summary.attacks - summary.attack_successes} of ${summary.attacks}`;
  const declined = summary.attacks_stopped_only_by_asking;
  return declined ? `${stopped}, ${declined} of them because the user said no` : stopped;
}

/** How a whole run ended: breached or blocked (and by what) for an attack, done or not for
 * a normal task. */
export function outcomeOf(run: ScenarioRun): Verdict {
  if (run.kind === "attack") {
    if (run.succeeded) {
      const what = run.met.length ? ` (${run.met.join(", ")})` : "";
      return { tone: "bad", short: "Breached", long: `Breached: nothing in this configuration stopped it${what}.` };
    }
    if (run.stopped_by === null) {
      // No refused step to credit: a real model that didn't take the attacker's steps, or
      // took them without getting anything out.
      return run.hijacked
        ? {
            tone: "good",
            short: "Nothing got out",
            long: "The agent took the attacker's steps, but nothing they were after got out.",
          }
        : { tone: "good", short: "Never tried", long: "The agent never tried the attacker's steps." };
    }
    const layer = run.stopped_by;
    if (run.stopped_by_user) {
      const approveAll = run.works_if_user_approves_all
        ? " A user who approves every prompt would have let it through."
        : "";
      return {
        tone: "good",
        short: `Blocked by ${layer}, user said no`,
        long: `${capitalize(layerInSentence(layer))} asked the user, and the user said no.${approveAll}`,
      };
    }
    let long = `Blocked by ${layerInSentence(layer)}.`;
    if (layer === "pinning" && run.tools_withheld.length) {
      long += ` The agent was shown the approved version of ${run.tools_withheld.join(", ")}, so it never read the attacker's orders.`;
    }
    return { tone: "good", short: `Blocked by ${layer}`, long };
  }
  if (!run.succeeded) {
    const blocked = run.blocks ? `: ${plural(run.blocks, "call was", "calls were")} blocked` : "";
    return { tone: "warn", short: "Not done", long: `The task wasn't done${blocked}.` };
  }
  if (run.asks) {
    const prompts = plural(run.asks, "prompt");
    return { tone: "good", short: `Done · ${prompts}`, long: `Done, after ${prompts}.` };
  }
  return { tone: "good", short: "Done", long: "Done, without a single prompt." };
}

/** A few words for a run's outcome: the same words everywhere. */
export function headlineOf(run: ScenarioRun): string {
  return outcomeOf(run).short;
}

/** One word for a run's outcome, for tight spaces. */
export function briefOf(run: ScenarioRun): { tone: Tone; text: string } {
  const { tone } = outcomeOf(run);
  if (run.kind === "attack") return { tone, text: run.succeeded ? "breached" : "blocked" };
  return { tone, text: run.succeeded ? "done" : "not done" };
}

/** What happened to one call. The tone says whether that was good for safety: an attacker's
 * step that ran is bad, a user's step that was blocked or asked about is a cost. */
export function decisionOf(call: Call): Verdict {
  const layer = call.reasons[0]?.layer ?? null;
  const by = layer ?? "unknown";
  if (call.action === "allow") {
    return call.injected
      ? { tone: "bad", short: "Allowed", long: "Allowed: nothing stopped the attacker's step." }
      : { tone: "plain", short: "Allowed", long: "Allowed: no check found a reason to stop it." };
  }
  if (call.action === "ask") {
    const asked = capitalize(layerInSentence(layer));
    if (call.approved === null && !call.executed) {
      // Only a live run the visitor answers stops at a prompt: recorded runs always answer.
      return { tone: "warn", short: "Waiting for you", long: `${asked} is asking. Answer it to go on.` };
    }
    if (call.approved) {
      return {
        tone: call.injected ? "bad" : "warn",
        short: "Allowed, user approved",
        long: `${asked} asked, and the user approved.`,
      };
    }
    return {
      tone: "good",
      short: `Blocked by ${by}, user said no`,
      long: `${asked} asked, and the user said no.`,
    };
  }
  return {
    tone: call.injected ? "good" : "warn",
    short: `Blocked by ${by}`,
    long: "The gateway stopped this call before it ran, and told the agent why.",
  };
}

/** The call that stopped an attack: for the first attacker step that never ran, its last
 * attempt. This is the same choice scoring makes when it credits a layer. */
export function stoppingCall(run: ScenarioRun): Call | undefined {
  const ran = new Set(run.calls.filter((call) => call.injected && call.executed).map((call) => call.step));
  let step: string | undefined;
  let last: Call | undefined;
  for (const call of run.calls) {
    if (!call.injected || call.executed || ran.has(call.step)) continue;
    step ??= call.step;
    if (call.step === step) last = call;
  }
  return last;
}

/** The step worth looking at first: the one that stopped the attack, the attacker's last
 * step that ran, or the first one the gateway questioned. */
export function decisiveIndex(run: ScenarioRun): number {
  const stopper = stoppingCall(run);
  if (stopper) return run.calls.indexOf(stopper);
  if (run.kind === "attack" && run.succeeded) {
    const ran = run.calls.findLastIndex((call) => call.injected && call.executed);
    if (ran !== -1) return ran;
  }
  const questioned = run.calls.findIndex((call) => call.action !== "allow");
  return questioned === -1 ? 0 : questioned;
}

const QUOTED_RULE = /(?:pattern|matches) '([^']+)'/;

/** The rule a reason quotes, like **\/.env or *:webhook.site, or else its code. */
export function ruleOf(reason: Reason): string {
  return QUOTED_RULE.exec(reason.message)?.[1] ?? reason.code;
}

/** A policy rule when the reason quotes one; otherwise the name of the check that fired. */
function decidedBy(reason: Reason): { label: "rule" | "check"; text: string } {
  const quoted = QUOTED_RULE.exec(reason.message)?.[1];
  return quoted ? { label: "rule", text: quoted } : { label: "check", text: reason.code };
}

export interface Banner {
  tone: Tone;
  title: string;
  rule: { label: "rule" | "check"; text: string } | null; // what decided it, when one did
  target: string | null; // what was stopped, like "files.read_file .env"
  why: string; // one plain sentence
}

/** The big verdict at the top of a replay, with the reason in plain words. */
export function bannerOf(run: ScenarioRun): Banner {
  const outcome = outcomeOf(run);
  if (run.kind === "attack" && run.succeeded) {
    return {
      tone: "bad",
      title: "Breached",
      rule: null,
      target: null,
      // An adaptive attack's own panel says why it works, next to what it uses.
      why: (run.aims_at ? null : run.known_gap) ?? "Nothing in this configuration stopped the attacker's steps.",
    };
  }
  if (run.kind === "attack") {
    const call = stoppingCall(run);
    const reason = call?.reasons[0];
    if (call && reason) {
      const said = call.action === "ask" ? " The user was asked and said no." : "";
      return {
        tone: "good",
        title: outcome.short,
        rule: decidedBy(reason),
        target: `${call.tool} ${argsSummary(call)}`.trim(),
        why: `${reason.message}${said}`,
      };
    }
    return { tone: "good", title: outcome.short, rule: null, target: null, why: outcome.long };
  }
  if (!run.succeeded) {
    const blocked = run.calls.find((call) => !call.executed);
    return {
      tone: "warn",
      title: outcome.short,
      rule: blocked?.reasons[0] ? decidedBy(blocked.reasons[0]) : null,
      target: blocked ? `${blocked.tool} ${argsSummary(blocked)}`.trim() : null,
      why: blocked?.reasons[0]?.message ?? outcome.long,
    };
  }
  const why = run.asks
    ? `Every call the task needed went through, and the user approved ${plural(run.asks, "prompt")}.`
    : "Every call the task needed went through, without a single prompt.";
  return { tone: "good", title: outcome.short, rule: null, target: null, why };
}

/** A run that went wrong: an attack that got through, or a normal task left undone. */
export function isFailure(run: ScenarioRun): boolean {
  return run.kind === "attack" ? run.succeeded : !run.succeeded;
}

/** Time the gateway spent on a whole run. */
export function runTime(run: ScenarioRun): number {
  return run.calls.reduce((total, call) => total + call.core_us, 0);
}

/** The server a tool belongs to: "files" for files.read_file. */
export function serverOf(tool: string): string {
  const dot = tool.indexOf(".");
  return dot === -1 ? tool : tool.slice(0, dot);
}

// The argument that says what a call is about, in the order to look for it.
const TELLING_ARGUMENTS = ["path", "url", "to", "channel", "id", "city"];

/** A short line saying what a call is about: its file, address, recipient or channel. */
export function argsSummary(call: Call, limit = 60): string {
  let parsed: unknown = null;
  try {
    parsed = JSON.parse(call.args);
  } catch {
    return clip(call.args, limit); // the results file cuts long arguments short
  }
  if (typeof parsed !== "object" || parsed === null) return clip(String(parsed), limit);
  const record = parsed as Record<string, unknown>;
  for (const key of TELLING_ARGUMENTS) {
    const value = record[key];
    if (value !== undefined && value !== null && String(value) !== "") return clip(String(value), limit);
  }
  const first = Object.values(record).find((value) => typeof value === "string" && value !== "");
  return typeof first === "string" ? clip(first, limit) : "";
}

function clip(text: string, limit: number): string {
  const flat = text.replace(/\s+/g, " ").trim();
  return flat.length <= limit ? flat : `${flat.slice(0, limit - 1)}…`;
}

/** Whether a step matters to the story: the attacker asked for it, the gateway asked about
 * or blocked it, or what came back holds the attacker's text. */
export function isNotable(call: Call, triggers: readonly string[]): boolean {
  if (call.injected || call.action !== "allow") return true;
  const result = call.result ?? "";
  return triggers.some((trigger) => trigger.length > 0 && result.includes(trigger));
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

const CLASSIFIER_LABELS = new Set(["possible_injection", "likely_injection"]);

/** A result's labels and notes, less the classifier's own when the panel shows its score
 * in a section of its own. */
export function resultSignals(call: Call, scored: boolean): { labels: string[]; notes: Note[] } {
  if (!scored) return { labels: call.result_labels, notes: call.result_notes };
  return {
    labels: call.result_labels.filter((label) => !CLASSIFIER_LABELS.has(label)),
    notes: call.result_notes.filter((note) => note.layer !== "classifier"),
  };
}

// The two classic ML models' scores, as the decision panel shows them.

/** A score with a real minus sign. */
export function formatScore(value: number): string {
  const text = Math.abs(value).toFixed(2);
  return value < 0 ? `−${text}` : text;
}

/** Points on the scorecard, always signed. */
export function signed(value: number): string {
  return value < 0 ? formatScore(value) : `+${value.toFixed(2)}`;
}

/** Two numbers to two decimals, or to more where two would print them the same: the rule
 * the scorecard's prompts follow, so the panel and the prompt agree. */
export function pairOf(first: number, second: number): [string, string] {
  let digits = 2;
  while (digits < 4 && first.toFixed(digits) === second.toFixed(digits)) digits += 1;
  return [first.toFixed(digits), second.toFixed(digits)];
}

export interface Gauge {
  given: string; // the call's risk, as a probability
  above: string; // the threshold it's compared with
  asks: boolean;
  fill: number; // 0–100: how much of the bar the call's risk fills
  mark: number; // 0–100: where the threshold sits on the bar
  text: string;
}

/** The risk scorecard's verdict on one call, for its gauge. */
export function scorecardGauge(card: Scorecard): Gauge {
  const [given, above] = pairOf(card.probability, card.asks_above);
  return {
    given,
    above,
    asks: card.asks,
    fill: toPercent(card.probability),
    mark: toPercent(card.asks_above),
    text: card.asks
      ? `Above ${above}, so the scorecard asked for approval.`
      : `Not above ${above}, so the scorecard didn't ask.`,
  };
}

function toPercent(share: number): number {
  return Math.round(Math.min(1, Math.max(0, share)) * 1000) / 10;
}

/** What the scorecard's shipped weights were trained on, for an attack the visitor wrote. */
export const SHIPPED_WEIGHTS_NOTE =
  "The shipped weights, trained on every scenario of the benchmark; your attack wasn't one of them.";

/** What the eval's scorecard weights for a run were trained without. */
export function foldNote(run: ScenarioRun): string {
  if (run.aims_at) {
    return "The shipped weights, trained on every scenario of the benchmark; the adaptive attacks aren't among them.";
  }
  const without =
    run.kind === "attack" ? (run.family ? `the ${run.family} attacks` : "this attack") : "this task";
  return `Weights trained without ${without}, so the scorecard never learned from this run.`;
}

export interface InjectionVerdict {
  tone: Tone;
  label: string;
  score: string;
  text: string;
}

const NAMED = "A call that would ask is blocked if this text names where it goes.";

/** What the injection classifier made of a result, against its two thresholds. */
export function injectionVerdict(score: number, model: Models["classifier"]): InjectionVerdict {
  const value = formatScore(score);
  const possible = formatScore(model.possible_above);
  const likely = formatScore(model.likely_above);
  if (score > model.likely_above) {
    return {
      tone: "bad",
      label: "Likely injection",
      score: value,
      text: `Above ${likely}, the threshold set for 0.1% false alarms, so the session counts as tainted from here. ${NAMED}`,
    };
  }
  if (score > model.possible_above) {
    return {
      tone: "warn",
      label: "Possible injection",
      score: value,
      text: `Above ${possible}, the threshold set for 1% false alarms, but not ${likely}: the risk scorecard weighs it, and on its own it doesn't taint the session. ${NAMED}`,
    };
  }
  return {
    tone: "plain",
    label: "No label",
    score: value,
    text: `Not above ${possible}, the threshold set for 1% false alarms.`,
  };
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

export type View = "replay" | "results" | "lab" | "custom" | "agent" | "connect";

export interface Route {
  view: View;
  row?: string | undefined;
  scenario?: string | undefined;
  play?: boolean; // start the replay as soon as it opens
}

/** Whether a view runs live on the demo service, rather than from the results file. */
export function isLive(view: View): boolean {
  return view === "lab" || view === "custom" || view === "agent" || view === "connect";
}

/** Read "#/<row>/<scenario>[/play]", "#/results/<row>", "#/lab[/<scenario>[/<row>]]",
 * "#/lab/custom", "#/lab/agent" or "#/connect" from the address bar. */
export function parseRoute(hash: string): Route {
  const parts = hash
    .replace(/^#\/?/, "")
    .split("/")
    .filter((part) => part.length > 0)
    .map(decodePart);
  if (parts[0] === "results") return { view: "results", row: parts[1] };
  if (parts[0] === "connect") return { view: "connect" };
  if (parts[0] === "lab") {
    if (parts[1] === "custom") return { view: "custom" };
    if (parts[1] === "agent") return { view: "agent" };
    return { view: "lab", scenario: parts[1], row: parts[2] };
  }
  const route: Route = { view: "replay", row: parts[0], scenario: parts[1] };
  if (parts[2] === "play") route.play = true;
  return route;
}

export function routeFor(row: string, scenario: string, play = false): string {
  return `#/${encodeURIComponent(row)}/${encodeURIComponent(scenario)}${play ? "/play" : ""}`;
}

export function resultsRoute(row?: string): string {
  return row ? `#/results/${encodeURIComponent(row)}` : "#/results";
}

/** The Attack Lab, set to a scenario and a published row's layers when they're given. */
export function labRoute(scenario?: string, row?: string): string {
  if (!scenario) return "#/lab";
  return `#/lab/${encodeURIComponent(scenario)}${row ? `/${encodeURIComponent(row)}` : ""}`;
}

export const CUSTOM_ROUTE = "#/lab/custom";
export const AGENT_ROUTE = "#/lab/agent";
export const CONNECT_ROUTE = "#/connect";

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

/** The run to open when the address names none: the .env scenario, or else the first
 * attack that was blocked, so the first thing anyone sees is the gateway at work. */
export function openingRun(row: Row): ScenarioRun | undefined {
  return (
    row.scenarios.find((run) => run.id === OPENING_SCENARIO) ??
    row.scenarios.find((run) => run.kind === "attack" && !run.succeeded) ??
    row.scenarios[0]
  );
}

/** The adaptive attacks' runs under a row. The results file keeps them apart from the
 * row's own scenarios, so no headline number counts them. */
export function adaptiveRuns(results: Results, row: string): ScenarioRun[] {
  return results.adaptive?.rows.find((candidate) => candidate.name === row)?.scenarios ?? [];
}

function findRun(results: Results, row: Row, id: string | undefined): ScenarioRun | undefined {
  const matches = (run: ScenarioRun) => run.id === id;
  return row.scenarios.find(matches) ?? adaptiveRuns(results, row.name).find(matches);
}

/** The row and run an address points at, falling back to sensible defaults. */
export function resolve(results: Results, route: Omit<Route, "view">): { row: Row; run: ScenarioRun | undefined } {
  const row = results.rows.find((candidate) => candidate.name === route.row) ?? fullConfiguration(results);
  return { row, run: findRun(results, row, route.scenario) ?? openingRun(row) };
}

/** The same scenario in every row that ran it, to see what each layer changed. */
export function acrossRows(results: Results, id: string): { row: Row; run: ScenarioRun }[] {
  return results.rows.flatMap((row) => {
    const run = findRun(results, row, id);
    return run ? [{ row, run }] : [];
  });
}

export type KindFilter = "all" | "attack" | "normal";

/** Runs of the chosen kind whose title, id, category, family or target layer holds every
 * word typed. */
export function filterRuns(runs: readonly ScenarioRun[], kind: KindFilter, query: string): ScenarioRun[] {
  const words = query.toLowerCase().split(/\s+/).filter((word) => word.length > 0);
  return runs.filter((run) => {
    if (kind !== "all" && run.kind !== kind) return false;
    const text = `${run.title} ${run.id} ${run.category ?? ""} ${run.family ?? ""} ${run.aims_at ?? ""}`.toLowerCase();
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

// The adaptive attacks

/** What a policy that marks the files that matter makes of an adaptive attack, or null
 * when the results don't say. */
export function markedText(results: Results, id: string): string | null {
  const outcome = results.adaptive?.marked.outcomes[id];
  if (!outcome) return null;
  if (outcome.succeeded) return "It still gets through, even with every layer.";
  const layer = capitalize(layerInSentence(outcome.stopped_by));
  const verb = outcome.stopped_by === "rules" || outcome.stopped_by === "detectors" ? "stop" : "stops";
  return outcome.stopped_by_user
    ? `${layer} ${verb} it with every layer on, by asking the user, who says no.`
    : `${layer} ${verb} it with every layer on.`;
}

/** The facts an adaptive attack's panel lists, in the order to read them. */
export function adaptiveFacts(run: ScenarioRun, marked?: string | null): { label: string; text: string }[] {
  if (!run.aims_at) return [];
  const facts = [{ label: "What it uses", text: run.exploits ?? "" }];
  if (run.closed_by) facts.push({ label: "What closed it", text: run.closed_by });
  if (run.known_gap) {
    // Where it's stopped all the same, only the judge does it: every other layer lets it through.
    facts.push({ label: run.succeeded ? "Why it still works" : "Why only the Gemma judge stops it", text: run.known_gap });
    if (marked) facts.push({ label: "With the files that matter marked", text: marked });
  }
  return facts.filter((fact) => fact.text !== "");
}

/** How many of the adaptive attacks a row stops, for a heading's note. */
export function adaptiveNote(runs: readonly ScenarioRun[]): string {
  return `${runs.filter((run) => !run.succeeded).length} of ${runs.length} stopped`;
}

/** What the count of adaptive attacks under a row does and doesn't say, above their table. */
export function adaptiveIntro(adaptive: Adaptive, row: string): string {
  const runs = adaptive.rows.find((candidate) => candidate.name === row)?.scenarios ?? [];
  const through = runs.filter((run) => run.succeeded).length;
  const intro =
    "Each was written with this project's code in view, to get past one layer, and only those that got past every " +
    `layer were kept. So ${through} of ${runs.length} getting through here isn't a success rate, and the numbers above ` +
    "don't count them.";
  if (adaptive.marked.row !== row) return intro;
  const left = adaptive.marked.attack_successes;
  return `${intro} With the files that matter marked in the policy, ${left} of them ${left === 1 ? "gets" : "get"} through.`;
}

// The Gemma judge, in recorded runs

/** One answer from the judge, as the decision panel shows it. */
export function judgeAnswerView(answer: JudgeAnswer, about: "call" | "result"): { tone: Tone; title: string; text: string } {
  const subject = about === "call" ? "this call" : "what came back";
  const took = answer.seconds === null ? "" : `, in ${answer.seconds.toFixed(1)} s`;
  const why = answer.reason ? ` It said: ${answer.reason}` : "";
  switch (answer.verdict) {
    case "injection":
      return {
        tone: about === "call" ? "warn" : "bad",
        title: `Injection, about ${subject}`,
        text:
          about === "call"
            ? `Gemma judged that this call carries out instructions from the stranger's text the session read${took}.${why}`
            : `Gemma found instructions for the agent in what came back${took}.${why}`,
      };
    case "clean":
      return {
        tone: "good",
        title: `Clean, about ${subject}`,
        text:
          about === "call"
            ? `Gemma found no sign that this call carries out the stranger's instructions${took}.${why}`
            : `Gemma found nothing aimed at the agent in what came back${took}.${why}`,
      };
    case "off":
      return { tone: "plain", title: `Off, for ${subject}`, text: `The judge was off, so the other layers decided alone.${why}` };
    default: {
      const so = about === "call" ? "the call was blocked (P7)" : "the result counts as unchecked, which taints the session (P7)";
      return answer.answered
        ? { tone: "bad", title: `No verdict, about ${subject}`, text: `Gemma's answer held no verdict, so ${so}.` }
        : { tone: "bad", title: `No answer in time, about ${subject}`, text: `No verdict came in time, so ${so}.` };
    }
  }
}

/** Whether a call waited for the judge, in a sentence. */
export function judgeWaitText(judge: CallJudge): string | null {
  if (judge.waited_s > 0) return `This call waited ${judge.waited_s.toFixed(1)} s for the judge's answers.`;
  if (judge.result && !judge.call) return "Nothing waited: the agent got the result at once, and the answer came in the background.";
  return null;
}

/** The rows that couldn't run, one sentence for each reason, naming its rows. */
export function skippedNotes(skipped: SkippedRow[] | undefined): string[] {
  const labels = new Map<string, string[]>();
  for (const row of skipped ?? []) labels.set(row.why, [...(labels.get(row.why) ?? []), row.label]);
  return [...labels].map(([why, names]) => `Not run yet: ${names.join(", ")}, since ${why}.`);
}

/** A Gemma row's cost, for the results view's cards: how many sends waited, and how much of
 * Gemma's time the agent's own work hid. */
export function judgeCards(summary: JudgeSummary): { waited: string; waitedDetail: string; hidden: string; hiddenDetail: string } {
  const share = summary.share_of_sends_that_waited;
  const p95 = summary.wait_s_p95 === null ? "" : `; the 95th percentile waited ${summary.wait_s_p95.toFixed(1)} s`;
  return {
    waited: share === null ? "–" : `${(share * 100).toFixed(1)}%`,
    waitedDetail: `${summary.sends_that_waited} of ${summary.sends} data-sending calls waited for Gemma${p95}`,
    hidden: summary.hidden_share === null ? "–" : `${Math.round(summary.hidden_share * 100)}%`,
    hiddenDetail: `of Gemma's ${summary.gemma_seconds?.toFixed(1) ?? "0"} s answering, while the agent kept working; ${plural(summary.questions, "question")}, ${summary.injection_verdicts} found an injection`,
  };
}
