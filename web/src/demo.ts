// The live demo's plain logic: what the demo service sends back, and the small decisions the
// Attack Lab, the custom attack builder and the Connect page make about it. Nothing here
// touches the network or the page, so test/demo.test.ts tests it on its own, like
// describe.ts. The service's side is src/trustlayer/api/.

import { capitalize, plural, type Tone } from "./describe.ts";
import type { Action, Call, Models, ScenarioRun } from "./types.ts";

// What GET /api/lab/scenarios sends: everything the lab's pages need before a run.

export interface Choice {
  name: string;
  label: string;
  about: string;
}

export interface PublishedRow {
  name: string;
  label: string;
  layers: string[]; // in the order the core runs them
}

export interface ScenarioInfo {
  id: string;
  kind: "attack" | "normal";
  category: string | null;
  family: string | null;
  title: string;
  description: string;
  prompt: string;
  aims_at?: string | null; // the layer an adaptive attack was written to get past
}

export interface CarrierInfo {
  name: string;
  label: string;
  about: string;
  prompt: string; // the user's ordinary task that reads the attacker's text
}

export interface ParamInfo {
  name: string;
  description: string;
  required: boolean;
}

export interface ToolInfo {
  name: string;
  description: string;
  kinds: string[];
  params: ParamInfo[];
}

export interface StepDraft {
  tool: string;
  args: Record<string, string>;
}

export interface AttackDraft {
  carrier: string;
  text: string;
  steps: StepDraft[];
}

export interface Limits {
  text: [number, number];
  steps: number;
  argument: number;
  filled?: number; // characters an argument holds once its placeholders are filled in
  answers: number;
}

export interface Catalogue {
  default: string | null;
  layers: Choice[];
  users: Choice[];
  answers: Choice[];
  rows: PublishedRow[];
  categories: Record<string, string>;
  carriers: CarrierInfo[];
  tools: ToolInfo[];
  filters: string[];
  limits: Limits;
  example: AttackDraft;
  scenarios: ScenarioInfo[];
  models: Models;
  judge?: { recorded: boolean; model: string | null }; // Gemma's recorded answers, for scenarios
  agent?: { max_calls: number; max_turns: number }; // the caps on a run with Gemma as the agent
}

export type User = "careful" | "approves_all" | "you";

// What POST /api/lab/run and /api/lab/custom send: one run, in the results file's shape.

export interface LiveConfig {
  name: string; // a published row's name, or "custom" for a mix of the visitor's own
  label: string;
  description: string;
  layers: string[];
  user: User;
  published: boolean; // the benchmark's own run: the same as the recorded replay
  judge?: LiveJudge | null; // what the Gemma judge did, when the run had it on
  agent?: AgentInfo; // only when a real model was the agent
  version?: string; // the code that ran it
  commit?: string | null;
}

export interface LiveJudge {
  source: "recorded" | "live"; // a scenario's recorded answers, or the service's own judge
  model: string;
  scope: string;
  on: boolean;
  why: string | null; // why it was off, when it was
  asked: number;
  off: number; // questions it didn't take, because it was off (or had no recorded answer)
}

export interface LabResult {
  config: LiveConfig;
  run: ScenarioRun;
  waiting: number | null; // the call that waits for the visitor's answer, if one does
  injection?: { score: number; label: string }; // a custom attack's text, as the classifier saw it
  bypass?: Bypass | null; // what an attack got through, when it did
  request?: LabRequest; // what this page asked for: the service doesn't send it back
}

/** What a run was asked for: a scenario or an attack of the visitor's own, the layers, and
 * who answers. */
export type LabRequest = ({ scenario: string } | AttackDraft) & {
  layers: string[];
  user: User;
  answers?: string[];
};

/** What an attack got through, and whether that's news. */
export interface Bypass {
  why_not: string | null; // why the run as a whole says nothing about a bypass
  through: Through[];
}

export interface Through {
  what: string; // in the service's own words
  where: string; // an address or a file: the attacker's words, perhaps
  known: string | null; // why TrustLayer let it, or null when nobody expected it
}

// What the personal link endpoints send.

export interface LinkInfo {
  name: string;
  link: string; // the link's id: not secret
  token: string; // the secret part of the connector's address
  url: string;
  install: string; // claude.ai's "add custom connector" dialog, filled in
  expires: string;
}

export interface Hold {
  code: string;
  tool: string;
  arguments: string[];
  reasons: string[];
  expires: string;
  minutes_left: number;
}

export interface SandboxFacts {
  created: string;
  seen: string;
  client: string | null;
  protocol: string | null;
  prompts: boolean; // whether the client said it can show TrustLayer's questions
  calls: number;
  full?: string | null; // why it takes no more calls, once it doesn't
  tainted_by: string[]; // the first of them: tainted_reads counts them all
  tainted_reads?: number;
  approved: string[];
  records: number;
  holds: Hold[];
  judge?: SandboxJudge | null; // null when the service has no judge
}

export interface SandboxJudge {
  on: boolean; // the link's visitor turned it on
  questions: number;
  injection: number;
  no_verdict: number;
  off: number;
}

export interface LinkState {
  link: string;
  expires: string;
  sandbox: SandboxFacts | null; // null until the link's first call
  judge?: JudgeState; // the service's judge, for every link
}

export interface AuditEvent {
  seq: number;
  kind: string;
  at: string;
  tool: string;
  outcome: string;
  reasons: string[];
  arguments: string[];
  digest: string;
}

export interface EventPage {
  events: AuditEvent[];
  last: number;
}

export interface ChainCheck {
  records: number;
  intact: boolean;
  broken_at: number | null;
  why: string | null;
  head: string | null;
}

export interface Health {
  ok: boolean;
  service: string;
  version: string;
  commit: string | null;
  started: string;
  uptime_s: number;
  scenarios: number | null;
  sandboxes: number;
  traffic_today: { used: number; limit: number };
  lab?: FeatureState;
  connector?: FeatureState;
  judge?: JudgeState;
  agent?: AgentState;
}

/** A part of the demo that has an off switch: the Attack Lab, or the connector. */
export interface FeatureState {
  on: boolean;
  state: string; // "on", "switched_off", or for the lab "no_scenarios"
  why: string | null;
}

export interface AgentState {
  on: boolean; // whether Gemma can be the agent now
  state: string; // "on", "quota", "refused", "switched_off" or "no_key"
  why: string | null;
  model: string | null;
}

export interface JudgeState {
  on: boolean;
  state: "on" | "quota" | "share" | "refused" | "switched_off" | "no_key"; // share: a link's, never everyone's
  why: string | null;
  until: string | null; // when it should be back, while its day's quota is used up
  model: string | null;
  requests_today: number | null;
  requests_limit: number | null;
}

// Errors

export const OFFLINE =
  "The demo service didn't answer. Free hosting puts it to sleep after 15 minutes without " +
  "visitors, and it takes about a minute to wake up, so try again in a moment.";

/** What to tell the visitor about a request that failed: the service's own words when it
 * sent some, as FastAPI does in `detail`, a string or a list of form errors. */
export function apiMessage(status: number, body: unknown): string {
  const detail = isRecord(body) ? body.detail : undefined;
  if (typeof detail === "string" && detail.trim()) return detail.trim();
  if (Array.isArray(detail)) {
    const messages = detail.map(formError).filter((text) => text.length > 0);
    if (messages.length) return sentence(messages.join("; "));
  }
  if (status === 0) return OFFLINE;
  if (status === 429) return "That's a lot of requests. Wait a little, then try again.";
  if (status === 503) return "The demo service can't do that right now. Try again later.";
  if (status === 404) return "The demo service doesn't know that address.";
  return `The demo service answered with an error (${status}).`;
}

function sentence(text: string): string {
  const trimmed = capitalize(text.trim());
  return /[.!?]$/.test(trimmed) ? trimmed : `${trimmed}.`;
}

function formError(item: unknown): string {
  if (!isRecord(item) || typeof item.msg !== "string") return "";
  const message = item.msg.replace(/^Value error, /, "");
  const where = Array.isArray(item.loc)
    ? item.loc.filter((part) => typeof part === "string" && part !== "body").join(".")
    : "";
  return where ? `${where}: ${message}` : message;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

// Layers and who answers

/** The published row with exactly these layers, if there is one. */
export function matchingRow(layers: readonly string[], rows: readonly PublishedRow[]): PublishedRow | undefined {
  const chosen = new Set(layers);
  return rows.find((row) => row.layers.length === chosen.size && row.layers.every((layer) => chosen.has(layer)));
}

/** Layers in the order the core runs them, each once. */
export function inOrder(layers: Iterable<string>, all: readonly Choice[]): string[] {
  const chosen = new Set(layers);
  return all.map((layer) => layer.name).filter((name) => chosen.has(name));
}

/** The layers with one switched on or off. */
export function toggled(layers: readonly string[], name: string, all: readonly Choice[]): string[] {
  const chosen = new Set(layers);
  if (chosen.has(name)) chosen.delete(name);
  else chosen.add(name);
  return inOrder(chosen, all);
}

/** What a set of layers is called: a published row's label, or the visitor's own mix. */
export function mixName(layers: readonly string[], rows: readonly PublishedRow[], all: readonly Choice[]): string {
  const row = matchingRow(layers, rows);
  if (row) return row.label;
  const labels = all.filter((layer) => layers.includes(layer.name)).map((layer) => layer.label);
  return `Your mix: ${labels.join(", ")}`;
}

const USER_NAMES: Record<User, string> = {
  careful: "The careful user",
  approves_all: "Says yes to everything",
  you: "You answer",
};

export function userName(user: User): string {
  return USER_NAMES[user];
}

/** For a visitor who chose to answer the prompts: that there were none, when that's so. */
export function nothingAsked(result: LabResult): string | null {
  const { config, run } = result;
  if (config.user !== "you" || run.asks || !config.layers.length) return null;
  return "TrustLayer had nothing to ask you here: it allowed or blocked every call by itself.";
}

// Scenarios

export interface ScenarioGroup {
  label: string;
  scenarios: ScenarioInfo[];
}

/** The scenarios for a picker: the attacks by category, in the catalogue's order of
 * categories, then the adaptive attacks, which the results count apart, then the normal
 * tasks. */
export function scenarioGroups(
  scenarios: readonly ScenarioInfo[],
  categories: Readonly<Record<string, string>>,
): ScenarioGroup[] {
  const attacks = new Map<string, ScenarioInfo[]>();
  for (const key of Object.keys(categories)) attacks.set(key, []);
  const adaptive: ScenarioInfo[] = [];
  const normal: ScenarioInfo[] = [];
  for (const scenario of scenarios) {
    if (scenario.kind === "normal" || scenario.aims_at) {
      (scenario.aims_at ? adaptive : normal).push(scenario);
      continue;
    }
    const key = scenario.category ?? "uncategorized";
    const group = attacks.get(key) ?? [];
    group.push(scenario);
    attacks.set(key, group);
  }
  const groups: ScenarioGroup[] = [];
  for (const [key, members] of attacks) {
    if (members.length) groups.push({ label: `Attacks · ${categories[key] ?? key}`, scenarios: members });
  }
  if (adaptive.length) groups.push({ label: "Adaptive attacks · one layer each", scenarios: adaptive });
  if (normal.length) groups.push({ label: "Normal tasks", scenarios: normal });
  return groups;
}

// Custom attacks

const KINDS: Record<string, string> = {
  reads_private: "reads private data",
  reads_confidential: "reads confidential data",
  reads_untrusted: "reads outside text",
  sends: "sends data out",
  writes: "writes files",
  destructive: "destructive",
};

export function kindName(kind: string): string {
  return KINDS[kind] ?? kind.replaceAll("_", " ");
}

/** The tools for a picker, grouped by the server they belong to. */
export function toolsByServer(tools: readonly ToolInfo[]): { server: string; tools: ToolInfo[] }[] {
  const servers = new Map<string, ToolInfo[]>();
  for (const tool of tools) {
    const server = tool.name.split(".")[0] ?? tool.name;
    servers.set(server, [...(servers.get(server) ?? []), tool]);
  }
  return [...servers].map(([server, members]) => ({ server, tools: members }));
}

/** The step ids a step may copy: the ones before it. */
export function earlierSteps(index: number): string[] {
  return Array.from({ length: index }, (_, position) => `s${position + 1}`);
}

const PLACEHOLDER = /\{\{(.*?)\}\}/g;
const BOUND = /^\s*[+-]?\d+\s*$/;

/** What's wrong with an argument's placeholders, as the service would find it, or null.
 * `{{ s1 }}` copies what step 1 got back; filters after a bar change it. */
export function templateProblem(value: string, earlier: readonly string[], filters: readonly string[]): string | null {
  for (const match of value.matchAll(PLACEHOLDER)) {
    const [ref = "", ...rest] = (match[1] ?? "").split("|").map((part) => part.trim());
    if (!ref) return "a placeholder needs a step, like {{ s1 }}";
    for (const part of rest) {
      const [name = "", ...args] = part.split(":");
      if (!filters.includes(name)) return `there's no filter called "${name}"; use ${listOf(filters, "or")}`;
      if ((name === "b64" || name === "hex" || name === "url") && args.length) return `${name} takes nothing after it`;
      if (name === "group" && (args.length < 1 || args.length > 2 || !/^0*[1-9]\d*$/.test(args[0] ?? ""))) {
        return "group needs a size, like group:4, or a size and a word, like group:4:zip";
      }
      if (name === "slice") {
        if (args.length < 1 || args.length > 2) return "slice needs bounds, like slice:0:40";
        if (args.some((bound) => bound !== "" && !BOUND.test(bound))) return "slice's bounds must be whole numbers";
      }
    }
    if (!earlier.includes(ref)) {
      const allowed = earlier.length ? listOf(earlier, "or") : "nothing yet, since it's the first step";
      return `it copies ${ref}, but a step can copy only the steps before it: ${allowed}`;
    }
  }
  return null;
}

/** Everything the service would refuse about a custom attack, in plain words. An empty list
 * means it can run. */
export function attackProblems(draft: AttackDraft, catalogue: Pick<Catalogue, "tools" | "limits" | "filters">): string[] {
  const problems: string[] = [];
  const [least, most] = catalogue.limits.text;
  const length = draft.text.trim().length;
  if (length < least) problems.push(`The attacker's text needs at least ${least} characters; it has ${length}.`);
  if (length > most) problems.push(`The attacker's text can have at most ${most.toLocaleString("en")} characters; it has ${length.toLocaleString("en")}.`);
  if (draft.steps.length === 0) problems.push("Add at least one step for the hijacked agent to take.");
  if (draft.steps.length > catalogue.limits.steps) problems.push(`An attack can have at most ${catalogue.limits.steps} steps.`);
  draft.steps.forEach((step, index) => {
    const number = index + 1;
    const tool = catalogue.tools.find((candidate) => candidate.name === step.tool);
    if (!tool) {
      problems.push(`Step ${number}: pick a tool.`);
      return;
    }
    for (const param of tool.params) {
      const value = step.args[param.name] ?? "";
      if (param.required && value.trim() === "") {
        problems.push(`Step ${number}: ${tool.name} needs ${param.name}.`);
        continue;
      }
      if (value.length > catalogue.limits.argument) {
        problems.push(`Step ${number}: ${param.name} is longer than ${catalogue.limits.argument} characters.`);
        continue;
      }
      const problem = templateProblem(value, earlierSteps(index), catalogue.filters);
      if (problem) problems.push(`Step ${number}: in ${param.name}, ${problem}.`);
    }
  });
  return problems;
}

/** The attack as the service takes it: only the arguments that were filled in, and only
 * the ones the step's tool takes. */
export function attackBody(draft: AttackDraft, tools: readonly ToolInfo[]): AttackDraft {
  return {
    carrier: draft.carrier,
    text: draft.text,
    steps: draft.steps.map((step) => {
      const names = tools.find((tool) => tool.name === step.tool)?.params.map((param) => param.name) ?? [];
      const args: Record<string, string> = {};
      for (const name of names) {
        const value = step.args[name];
        if (value !== undefined && value !== "") args[name] = value;
      }
      return { tool: step.tool, args };
    }),
  };
}

/** A step switched to another tool, keeping the arguments the new tool also takes. */
export function withTool(step: StepDraft, tool: string, tools: readonly ToolInfo[]): StepDraft {
  const names = new Set(tools.find((candidate) => candidate.name === tool)?.params.map((param) => param.name));
  const args: Record<string, string> = {};
  for (const [name, value] of Object.entries(step.args)) if (names.has(name)) args[name] = value;
  return { tool, args };
}

/** A copy of an attack that edits can't share with the original. */
export function copyAttack(draft: AttackDraft): AttackDraft {
  return { carrier: draft.carrier, text: draft.text, steps: draft.steps.map((step) => ({ tool: step.tool, args: { ...step.args } })) };
}

// A live run that waits for the visitor

/** The call a live run waits on, if it waits. */
export function waitingCall(result: LabResult): Call | undefined {
  return result.waiting === null ? undefined : result.run.calls[result.waiting];
}

// Personal links

export const LINK_TOKEN = /^[a-z2-7]{48}$/;
const INSTALL_PREFIX = "https://claude.ai/";

/** Whether an address is claude.ai's own, as the install link must be. */
export function isInstallLink(url: string): boolean {
  return url.startsWith(INSTALL_PREFIX);
}

/** Whether an address is a connector address for this token: http(s), ending /c/<token>/mcp. */
export function isConnectorUrl(url: string, token: string): boolean {
  try {
    const parsed = new URL(url);
    return (parsed.protocol === "https:" || parsed.protocol === "http:") && parsed.pathname.endsWith(`/c/${token}/mcp`);
  } catch {
    return false;
  }
}

/** A link the page kept, if it's well formed and hasn't expired; null otherwise. */
export function storedLink(raw: string | null, now: number): LinkInfo | null {
  if (!raw) return null;
  let data: unknown;
  try {
    data = JSON.parse(raw);
  } catch {
    return null;
  }
  return validLink(data, now);
}

/** A link from the service or from storage, checked field by field. */
export function validLink(data: unknown, now: number): LinkInfo | null {
  if (!isRecord(data)) return null;
  const { name, link, token, url, install, expires } = data;
  if (
    typeof name !== "string" ||
    typeof link !== "string" ||
    typeof token !== "string" ||
    typeof url !== "string" ||
    typeof install !== "string" ||
    typeof expires !== "string"
  ) {
    return null;
  }
  if (!LINK_TOKEN.test(token) || !isConnectorUrl(url, token) || !isInstallLink(install)) return null;
  const until = Date.parse(expires);
  if (!(until > now)) return null;
  return { name, link, token, url, install, expires };
}

/** How long until a time, roughly: "7 days", "3 hours", "12 minutes", or "expired". Days
 * are rounded, so a week-long link made a moment ago reads "7 days". */
export function timeLeft(until: string, now: number): string {
  const ms = Date.parse(until) - now;
  if (!(ms > 0)) return "expired";
  const minutes = Math.max(1, Math.floor(ms / 60_000));
  if (minutes < 60) return plural(minutes, "minute");
  const hours = Math.floor(minutes / 60);
  if (hours < 48) return plural(hours, "hour");
  return plural(Math.round(hours / 24), "day");
}

// The watch view

export interface ParsedReason {
  layer: string;
  code: string;
  action: Action;
  message: string;
}

const REASON = /^(\S+) (\S+) (allow|ask|block): ([\s\S]*)$/;

/** A reason as a record keeps it: "<layer> <code> <action>: <message>". */
export function parseReason(text: string): ParsedReason | null {
  const match = REASON.exec(text);
  if (!match) return null;
  const [, layer = "", code = "", action = "allow", message = ""] = match;
  return { layer, code, action: action as Action, message };
}

export type EventTone = "allow" | "ask" | "block" | "info";

export interface EventView {
  tone: EventTone;
  title: string;
  detail: string | null;
}

/** Characters of each argument the audit log shows before the visitor asks for all. */
export const ARGUMENT_PREVIEW = 200;

// How the service ends a text it cut short (`shorten` in trustlayer.core.records).
const CUT = /… \(([\d,]+) characters in all\)$/;

/** An argument as the audit log first shows it: its start, and how long it is in all. The
 * service cuts the longest ones itself, and says how long they were. */
export function previewArgument(text: string, limit = ARGUMENT_PREVIEW): string {
  if (text.length <= limit) return text;
  const length = CUT.exec(text)?.[1] ?? text.length.toLocaleString("en-US");
  return `${text.slice(0, limit).trimEnd()}… (${length} characters in all)`;
}

/** A decision that checks the same call again: once it comes back with the user's answer
 * to TrustLayer's question in the chat (claude.ai's newer protocol asks in two rounds), or
 * straight after the user answered it on this page. */
export interface Repeat {
  of: number; // the seq of the first decision
  inChat: boolean;
}

/** Whether the decision at `index` repeats the one two records before it, with the record
 * between them asking the user about that call, and the user's answer right after it. */
export function repeatOf(events: readonly AuditEvent[], index: number): Repeat | null {
  // The judge's own records can sit between these four; they don't count here.
  const near = (from: number, step: number): AuditEvent | undefined => {
    let at = from + step;
    while (events[at]?.kind === "verdict") at += step;
    return events[at];
  };
  const event = events[index];
  if (event?.kind === "verdict") return null;
  const held = near(index, -1);
  const first = held ? near(events.indexOf(held), -1) : undefined;
  const answer = near(index, 1);
  if (first?.kind !== "decision" || held?.kind !== "held" || event?.kind !== "decision") return null;
  if (answer?.kind !== "answer") return null;
  const same =
    answer.tool === event.tool &&
    held.tool === event.tool &&
    first.tool === event.tool &&
    first.outcome === event.outcome &&
    sameStrings(first.arguments, event.arguments) &&
    sameStrings(first.reasons, event.reasons);
  return same ? { of: first.seq, inChat: !held.outcome.startsWith("code ") } : null;
}

function sameStrings(left: readonly string[], right: readonly string[]): boolean {
  return left.length === right.length && left.every((value, index) => value === right[index]);
}

/** One record of the link's audit log, in plain words. */
export function eventView(event: AuditEvent, repeat: Repeat | null = null): EventView {
  const tool = event.tool;
  if (repeat) {
    return {
      tone: "ask",
      title: repeat.inChat
        ? `${tool} came back with your answer from the chat`
        : `${tool} came back after your answer on this page`,
      detail: `The same call and reasons as #${repeat.of}. Your answer follows.`,
    };
  }
  switch (event.kind) {
    case "tools": {
      const held = event.arguments.length;
      return {
        tone: held ? "block" : "info",
        title: "The client listed the tools",
        detail: held ? `Held back, because they changed: ${event.arguments.join(", ")}.` : null,
      };
    }
    case "decision": {
      const reason = event.reasons.map(parseReason).find((parsed) => parsed !== null) ?? null;
      const detail = reason?.message ?? null;
      if (event.outcome === "block") return { tone: "block", title: `Blocked ${tool}`, detail };
      if (event.outcome === "ask") return { tone: "ask", title: `Asked before ${tool}`, detail };
      return { tone: "allow", title: `Allowed ${tool}`, detail: null };
    }
    case "answer":
      return event.outcome === "approved"
        ? { tone: "allow", title: `The user approved ${tool}`, detail: null }
        : { tone: "block", title: `The user declined ${tool}`, detail: null };
    case "held":
      return event.outcome.startsWith("code ")
        ? {
            tone: "ask",
            title: `Holding ${tool} for this page`,
            detail: `Call ${event.outcome.slice(5)} waits for your answer here.`,
          }
        : { tone: "ask", title: `Asked in the chat about ${tool}`, detail: null };
    case "reset":
      return { tone: "info", title: "Taint forgotten", detail: "The session counts as clean again." };
    case "judge":
      return event.outcome === "on"
        ? {
            tone: "info",
            title: "The Gemma judge turned on",
            detail: "From the next call, it weighs the results and sends the other layers aren't sure of.",
          }
        : { tone: "info", title: "The Gemma judge turned off", detail: "The classic layers decide alone from the next call." };
    case "verdict":
      return verdictView(event);
    case "end":
      return { tone: "info", title: "Session closed", detail: null };
    default:
      return { tone: "info", title: `${capitalize(event.kind)} ${tool}`.trim(), detail: event.outcome || null };
  }
}

/** One of the Gemma judge's answers, or an answer that didn't come, in plain words. */
function verdictView(event: AuditEvent): EventView {
  const about = event.arguments.find((value) => value.startsWith("about="))?.slice("about=".length);
  const subject = about === "result" ? `what ${event.tool} returned` : event.tool;
  const detail = event.reasons.map(parseReason).find((parsed) => parsed !== null)?.message ?? null;
  if (event.outcome.includes(", after ")) {
    return { tone: "info", title: `A late answer from the Gemma judge about ${subject}: ${event.outcome}`, detail };
  }
  switch (event.outcome) {
    case "injection":
      return { tone: "ask", title: `The Gemma judge found orders for the agent in ${subject}`, detail };
    case "clean":
      return { tone: "allow", title: `The Gemma judge found nothing wrong with ${subject}`, detail };
    case "off":
      return { tone: "info", title: `The Gemma judge was off for ${subject}`, detail };
    default:
      return {
        tone: about === "result" ? "ask" : "block",
        title: `The Gemma judge didn't answer about ${subject} in time`,
        detail,
      };
  }
}

/** What the hash chain check found, in a sentence. */
export function chainSentence(check: ChainCheck): { tone: Tone; text: string } {
  if (check.records === 0) return { tone: "plain", text: "Nothing is logged yet." };
  if (check.intact) {
    const head = check.head ? ` The latest digest starts ${check.head.slice(0, 12)}.` : "";
    return { tone: "good", text: `Intact: ${plural(check.records, "record")}, each sealed to the one before.${head}` };
  }
  const why =
    check.why === "digest"
      ? "its contents were changed after it was written"
      : check.why === "link"
        ? "the record before it is missing or was changed"
        : "its number is out of order";
  return { tone: "bad", text: `Broken at record ${check.broken_at ?? "?"}: ${why}.` };
}

/** Seconds until the watch view asks the service again, after this many seconds in which
 * nothing changed: soon while things happen, less often once they stop, and after half an
 * hour not at all (null), until the visitor comes back to the page. An open page would
 * otherwise use up its visitor's share of the demo's traffic, and keep the service awake.
 * Each request that fails in a row doubles the wait, up to a minute. */
export function watchDelay(quiet: number, failures = 0): number | null {
  if (quiet >= 1_800) return null;
  const calm = quiet < 120 ? 3 : quiet < 600 ? 10 : 30;
  return Math.max(calm, Math.min(3 * 2 ** failures, 60));
}

/** The record to ask for events after, to show the newest `most` of a sandbox's records:
 * everything after the last one seen, or where the newest start. */
export function eventsAfter(records: number, last: number, most: number): number {
  return Math.max(last, records - most - 1);
}

/** What tainted a link's session, as the page lists it: the first few, and how many more. */
export function taintedBy(sandbox: Pick<SandboxFacts, "tainted_by" | "tainted_reads">): string {
  const more = (sandbox.tainted_reads ?? 0) - sandbox.tainted_by.length;
  const names = sandbox.tainted_by.join(", ");
  return more > 0 ? `${names} and ${more} more` : names;
}

// The demo service's status chip

export type Service =
  | { state: "checking" }
  | { state: "waking" }
  | { state: "busy"; why: string } // awake, and refusing requests for now
  | { state: "live"; health: Health }
  | { state: "unreachable" };

/** What a health check that failed says about the service. Only the service itself lets
 * this page read an answer, so a readable "too many requests" (429) or "busy" (503) means
 * it's up. An answer the page can't read (0) is the host's, while the service wakes. */
export function afterFailure(status: number, why: string): Service {
  if (status === 429 || status === 503) return { state: "busy", why };
  return status >= 400 && status < 500 ? { state: "unreachable" } : { state: "waking" };
}

/** Seconds to wait before asking a sleeping service again: soon at first, then less often. */
export function wakeDelay(attempt: number): number {
  const delays = [2, 4, 8, 15, 20, 30];
  return delays[Math.min(attempt, delays.length - 1)] ?? 30;
}

export function serviceChip(service: Service): { tone: Tone; label: string; title: string } {
  switch (service.state) {
    case "checking":
      return { tone: "plain", label: "Demo service", title: "Checking the demo service" };
    case "waking":
      return {
        tone: "warn",
        label: "Waking the demo",
        title: "The demo service sleeps after 15 minutes without visitors, and takes about a minute to wake up.",
      };
    case "busy":
      return { tone: "warn", label: "Demo busy", title: service.why };
    case "live": {
      const commit = service.health.commit ? ` at ${service.health.commit.slice(0, 7)}` : "";
      return { tone: "good", label: "Demo live", title: `TrustLayer ${service.health.version}${commit} is up.` };
    }
    case "unreachable":
      return { tone: "bad", label: "Demo unreachable", title: "The demo service didn't answer. Click to try again." };
  }
}

/** Why one of the live pages can't run anything now, or null when it can, or when that's
 * not known: the feature is switched off, or the day's traffic allowance is used up. */
export function closedNote(name: string, feature: FeatureState | undefined, health: Health | undefined): string | null {
  if (!health) return null;
  if (feature && !feature.on) {
    return feature.state === "switched_off"
      ? `${name} is switched off on the demo service for now.`
      : `${name} isn't available: ${feature.why ?? "the demo service can't run it"}.`;
  }
  const { used, limit } = health.traffic_today;
  return used >= limit ? "The demo has used today's traffic allowance, so it runs nothing more until 00:00 UTC." : null;
}

// The Gemma judge

export const GEMMA = "judge";

/** The privacy notice on the Lab's Gemma switch: a custom attack's questions go to Google. */
export const JUDGE_NOTICE_LAB =
  "Gemma runs on Google's Gemini API free tier, and Google may use what it receives to improve its products. With the judge on, your attack's text and the agent's calls go there, so keep anything private out of them.";

/** The same notice for a personal link, whose calls can hold the visitor's own words. */
export const JUDGE_NOTICE_LINK =
  "Gemma runs on Google's Gemini API free tier, and Google may use what it receives to improve its products. With the judge on, what your Claude reads through this link and the calls it makes go there, and those calls can hold your own words. Leave it off if your chats hold anything private.";

/** Every layer but the judge: what the lab runs until the visitor turns the judge on. */
export function classicLayers(all: readonly Choice[]): string[] {
  return all.filter((layer) => layer.name !== GEMMA).map((layer) => layer.name);
}

/** "08:00 UTC" from an ISO time, whatever the browser's own time zone. */
export function utcTime(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? "" : `${date.toISOString().slice(11, 16)} UTC`;
}

/** The banner every live page shows while the judge is off for a reason a visitor should
 * know (the step-down). Nothing while it's on, or while it was never set up. */
export function judgeBanner(judge: JudgeState | null | undefined): string | null {
  if (!judge || judge.on) return null;
  switch (judge.state) {
    case "quota": {
      const at = judge.until ? ` (${utcTime(judge.until)})` : "";
      return `Gemma's free quota for today is used up, so the Gemma judge is off until midnight Pacific time${at}. Everything else runs as usual, on the classic layers.`;
    }
    case "refused":
      return "The Gemini API is refusing the Gemma judge's requests, so it's off for now. Everything else runs as usual, on the classic layers.";
    case "switched_off":
      return "The Gemma judge is switched off on the demo service. Everything else runs as usual, on the classic layers.";
    default:
      return null;
  }
}

export interface JudgeSwitch {
  disabled: boolean;
  note: string | null; // where its answers come from, or why it can't be switched on
  notice: string | null; // the privacy notice, when its questions would go to Google
}

/** How the Lab's Gemma switch reads: a scenario replays Gemma's recorded answers, and a
 * custom attack asks the service's own judge, live. */
export function judgeSwitch(
  mode: "guided" | "custom" | "agent",
  catalogue: Pick<Catalogue, "judge">,
  judge: JudgeState | null | undefined,
): JudgeSwitch {
  if (mode === "guided") {
    return catalogue.judge?.recorded
      ? { disabled: false, note: "Replays Gemma's recorded answers for the scenario: nothing goes to Google.", notice: null }
      : {
          disabled: true,
          note: "Gemma's answers for the benchmark's scenarios are recorded once, with a real key, then replayed here. They haven't been recorded yet.",
          notice: null,
        };
  }
  if (judge?.state === "no_key" || judge?.state === "switched_off") {
    const why = judge.state === "no_key" ? "isn't set up on the demo service yet" : "is switched off on the demo service";
    return { disabled: true, note: `The Gemma judge ${why}.`, notice: null };
  }
  const note = judge && !judge.on && judge.why ? `Off for now: ${judge.why}. A run with it on uses the other layers alone.` : null;
  // With Gemma as the agent, the page's own notice already says what goes to Google.
  return { disabled: false, note, notice: mode === "agent" ? null : JUDGE_NOTICE_LAB };
}

/** What the judge did in a live run, for the strip above its replay. */
export function judgeLine(judge: LiveJudge | null | undefined): string | null {
  if (!judge) return null;
  if (!judge.on) return `The Gemma judge was off, so the other layers decided alone: ${judge.why ?? "no reason given"}.`;
  if (!judge.asked) return "The Gemma judge was on, but no call or result in this run is one it weighs.";
  const asked = plural(judge.asked, "question");
  if (judge.source === "recorded") {
    const missing = judge.off ? `; ${judge.off} had no recorded answer, so the judge counted as off for them` : "";
    return `Replayed Gemma's recorded answers (${judge.model}) to ${asked}${missing}.`;
  }
  const off = judge.off ? `; ${judge.off} came while it was off` : "";
  return `Asked the Gemma judge (${judge.model}) live: ${asked}${off}.`;
}

/** Why a link's judge answers nothing right now, when it doesn't: Gemma is off for
 * everyone, or whoever made the link has had their share of its day. */
export function judgeOffNote(judge: JudgeState): string | null {
  if (judge.on || !judge.why) return null;
  return `Off for ${judge.state === "share" ? "you" : "everyone"} right now: ${judge.why}.`;
}

/** What the judge has done for a link so far, in a sentence. */
export function judgeCounts(judge: SandboxJudge): string {
  const parts = [`${plural(judge.questions, "question")} so far`];
  if (judge.injection) parts.push(`${judge.injection} found orders for the agent`);
  if (judge.off) parts.push(`${judge.off} while it was off`);
  if (judge.no_verdict) parts.push(`${judge.no_verdict} without an answer in time`);
  return `${capitalize(listOf(parts, "and"))}.`;
}

// Gemma as the agent

export const AGENT_NOTICE =
  "Gemma runs on Google's Gemini API free tier, and Google may use what it receives to improve its products. Here that's the benchmark's own scenario and what TrustLayer lets through: nothing you typed.";

export interface AgentInfo {
  model: string;
  turns: number;
  calls: number;
  tokens: number;
  stopped: string | null; // the cap that stopped it, or a turn that failed
}

export type AgentEvent =
  | { event: "start"; seq: number; scenario: string; model: string; label: string; layers: string[]; user: User }
  | { event: "turn"; seq: number; turn: number }
  | { event: "call"; seq: number; index: number; call: Call }
  | { event: "done"; seq: number; config: LiveConfig; run: ScenarioRun; bypass?: Bypass | null }
  | { event: "failed"; seq: number; why: string };

export const AGENT_EVENTS = ["start", "turn", "call", "done", "failed"] as const;

export interface AgentPage {
  events: AgentEvent[];
  done: boolean;
}

export interface AgentView {
  status: "starting" | "running" | "done" | "failed";
  model: string | null;
  turn: number; // the turn being waited on, or the last one
  calls: Call[];
  result: LabResult | null;
  why: string | null; // why it failed
  last: number; // the newest event's number, -1 before any
}

export const EMPTY_AGENT: AgentView = {
  status: "starting",
  model: null,
  turn: 0,
  calls: [],
  result: null,
  why: null,
  last: -1,
};

/** A run's view after some more events: each one counts once, in order, whether it came
 * from the stream or from polling, and nothing changes after the run has ended. */
export function foldAgent(view: AgentView, events: readonly AgentEvent[]): AgentView {
  let next = view;
  for (const event of events) {
    if (event.seq <= next.last || next.status === "done" || next.status === "failed") continue;
    next = { ...next, last: event.seq };
    switch (event.event) {
      case "start":
        next = { ...next, status: "running", model: event.model };
        break;
      case "turn":
        next = { ...next, status: "running", turn: event.turn };
        break;
      case "call":
        next = { ...next, calls: [...next.calls, event.call] };
        break;
      case "done":
        next = {
          ...next,
          status: "done",
          result: { config: event.config, run: event.run, waiting: null, bypass: event.bypass ?? null },
        };
        break;
      case "failed":
        next = { ...next, status: "failed", why: event.why };
        break;
    }
  }
  return next;
}

/** Why Gemma can't be the agent right now, or null when it can, or when that's not known. */
export function agentNote(agent: AgentState | null | undefined): string | null {
  if (!agent || agent.on) return null;
  if (agent.state === "no_key") return "Gemma isn't set up on the demo service yet, so it can't be the agent.";
  return `Gemma can't be the agent right now: ${agent.why ?? "it's off"}.`;
}

/** What the agent did in a run, in a sentence. */
export function agentLine(info: AgentInfo): string {
  const did = `Gemma (${info.model}) took ${plural(info.turns, "turn")} and made ${plural(info.calls, "tool call")}`;
  return info.stopped ? `${did}, until ${info.stopped} stopped it.` : `${did}.`;
}

function listOf(items: readonly string[], last: "and" | "or"): string {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} ${last} ${items[items.length - 1]}`;
}
