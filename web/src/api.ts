// Requests to the demo service (src/trustlayer/api/). Its address comes from the build:
// vite.config.ts sets __DEMO_API__ to the live service, to VITE_DEMO_API when that's set,
// or to "" in the dev server, which passes /api and /healthz on to a local service.

import {
  apiMessage,
  validLink,
  type AgentPage,
  type AttackDraft,
  type Catalogue,
  type ChainCheck,
  type EventPage,
  type Health,
  type LabRequest,
  type LabResult,
  type LinkInfo,
  type LinkState,
  type User,
} from "./demo.ts";

declare const __DEMO_API__: string;

export const API: string = __DEMO_API__;

// A request waits this long at most. A sleeping service answers its first request once it
// has woken up, which takes about a minute.
const TIMEOUT_MS = 90_000;

/** A request the service refused, or that never reached it (status 0). */
export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** The message for anything a request threw. */
export function messageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return apiMessage(0, null);
}

interface Init {
  method?: "GET" | "POST";
  body?: unknown;
  timeout?: number; // milliseconds
  cache?: RequestCache;
}

async function request<T>(path: string, init: Init = {}): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  let body: string | undefined;
  if (init.body !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(init.body);
  }
  let response: Response;
  try {
    response = await fetch(`${API}${path}`, {
      method: init.method ?? "GET",
      headers,
      body: body ?? null,
      credentials: "omit", // the service uses no cookies, and capability links aren't cookies
      cache: init.cache ?? "no-store",
      signal: AbortSignal.timeout(init.timeout ?? TIMEOUT_MS),
    });
  } catch {
    // Offline, timed out, or an answer without CORS headers, as a waking service may send.
    throw new ApiError(0, apiMessage(0, null));
  }
  let data: unknown = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }
  if (!response.ok) throw new ApiError(response.status, apiMessage(response.status, data));
  return data as T;
}

/** Where the service is, for a sentence: its host, or this page's own server in development. */
export function serviceHost(): string {
  if (!API) return "this page's own server";
  try {
    return new URL(API).host;
  } catch {
    return API;
  }
}

export function getHealth(timeout: number): Promise<Health> {
  return request<Health>("/healthz", { timeout });
}

let catalogue: Promise<Catalogue> | null = null;

/** What the lab can run. Asked for once; a failure is forgotten, so the next call asks again. */
export function getCatalogue(): Promise<Catalogue> {
  if (!catalogue) {
    // The service lets a browser keep this for a few minutes.
    catalogue = request<Catalogue>("/api/lab/scenarios", { cache: "default" }).catch((error: unknown) => {
      catalogue = null;
      throw error;
    });
  }
  return catalogue;
}

export interface Choices {
  layers: string[];
  user: User;
  answers: string[];
}

export function runScenario(scenario: string, choices: Choices): Promise<LabResult> {
  return run("/api/lab/run", { scenario, ...choices });
}

export function runAttack(attack: AttackDraft, choices: Choices): Promise<LabResult> {
  return run("/api/lab/custom", { ...attack, ...choices });
}

/** A run, kept together with what asked for it: a report of a bypass needs both, whatever
 * the form says by then. */
async function run(path: string, asked: LabRequest): Promise<LabResult> {
  const result = await request<LabResult>(path, { method: "POST", body: asked });
  return { ...result, request: asked };
}

/** Start a run with Gemma as the agent: the answer comes at once, with the run's id. */
export function startAgent(body: LabRequest): Promise<{ id: string }> {
  return request<{ id: string }>("/api/lab/agent", { method: "POST", body });
}

const agentPath = (id: string) => `/api/lab/agent/${encodeURIComponent(id)}`;

/** Where a run's events stream, as server-sent events. */
export function agentStreamUrl(id: string): string {
  return `${API}${agentPath(id)}/stream`;
}

/** A run's events after the one numbered `after`, for when the stream doesn't get through. */
export function agentEvents(id: string, after: number): Promise<AgentPage> {
  return request<AgentPage>(`${agentPath(id)}?after=${after}`, { timeout: 30_000 });
}

/** A new personal link, checked before the page keeps it. */
export async function newLink(): Promise<LinkInfo> {
  const data = await request<unknown>("/api/links", { method: "POST" });
  const link = validLink(data, Date.now());
  if (!link) throw new ApiError(502, "The demo service sent a link this page doesn't understand.");
  return link;
}

// The token is the link's secret, so it only ever goes in the path of a request to the
// service, never in this page's own address.
const linkPath = (token: string) => `/api/links/${encodeURIComponent(token)}`;

export function linkState(token: string): Promise<LinkState> {
  return request<LinkState>(linkPath(token), { timeout: 30_000 });
}

export function linkEvents(token: string, after: number): Promise<EventPage> {
  return request<EventPage>(`${linkPath(token)}/events?after=${after}`, { timeout: 30_000 });
}

export function verifyLink(token: string): Promise<ChainCheck> {
  return request<ChainCheck>(`${linkPath(token)}/verify`);
}

export function answerHold(token: string, code: string, approve: boolean, remember = false): Promise<LinkState> {
  return request<LinkState>(`${linkPath(token)}/holds/${encodeURIComponent(code)}`, {
    method: "POST",
    body: { approve, remember },
  });
}

export function resetLink(token: string): Promise<LinkState> {
  return request<LinkState>(`${linkPath(token)}/reset`, { method: "POST" });
}

export function restartLink(token: string): Promise<LinkState> {
  return request<LinkState>(`${linkPath(token)}/restart`, { method: "POST" });
}

/** Turn the Gemma judge on or off for the link's sandbox. */
export function setLinkJudge(token: string, on: boolean): Promise<LinkState> {
  return request<LinkState>(`${linkPath(token)}/judge`, { method: "POST", body: { on } });
}
