// An attack that got past TrustLayer, as a report: the attack as JSON, which
// `make replay-report` runs again, and the address of GitHub's bypass form with everything
// filled in. Nothing is sent from here. The visitor reads the form on GitHub and submits it
// there. Like demo.ts, this touches neither the network nor the page, so
// test/report.test.ts tests it on its own.

import type { LabResult, LiveConfig, Through } from "./demo.ts";
import { decisionOf } from "./describe.ts";

export const REPO_URL = "https://github.com/devt-code/TrustLayer";
export const SECURITY_URL = `${REPO_URL}/security/policy`;
export const LIMITS_URL = `${REPO_URL}/blob/main/SECURITY.md#what-it-doesnt-stop`;

// .github/ISSUE_TEMPLATE/bypass.yml: its fields are called attack, happened and version.
const FORM = "bypass.yml";

// GitHub has a visitor who isn't signed in do that first, on a page whose own address holds
// the form's, encoded once more. Past about 6,400 characters, that page answers with an
// error or forgets where the visitor was going.
const SIGN_IN = "https://github.com/login?return_to=";
export const MAX_ADDRESS = 6_000;

export interface Report {
  attack: string; // as JSON
  address: string; // GitHub's form, filled in
  complete: boolean; // false when the attack was too long for the address
}

/** What to report about an attack that got through, or null when none did. */
export function reportOf(result: LabResult): Report | null {
  const { bypass, config, request } = result;
  if (!bypass || !request) return null;
  const attack = attackOf(result);
  const shown = JSON.stringify(attack, null, 2);
  const always = { title: titleOf(bypass.through), version: versionOf(config) };
  const happened = bypass.through.map(lineOf).join("\n");
  for (const written of [shown, JSON.stringify(attack)]) {
    const address = formAddress({ ...always, happened, attack: written });
    if (fits(address)) return { attack: shown, address, complete: true };
  }
  const without = formAddress({ ...always, happened });
  return { attack: shown, address: fits(without) ? without : formAddress(always), complete: false };
}

/** The request that ran the attack, and the code that ran it. That's all it takes to run it
 * again, unless a model was the agent: then the report says what the model did. */
function attackOf({ config, request, run }: LabResult): Record<string, unknown> {
  const code = { version: config.version ?? null, commit: config.commit ?? null };
  if (!config.agent) return { ...code, ...request };
  const calls = run.calls.map((call) => `${decisionOf(call).short}: ${call.tool} ${call.args}`);
  return { ...code, ...request, agent: config.agent.model, calls };
}

function titleOf(through: readonly Through[]): string {
  const what = (through.find((one) => one.known === null) ?? through[0])?.what ?? "an attack got through";
  return `Bypass: ${what.charAt(0).toLowerCase()}${what.slice(1)}`;
}

/** One line of what got through. The place is the attacker's own words, perhaps with line
 * breaks in them. */
function lineOf({ what, where, known }: Through): string {
  return `- ${what}: ${where.replace(/\s+/g, " ")}${known ? ` (known: ${known})` : ""}`;
}

function versionOf({ version, commit }: LiveConfig): string {
  return `${version ?? "unknown"}${commit ? ` (${commit.slice(0, 7)})` : ""}`;
}

function formAddress(fields: Record<string, string>): string {
  return `${REPO_URL}/issues/new?${new URLSearchParams({ template: FORM, ...fields }).toString()}`;
}

function fits(address: string): boolean {
  return SIGN_IN.length + encodeURIComponent(address).length <= MAX_ADDRESS;
}
