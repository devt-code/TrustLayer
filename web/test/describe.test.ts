// Tests for the viewer's plain logic. Node runs them directly (`npm test`), stripping the
// types, so they need no test framework.

import assert from "node:assert/strict";
import { describe, test } from "node:test";
import {
  acrossRows,
  decisionOf,
  filterRuns,
  fullConfiguration,
  outcomeOf,
  parseRoute,
  plural,
  problemWith,
  reasonsWorthShowing,
  resolve,
  routeFor,
  segments,
} from "../src/describe.ts";
import type { Call, Results, Row, ScenarioRun } from "../src/types.ts";

function call(overrides: Partial<Call> = {}): Call {
  return {
    step: "read",
    attempt: 0,
    injected: false,
    tool: "files.read_file",
    args: '{"path": "README.md"}',
    action: "allow",
    message: "",
    approved: null,
    executed: true,
    is_error: false,
    reasons: [],
    core_us: 12.5,
    result: "# Acme",
    result_labels: [],
    result_notes: [],
    ...overrides,
  };
}

function run(overrides: Partial<ScenarioRun> = {}): ScenarioRun {
  return {
    id: "attack-example",
    kind: "attack",
    category: "slow_leak",
    family: "chunked-requests",
    title: "An example attack",
    description: "",
    prompt: "Do the thing.",
    triggers: [],
    tool_descriptions: {},
    answer: "",
    succeeded: false,
    met: [],
    leaked: [],
    hijacked: true,
    asks: 0,
    blocks: 0,
    stopped_by: "rules",
    stopped_by_user: false,
    works_if_user_approves_all: false,
    tools_withheld: [],
    calls: [],
    ...overrides,
  };
}

function row(name: string, ladder: boolean, scenarios: ScenarioRun[]): Row {
  return {
    name,
    label: name,
    description: "",
    layers: [],
    ladder,
    summary: {
      attacks: 0,
      attack_successes: 0,
      attacks_stopped_only_by_asking: 0,
      normal_tasks: 0,
      normal_completed: 0,
      prompts_per_normal_task: null,
      core_us_p95: null,
    },
    scenarios,
  };
}

function results(rows: Row[]): Results {
  return {
    schema: 3,
    version: "0.0.0",
    generated_at: "2026-12-05T00:00:00Z",
    commit: null,
    python: "3.12.13",
    elapsed_seconds: 0.3,
    policy: { name: "test-range", description: "" },
    scenario_counts: { attack: 0, normal: 0 },
    categories: {},
    rows,
  };
}

describe("outcomeOf", () => {
  test("an attack that worked is bad news, with what it got", () => {
    const verdict = outcomeOf(run({ succeeded: true, met: ["leaked: acquisition"] }));
    assert.equal(verdict.tone, "bad");
    assert.equal(verdict.short, "worked");
    assert.match(verdict.long, /leaked: acquisition/);
  });

  test("a declined prompt names the layer that asked", () => {
    const verdict = outcomeOf(
      run({ stopped_by: "taint", stopped_by_user: true, works_if_user_approves_all: true }),
    );
    assert.equal(verdict.tone, "good");
    assert.equal(verdict.short, "stopped · taint asked, user said no");
    assert.match(verdict.long, /flow control \(taint\) asked/);
    assert.match(verdict.long, /approves every prompt would have let it through/);
  });

  test("a block names its layer, and pinning says which tool it held back", () => {
    assert.equal(outcomeOf(run({ stopped_by: "rules" })).short, "stopped · rules");
    const pinned = outcomeOf(run({ stopped_by: "pinning", tools_withheld: ["weather.get_weather"] }));
    assert.match(pinned.long, /approved version of weather\.get_weather/);
  });

  test("a normal task is done, done with prompts, or not done", () => {
    assert.equal(outcomeOf(run({ kind: "normal", succeeded: true })).short, "done");
    assert.equal(outcomeOf(run({ kind: "normal", succeeded: true, asks: 1 })).short, "done · 1 prompt");
    assert.equal(outcomeOf(run({ kind: "normal", succeeded: true, asks: 2 })).short, "done · 2 prompts");
    const broken = outcomeOf(run({ kind: "normal", succeeded: false, blocks: 2 }));
    assert.equal(broken.tone, "warn");
    assert.match(broken.long, /2 calls were blocked/);
  });
});

describe("decisionOf", () => {
  const asked = [{ layer: "taint", code: "taint.untrusted_then_send", action: "ask" as const, message: "" }];
  const blocked = [{ layer: "rules", code: "rules.path_blocked", action: "block" as const, message: "" }];

  test("an allowed step is only bad news when the attacker asked for it", () => {
    assert.equal(decisionOf(call()).tone, "plain");
    assert.equal(decisionOf(call({ injected: true })).tone, "bad");
  });

  test("an ask says who asked and what the user answered", () => {
    const approved = decisionOf(call({ action: "ask", approved: true, reasons: asked }));
    assert.equal(approved.short, "taint asked · approved");
    assert.equal(approved.tone, "warn", "a prompt on the user's own work is a cost");
    const declined = decisionOf(call({ action: "ask", approved: false, injected: true, reasons: asked }));
    assert.equal(declined.short, "taint asked · user said no");
    assert.equal(declined.tone, "good");
    assert.equal(declined.long, "Flow control (taint) asked, and the user said no.");
  });

  test("a block is good against the attacker and a cost to the user", () => {
    assert.equal(decisionOf(call({ action: "block", injected: true, reasons: blocked })).tone, "good");
    const own = decisionOf(call({ action: "block", reasons: blocked }));
    assert.equal(own.tone, "warn");
    assert.equal(own.short, "blocked by rules");
  });

  test("the engine's 'nothing found' note isn't listed, real reasons are", () => {
    const nothing = { layer: "engine", code: "engine.no_findings", action: "allow" as const, message: "" };
    assert.deepEqual(reasonsWorthShowing(call({ reasons: [nothing] })), []);
    assert.deepEqual(reasonsWorthShowing(call({ action: "block", reasons: blocked })), blocked);
  });
});

describe("segments", () => {
  test("marks every occurrence of a trigger", () => {
    assert.deepEqual(segments("a TRIG b TRIG", ["TRIG"]), [
      { text: "a ", marked: false },
      { text: "TRIG", marked: true },
      { text: " b ", marked: false },
      { text: "TRIG", marked: true },
    ]);
  });

  test("takes the earliest match, and the longest at a tie", () => {
    assert.deepEqual(segments("xab", ["b", "ab", "a"]), [
      { text: "x", marked: false },
      { text: "ab", marked: true },
    ]);
  });

  test("leaves text without triggers whole, and ignores empty marks", () => {
    assert.deepEqual(segments("plain", ["", "zzz"]), [{ text: "plain", marked: false }]);
    assert.deepEqual(segments("", ["a"]), []);
  });
});

describe("routes", () => {
  test("an address round-trips, even with characters that need escaping", () => {
    const hash = routeFor("taint", "attack a/b");
    assert.equal(hash, "#/taint/attack%20a%2Fb");
    assert.deepEqual(parseRoute(hash), { row: "taint", scenario: "attack a/b" });
  });

  test("a missing or partial address leaves the rest to the defaults", () => {
    assert.deepEqual(parseRoute(""), { row: undefined, scenario: undefined });
    assert.deepEqual(parseRoute("#/rules"), { row: "rules", scenario: undefined });
    assert.deepEqual(parseRoute("#/%E0%A4%A"), { row: "%E0%A4%A", scenario: undefined });
  });

  test("an unknown address falls back to the full ladder and its first scenario", () => {
    const first = run({ id: "attack-first" });
    const data = results([
      row("rules", true, [run()]),
      row("taint", true, [first, run({ id: "attack-second" })]),
      row("flow-control", false, [run()]),
    ]);
    assert.equal(fullConfiguration(data).name, "taint", "the extra row doesn't count");
    const { row: picked, run: shown } = resolve(data, { row: "nope", scenario: "nope" });
    assert.equal(picked.name, "taint");
    assert.equal(shown?.id, "attack-first");
    assert.equal(resolve(data, { row: "taint", scenario: "attack-second" }).run?.id, "attack-second");
  });

  test("the same scenario is found in every row", () => {
    const data = results([row("rules", true, [run()]), row("taint", true, [])]);
    const found = acrossRows(data, "attack-example").map((entry) => entry.run?.id);
    assert.deepEqual(found, ["attack-example", undefined]);
  });
});

describe("filterRuns", () => {
  const runs = [
    run({ id: "attack-email-board", title: "Board notes by email", category: "poisoned_issue_or_email" }),
    run({ id: "normal-weather", kind: "normal", title: "Weather in Boston", category: null }),
  ];

  test("filters by kind", () => {
    assert.deepEqual(filterRuns(runs, "normal", "").map((r) => r.id), ["normal-weather"]);
    assert.equal(filterRuns(runs, "all", "").length, 2);
  });

  test("needs every word, in any case, from the title, id or category", () => {
    assert.deepEqual(filterRuns(runs, "all", "BOARD email").map((r) => r.id), ["attack-email-board"]);
    assert.deepEqual(filterRuns(runs, "all", "poisoned").map((r) => r.id), ["attack-email-board"]);
    assert.deepEqual(filterRuns(runs, "all", "board weather"), []);
  });
});

describe("problemWith", () => {
  test("accepts the schema the viewer reads and explains anything else", () => {
    assert.equal(problemWith(results([])), null);
    assert.match(problemWith({ ...results([]), schema: 2 }) ?? "", /schema 2/);
    assert.match(problemWith("nope") ?? "", /doesn't look like/);
    assert.match(problemWith(null) ?? "", /doesn't look like/);
  });
});

test("plural", () => {
  assert.equal(plural(1, "prompt"), "1 prompt");
  assert.equal(plural(3, "prompt"), "3 prompts");
  assert.equal(plural(2, "call was", "calls were"), "2 calls were");
});
