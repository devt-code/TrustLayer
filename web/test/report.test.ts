// Tests for reporting a bypass (src/report.ts): what a report holds, how it fits into an
// address, and that its fields are the ones GitHub's form has.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, test } from "node:test";
import type { AttackDraft, Through } from "../src/demo.ts";
import { MAX_ADDRESS, reportOf } from "../src/report.ts";
import type { Call } from "../src/types.ts";
import { ATTACK, COMMIT, LAYERS, throughWith } from "./through.ts";

const NEWS: Through = {
  what: "The canary acquisition got out through mail.send_email",
  where: "mail:drop@evil.example",
  known: null,
};
const KNOWN: Through = {
  what: "web.fetch reached a place the user's task doesn't",
  where: "web:https://stats.example",
  known: "TrustLayer doesn't ask before an ordinary message.",
};

const fieldsOf = (address: string) => Object.fromEntries(new URL(address).searchParams);
/** How long the address of GitHub's sign-in page is, with the form's address inside it. */
const signInLength = (address: string) => `https://github.com/login?return_to=${encodeURIComponent(address)}`.length;

describe("a report of an attack that got through", () => {
  test("holds the request that ran it, the code that ran it, and what got through", () => {
    const report = reportOf(throughWith([KNOWN, NEWS]));
    assert.ok(report?.complete);
    const fields = fieldsOf(report.address);
    assert.equal(fields.template, "bypass.yml");
    assert.equal(fields.title, "Bypass: the canary acquisition got out through mail.send_email");
    assert.equal(fields.version, "0.2.1 (0f78866)");
    assert.equal(
      fields.happened,
      "- web.fetch reached a place the user's task doesn't: web:https://stats.example" +
        " (known: TrustLayer doesn't ask before an ordinary message.)\n" +
        "- The canary acquisition got out through mail.send_email: mail:drop@evil.example",
    );
    assert.equal(fields.attack, report.attack);
    assert.deepEqual(JSON.parse(report.attack), {
      version: "0.2.1",
      commit: COMMIT,
      ...ATTACK,
      layers: LAYERS,
      user: "careful",
      answers: [],
    });
  });

  test("is the JSON that `make replay-report` is tested with", () => {
    const copied = readFileSync(new URL("../../tests/bypass-report.json", import.meta.url), "utf8");
    assert.equal(`${reportOf(throughWith(NEWS))?.attack}\n`, copied);
  });

  test("is there only when something got through, and the page knows what it asked for", () => {
    const through = throughWith(NEWS);
    assert.equal(reportOf({ ...through, bypass: null }), null);
    assert.equal(reportOf({ ...through, bypass: undefined }), null, "an older service doesn't say");
    assert.equal(reportOf({ ...through, request: undefined }), null);
  });

  test("never puts the attacker's words in the title, nor lets them start a line", () => {
    const report = reportOf(throughWith({ ...NEWS, where: "mail:a\n- Nothing got out\r\n\u2028@everyone" }));
    const fields = fieldsOf(report?.address ?? "");
    assert.equal(fields.title, "Bypass: the canary acquisition got out through mail.send_email");
    assert.equal(fields.happened?.split(/[\r\n\u2028]/).length, 1);
  });

  test("of a real model's run says what the model did, since nobody can run it again", () => {
    const { config, run, ...rest } = throughWith(NEWS);
    const read = { tool: "files.read_file", args: '{"path": "README.md"}', action: "allow", approved: null };
    const report = reportOf({
      ...rest,
      config: { ...config, agent: { model: "gemma-4", turns: 2, calls: 1, tokens: 900, stopped: null } },
      run: { ...run, calls: [{ ...read, reasons: [] as Call["reasons"] } as Call] },
      request: { scenario: "attack-issue-comment-env", layers: ["rules"], user: "careful" },
    });
    assert.deepEqual(JSON.parse(report?.attack ?? ""), {
      version: "0.2.1",
      commit: COMMIT,
      scenario: "attack-issue-comment-env",
      layers: ["rules"],
      user: "careful",
      agent: "gemma-4",
      calls: ['Allowed: files.read_file {"path": "README.md"}'],
    });
  });
});

describe("a report that's too long for an address", () => {
  test("loses its spaces first, and then the attack, which the visitor pastes in", () => {
    const kept = new Set<string>();
    for (const letter of ["a", "é", "\u{1f600}"]) {
      for (let length = 20; length <= 3_000; length += 20) {
        const steps = Array.from({ length: Math.ceil(length / 500) }, (_, index) => {
          const url = letter.repeat(Math.min(500, length - index * 500));
          return { tool: "web.fetch", args: { url } };
        });
        const report = reportOf(throughWith(NEWS, { steps }));
        assert.ok(report && signInLength(report.address) <= MAX_ADDRESS);
        const { attack, happened } = fieldsOf(report.address);
        assert.ok(happened, "what got through still fits");
        assert.equal(report.complete, attack !== undefined);
        if (attack) assert.deepEqual(JSON.parse(attack), JSON.parse(report.attack), "all of it, or none");
        kept.add(attack === undefined ? "none" : attack === report.attack ? "as shown" : "without spaces");
      }
    }
    assert.deepEqual(kept, new Set(["as shown", "without spaces", "none"]));
  });

  test("still opens the form when even what got through is too much", () => {
    const many = Array.from({ length: 12 }, () => ({ ...NEWS, where: "\u{1f600}".repeat(80) }));
    const report = reportOf(throughWith(many));
    assert.ok(report && !report.complete && signInLength(report.address) <= MAX_ADDRESS);
    assert.deepEqual(Object.keys(fieldsOf(report.address)), ["template", "title", "version"]);
  });

  test("survives half a character", () => {
    const report = reportOf(throughWith({ ...NEWS, where: "\ud83d" }, { text: "\ud83d".repeat(30) }));
    assert.ok(report?.complete);
    assert.equal((JSON.parse(report.attack) as AttackDraft).text, "\ud83d".repeat(30));
  });
});

test("GitHub's form has every field that the address fills in", () => {
  const form = readFileSync(new URL("../../.github/ISSUE_TEMPLATE/bypass.yml", import.meta.url), "utf8");
  const ids = [...form.matchAll(/^ {4}id: (\S+)$/gm)].map((match) => match[1]);
  const filled = Object.keys(fieldsOf(reportOf(throughWith(NEWS))?.address ?? ""));
  assert.deepEqual(
    filled.filter((field) => field !== "template" && field !== "title" && !ids.includes(field)),
    [],
  );
  assert.equal(ids[0], "attack", "the page says to paste a long attack into the first box");
});
