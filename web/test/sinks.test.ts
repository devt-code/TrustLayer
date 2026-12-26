// Keeps strangers' words from becoming markup, code or an address. React escapes every text
// it's given, so these tests go through the code for the few ways around it, and through the
// checks on what a link may point to. `make xss-demo` shows the same texts to a real browser.

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { describe, test } from "node:test";
import { isConnectorUrl, isInstallLink, storedLink } from "../src/demo.ts";
import { labRoute, parseRoute, resultsRoute, routeFor } from "../src/describe.ts";
import { LIMITS_URL, REPO_URL, SECURITY_URL, reportOf } from "../src/report.ts";
import { throughWith } from "./through.ts";

const SOURCE = new URL("../src/", import.meta.url);
const FILES = readdirSync(SOURCE)
  .filter((name) => /\.tsx?$/.test(name))
  .map((name) => ({ name, code: readFileSync(new URL(name, SOURCE), "utf8") }));
const TEXTS = (
  JSON.parse(readFileSync(new URL("../../tests/xss.json", import.meta.url), "utf8")) as { text: string }[]
).map(({ text }) => text);

/** Every match of a pattern in the code, as "file: match", or "file: group" when it has one. */
function found(pattern: RegExp): string[] {
  return FILES.flatMap(({ name, code }) =>
    [...code.matchAll(pattern)].map((match) => `${name}: ${match[1] ?? match[0]}`),
  );
}

describe("nothing in the code gets around React's escaping", () => {
  test("no string becomes markup or code", () => {
    assert.ok(FILES.length > 15 && TEXTS.length === 30, "there's something to check");
    assert.deepEqual(found(/dangerouslySetInnerHTML|(inner|outer)HTML|insertAdjacentHTML|srcdoc|setHTML/gi), []);
    assert.deepEqual(found(/document\.write|createContextualFragment|DOMParser|createElement/g), []);
    assert.deepEqual(found(/\b(?:eval|Function)\(|set(?:Timeout|Interval)\(\s*["'`]|javascript:/g), []);
    // Fields spread over an element could include any of these: only the page's own are.
    assert.deepEqual(new Set(found(/\{\.\.\.(.+?)\}/g)), new Set(["App.tsx: shell"]));
  });

  test("every address on a page comes from the page itself, or was checked", () => {
    const written = found(/href=\{(.+?)\}/g).map((where) => where.replace(/^\S+ /, ""));
    const known = new Set([
      ...["CUSTOM_ROUTE", "AGENT_ROUTE", "CONNECT_ROUTE", "window.location.href"],
      ...["REPO_URL", "SECURITY_URL", "LIMITS_URL"], // written in report.ts
      "live", // where a recorded run runs live: labRoute's
      "link.install", // isInstallLink
      "report.address", // GitHub's form: see the last test here
    ]);
    const others = written.filter((one) => !known.has(one) && !/^(routeFor|labRoute|resultsRoute)\(/.test(one));
    assert.deepEqual(others, []);
    assert.deepEqual(found(/\b(?:src|action|formAction|poster|data|xlinkHref|style)=[{"]/g), []);
    // Nor does the code go anywhere on its own.
    assert.deepEqual(found(/location(?:\.href)?\s*=[^=]|location\.(?:assign|replace)|window\.open/g), []);
  });
});

describe("hostile texts in the places the pages keep addresses", () => {
  const token = "ab2c".repeat(12);
  const link = {
    name: "TrustLayer demo",
    link: "0a1b2c3d",
    token,
    url: `https://demo.example/c/${token}/mcp`,
    install: "https://claude.ai/customize/connectors?modal=add-custom-connector",
    expires: "2027-01-01T00:00:00Z",
  };
  const now = Date.parse("2026-12-31T00:00:00Z");

  test("a route made from one stays a route on this page, and reads back as it was", () => {
    for (const text of TEXTS) {
      for (const address of [routeFor(text, text, true), labRoute(text, text), resultsRoute(text)]) {
        assert.match(address, /^#\/[\w%!~*'()./-]+$/);
      }
      assert.deepEqual(parseRoute(routeFor(text, text)), { view: "replay", row: text, scenario: text });
      assert.deepEqual(parseRoute(resultsRoute(text)), { view: "results", row: text });
    }
  });

  test("a report of one is still an address of GitHub's form, with the text inside a field", () => {
    assert.ok([SECURITY_URL, LIMITS_URL].every((address) => address.startsWith(`${REPO_URL}/`)));
    for (const text of TEXTS) {
      const report = reportOf(throughWith({ what: text, where: text, known: text }, { text, carrier: text }));
      assert.ok(report);
      const address = new URL(report.address);
      assert.equal(address.origin + address.pathname, "https://github.com/devt-code/TrustLayer/issues/new");
      assert.match(address.search, /^\?template=bypass\.yml&[\w%+*.=&-]+$/);
      assert.deepEqual([...address.searchParams.keys()], ["template", "title", "version", "happened", "attack"]);
      assert.equal(address.hash, "");
      assert.equal((JSON.parse(address.searchParams.get("attack") ?? "") as { text: string }).text, text);
    }
  });

  test("none is an address to connect to, and a kept link that holds one isn't used", () => {
    assert.deepEqual(storedLink(JSON.stringify(link), now), link, "nothing has changed this one");
    for (const text of [...TEXTS, `javascript:xss()//claude.ai/`, `data:text/html,/c/${token}/mcp`]) {
      assert.equal(isInstallLink(text), false);
      assert.equal(isConnectorUrl(text, token), false);
      assert.equal(storedLink(text, now), null);
      for (const field of ["token", "url", "install", "expires"]) {
        assert.equal(storedLink(JSON.stringify({ ...link, [field]: text }), now), null, `${field}: ${text}`);
      }
      const agreeing = { ...link, token: text, url: `https://demo.example/c/${text}/mcp` };
      assert.equal(storedLink(JSON.stringify(agreeing), now), null, `token and url: ${text}`);
    }
  });
});
