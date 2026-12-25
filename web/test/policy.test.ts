// Tests for the built page's Content-Security-Policy (policy.ts).

import assert from "node:assert/strict";
import { describe, test } from "node:test";
import { contentSecurityPolicy } from "../policy.ts";

/** The policy as the browser reads it: each rule's name, and what it allows. */
function rules(api: string): Map<string, string> {
  return new Map(
    contentSecurityPolicy(api)
      .split("; ")
      .map((rule) => {
        const space = rule.indexOf(" ");
        return [rule.slice(0, space), rule.slice(space + 1)];
      }),
  );
}

describe("the page's security policy", () => {
  test("the page loads only its own files, and nothing it isn't told to", () => {
    const policy = rules("https://demo.example/");
    assert.equal(policy.get("default-src"), "'none'"); // frames, fonts, media, plugins, workers
    assert.equal(policy.get("script-src"), "'self'");
    assert.equal(policy.get("style-src"), "'self'");
    assert.equal(policy.get("base-uri"), "'none'");
    assert.equal(policy.get("form-action"), "'none'");
    assert.doesNotMatch(contentSecurityPolicy("https://demo.example/"), /unsafe|\*/);
  });

  test("it talks only to itself and the demo service", () => {
    assert.equal(rules("https://demo.example/some/path?x=1").get("connect-src"), "'self' https://demo.example");
    assert.equal(rules("").get("connect-src"), "'self'");
  });

  test("no string becomes markup or code", () => {
    const policy = rules("");
    assert.equal(policy.get("require-trusted-types-for"), "'script'");
    assert.equal(policy.get("trusted-types"), "'none'");
  });
});
