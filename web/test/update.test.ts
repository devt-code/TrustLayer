// Tests for noticing that the site has a newer build than the tab runs (src/update.ts).

import assert from "node:assert/strict";
import { describe, test } from "node:test";
import { isOutdated } from "../src/update.ts";

/** The part of a built page's HTML that names its files, as Vite writes it. */
const pageWith = (script: string, styles: string, more = "") => `<!doctype html>
<html lang="en">
  <head>
    <link rel="icon" href="data:," />
    <title>TrustLayer replay</title>
    <script type="module" crossorigin src="./assets/${script}"></script>${more}
    <link rel="stylesheet" crossorigin href="./assets/${styles}">
  </head>
  <body><div id="root"></div></body>
</html>`;

const SCRIPT = "index-D62w97YV.js";
const STYLES = "index-B6dld7dh.css";
const LOADED = `data:,\n./assets/${SCRIPT}\n./assets/${STYLES}`;

describe("a tab that was left open", () => {
  test("is outdated once the site serves another script or another style sheet", () => {
    assert.equal(isOutdated(LOADED, pageWith("index-CESRj4Tt.js", "index-Low2hhZz.css")), true);
    assert.equal(isOutdated(LOADED, pageWith("index-D62w97Y-.js", STYLES)), true, "one character apart");
    assert.equal(isOutdated(LOADED, pageWith(SCRIPT, "index-Low2hhZz.css")), true, "only the styles changed");
    const more = `\n    <link rel="modulepreload" crossorigin href="./assets/chunk-Q1w2E3r4.js">`;
    assert.equal(isOutdated(LOADED, pageWith(SCRIPT, STYLES, more)), true, "a script more");
  });

  test("isn't while the site serves the files it runs, whatever else changed around them", () => {
    const page = pageWith(SCRIPT, STYLES);
    assert.equal(isOutdated(LOADED, page), false);
    assert.equal(isOutdated(LOADED, page.replace("TrustLayer replay", "Another title")), false);
    assert.equal(isOutdated(`${LOADED}\n./assets/loaded-later-Zz9_-aB1.js`, page), false);
    assert.equal(isOutdated(LOADED.replaceAll("./", "https://devt-code.github.io/TrustLayer/replay/"), page), false);
  });

  test("isn't when the answer isn't this page, nor on the development server", () => {
    for (const other of ["", "<h1>404: File not found</h1>", `<script src="/login.js"></script>`]) {
      assert.equal(isOutdated(LOADED, other), false, other);
    }
    assert.equal(isOutdated("/src/main.tsx", pageWith(SCRIPT, STYLES)), false);
  });
});
