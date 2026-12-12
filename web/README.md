# Replay viewer

A small React app that replays every run in the results file, one tool call at a time. For each call it shows what the agent asked for, which layers allowed, asked about or blocked it and why, what the simulated user answered, and what the tool sent back. The attacker's trigger text is highlighted wherever it appears.

Each replay opens with its verdict: a banner saying whether the attack was blocked or breached, by which rule or check, and why in plain words. Below it, the trace lists every call, and the decision panel beside it shows the checks that fired, what the user or agent was told, how the risk scorecard weighed a data-sending call (each signal's points against its threshold), the injection classifier's score for what came back, and the request and response. The replay plays itself (press space), or you can step through it with the arrow keys. The Results view has the eval table: one row per scenario, with the failures and the totals.

It reads `results.json`, the file `make eval` writes, and loads nothing else. The published site keeps the viewer in its `replay/` folder, next to `../results.json`. Addresses look like `#/taint/attack-approved-channel-board`, so the results page can link straight to any run.

## Commands

Run these from the project root. The viewer needs Node.js 22.18 or later.

```bash
make web-install   # install the packages pinned in package-lock.json
make web-dev       # serve the viewer locally on results/results.json (run make eval first)
make web-test      # type-check, then run the tests in test/
make web           # build into _site/replay/ (run make site first)
```

## Layout

```
src/types.ts        the shape of the results file (schema 3)
src/describe.ts     plain logic: outcomes, decisions, addresses, filters, highlighting
src/App.tsx         loads the results and follows the address
src/Hero.tsx        what TrustLayer is, in one line, with the headline numbers
src/Replay.tsx      one run: the verdict banner, then the trace and the decision panel
src/CallCard.tsx    one call: its row in the trace and its decision panel
src/Results.tsx     the eval table, one row per scenario, with the failures and totals
src/ScenarioList.tsx, src/ui.tsx   the scenario list, and highlighting
src/icons.tsx       line icons and the logo, drawn inline (the page loads nothing else)
test/               tests for src/describe.ts, run by Node's own test runner
```

The tests cover `describe.ts`, the part that decides what each badge and sentence says. Node runs them directly, stripping the types, so they need no test framework.
