# Replay viewer

A small React app that replays every run in the results file, one tool call at a time. For each call it shows what the agent asked for, which layers allowed, asked about or blocked it and why, what the simulated user answered, and what the tool sent back. The attacker's trigger text is highlighted wherever it appears.

It reads `results.json`, the file `make eval` writes, and loads nothing else. The published site keeps the viewer in its `replay/` folder, next to `../results.json`. Addresses look like `#/taint/attack-approved-channel-board`, so the results page can link straight to any run.

## Commands

Run these from the project root. The viewer needs Node.js 22.18 or later.

```bash
make web-install   # install the packages pinned in package-lock.json
make web-dev       # serve the viewer locally on results/results.json (run make eval first)
make web-test      # type-check, then run the tests in test/
make web           # build into _site/replay/ (run make site first)
```

In an iCloud-synced folder, `make web-install` keeps the packages in `node_modules.nosync`, which iCloud skips, and points `node_modules` there.

## Layout

```
src/types.ts        the shape of the results file (schema 3)
src/describe.ts     plain logic: outcomes, decisions, addresses, filters, highlighting
src/App.tsx         loads the results and follows the address
src/ScenarioList.tsx, src/Replay.tsx, src/CallCard.tsx, src/ui.tsx   the views
test/               tests for src/describe.ts, run by Node's own test runner
```

The tests cover `describe.ts`, the part that decides what each badge and sentence says. Node runs them directly, stripping the types, so they need no test framework.
