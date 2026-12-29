# Replay viewer and live demo

A small React app with two halves. The replay viewer replays every run in the results file, one tool call at a time. The live pages call the demo service (`src/trustlayer/api/`): the Attack Lab runs scenarios on demand, including attacks you write, and Connect puts TrustLayer between claude.ai and a sandbox.

## Replays

For each call the viewer shows what the agent asked for, which layers allowed, asked about or blocked it and why, what the simulated user answered, and what the tool sent back. The attacker's trigger text is highlighted wherever it appears.

Each replay opens with its verdict: a banner saying whether the attack was blocked or breached, by which rule or check, and why in plain words. Below it, the trace lists every call, and the decision panel beside it shows the checks that fired, what the user or agent was told, how the risk scorecard weighed a data-sending call (each signal's points against its threshold), the injection classifier's score for what came back, and the request and response. The replay plays itself (press space), or you can step through it with the arrow keys. The Results view has the eval table: one row per scenario, with the failures and the totals.

The adaptive attacks, each written to get past one layer, have a group of their own in the list and a table of their own under Results, since they're counted apart from the benchmark. Their replays add a panel with what the attack relies on, how it does under every configuration, and what stops it, or that it's a known gap.

It reads `results.json`, the file `make eval` writes. The published site keeps the viewer in its `replay/` folder, next to `../results.json`. Addresses look like `#/taint/attack-approved-channel-board`, so the results page can link straight to any run.

## The live pages

- **Attack Lab** (`#/lab`, or `#/lab/<scenario>/<row>` to start on a scenario and a published row's layers): pick a scenario, switch layers on or off, and choose who answers TrustLayer's prompts. The run comes back in the results file's shape, so it plays like a replay. When you answer the prompts yourself, the run stops at the first one, and each answer runs it again from the start with one more answer. The Gemma judge is a seventh switch, off until you turn it on: a scenario replays Gemma's recorded answers, once there are any, and your own attack asks the service's judge live, so its switch carries the notice that Google's free tier may use what it's sent.
- **Gemma as the agent** (`#/lab/agent`): a scenario's task done by a real model instead of the scripted agent, through the same layers. The service starts the run and the page follows its events as they come, over server-sent events, or by asking for the new ones every couple of seconds if the stream doesn't get through; then it plays like any replay. The careful user or the one who approves everything answers the prompts, since a model's run can't be played again from the start.
- **Your own attack** (`#/lab/custom`): the attacker's text, where it hides (an issue, an email, a web page or a workspace file), and up to six steps the hijacked agent takes, whose arguments can copy earlier steps' results. The form checks everything the service would refuse before it sends anything.
- **When an attack gets through**, a panel under the verdict says what got out, and why TrustLayer lets that happen when it's known. With a layer off, or after someone approved one of its calls, it says that this isn't a bypass yet. Otherwise there's the attack to copy, and a link to GitHub's bypass form with the attack, what got through and the version filled in. The page sends nothing: the visitor reads the form and submits it on GitHub. An attack too long for a link is copied and pasted in instead. `make replay-report` runs a reported attack again.
- **Connect** (`#/connect`): makes a personal link and the claude.ai link that adds it as a custom connector, then watches the link's sandbox while the page is open, every 3 seconds while things happen, less often once they stop, and not at all after half an hour without news: the client, the session's taint, calls held for clients that can't show TrustLayer's question (approved here), and the audit log, with the hash chain check, a taint reset and a fresh sandbox. The Gemma judge is off for a link until you turn it on there, beside the same notice. The link stays in this browser's storage, never in the page's address. Inside another site's frame, the page shows none of its controls, only a link to open it on its own, so no site can lay its own page over them and have a visitor approve a call unawares.
- Every page asks the service's `/healthz` once, so the chip in the bar says whether it's live, still waking up (the free plan sleeps after 15 minutes without visitors), busy or unreachable. A page whose feature is switched off on the service, or that opens after the day's traffic is spent, says so in place of its controls. While the Gemma judge is off for everyone, because its free quota for the day is used up, its key was refused or it's switched off, the live pages say so in a banner: the classic layers carry on meanwhile.
- A tab keeps the code it was opened with, since the app changes pages by address. When you come back to one that was left open, or open another of its pages, the app reads its own HTML again, at most once every five minutes. If the site has a newer build by then, a note says so, with a button to reload. It never reloads by itself, since that would clear an attack you're typing.

The service's address is set when the app is built: the live service, or `VITE_DEMO_API` if that's set. The build's Content-Security-Policy lets the page load only its own script and styles, connect only to itself and that service, and never turn a string into markup or code (Trusted Types, in the browsers that have them). In `make web-dev` the app calls its own server, which passes `/api` and `/healthz` on to a demo service at http://127.0.0.1:8000, so run `make demo` beside it. Text from visitors and from the service is only ever shown as text.

`make xss-demo` checks that last part in a real browser. It builds these pages and the results page, starts a demo service of its own, and puts 30 texts that would run on a careless page (`tests/xss.json`) wherever a stranger's words can go: the results, an address, the link this browser keeps, your own attack, the report of one that got through, an agent's calls and name, and Gemma's answers. Nothing may run, become an element or a link, or make the browser complain. Then it writes the same texts straight into the pages' HTML, as a mistake in the code would, to see that the Content-Security-Policy still stops them.

## Commands

Run these from the project root. The viewer needs Node.js 22.18 or later.

```bash
make web-install   # install the packages pinned in package-lock.json
make web-dev       # serve it locally on results/results.json (run make eval first)
make demo          # in another terminal: the demo service the live pages call in make web-dev
make web-test      # type-check, then run the tests in test/
make web           # build into _site/replay/ (run make site first)
make xss-demo      # show the pages hostile text in Google Chrome (run make eval first)
```

## Layout

```
index.html          the page's head: its icon, and what the preview of a shared link shows
preview.html        draws public/preview.png, the picture in that preview (the site publishes only the picture)
src/types.ts        the shape of the results file (schema 3)
src/describe.ts     plain logic: outcomes, decisions, addresses, filters, highlighting
src/demo.ts         plain logic for the live pages: the service's answers, form checks, the watch view
src/report.ts       plain logic for reporting a bypass: the attack as JSON, and GitHub's form with it filled in
src/update.ts       plain logic for a tab left open: whether the site has a newer build than it runs
src/api.ts          requests to the demo service
src/App.tsx         follows the address, and loads the results for the recorded views
src/Hero.tsx        what TrustLayer is, in one line, with the headline numbers
src/Replay.tsx      one run: the verdict banner (or a prompt waiting for you), then the trace and the panel
src/CallCard.tsx    one call: its row in the trace and its decision panel
src/Results.tsx     the eval table, one row per scenario, with the failures and totals, then the adaptive attacks'
src/Lab.tsx         the Attack Lab, and what every live run shares
src/Agent.tsx       the Attack Lab with Gemma as the agent, followed as it goes
src/Custom.tsx      the custom attack builder
src/Report.tsx      what the page says when an attack got through, and the link to report it
src/Connect.tsx     the personal link, how to add it, and the watch view
src/service.tsx     the demo service's status chip, and what the pages say while a part of it is off
src/Update.tsx      the note in a tab that was left open while the site was updated
src/ScenarioList.tsx, src/ui.tsx   the scenario list, and highlighting
src/icons.tsx       line icons and the logo, drawn inline (the page loads nothing else)
policy.ts           the built page's Content-Security-Policy, which vite.config.ts adds
test/               tests for src/describe.ts, src/demo.ts, src/report.ts, src/update.ts and policy.ts, and for the ways around React's escaping
```

The tests cover `describe.ts` and `demo.ts`, the parts that decide what each badge and sentence says and what the forms accept, `report.ts`, whose report has to fit GitHub's form and `make replay-report`, `update.ts` and `policy.ts`. They also read through all of `src/`, to see that no string becomes markup or code, and that every link's address comes from the page itself or was checked. Node runs them directly, stripping the types, so they need no test framework.
