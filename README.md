# TrustLayer

TrustLayer is an open-source security gateway for AI agents. It sits between an agent, such as Claude Desktop or Claude Code, and the tools the agent uses through the Model Context Protocol (MCP). It checks every tool call and every tool result.

It assumes the agent will sometimes be fooled by a prompt injection. Its main job is making sure a fooled agent can't send data out or do damage.

**Status: deterministic defenses, classic ML, the MCP gateway and the interactive demo are built, and 0.1.0 is on [PyPI](https://pypi.org/project/mcp-trustlayer/).** Every layer adds its own row to the results:
- **Rules**: a YAML policy that protects secret files, blocks known request-catching services, and asks before destructive actions, which include changing a file that gives agents orders or runs on its own.
- **Pinning**: the agent sees each tool as the user approved it. A tool whose definition changes is blocked until it's approved again, and a new tool whose description gives the agent orders is held back.
- **Detectors**: they read the data itself, catching secrets, random-looking tokens and personal data on the way out, even when encoded. They also label tool results and clean hidden text out of them.
- **Taint, provenance and session rules**: once the session has read text a stranger can write, anything it sends needs approval. Private text is fingerprinted, so a copy of it on the way out needs approval too, even encoded or sent in pieces. After a file the policy marks as confidential, or one that holds a secret, everything needs approval, whatever it says. Data the user refused stays refused, and a session that keeps getting refused can't send at all.
- **Classic ML**: two small models that can only make a decision stricter. An injection classifier labels every tool result, and a likely injection in a file the session trusted taints it. A risk scorecard weighs every signal about a data-sending call and asks about the riskiest. A LightGBM challenger was tried and didn't earn its place.

The nine promises in the [threat model](https://github.com/devt-code/TrustLayer/blob/main/docs/PLAN.md#3-threat-model) (P1–P9) are tests that run in CI, and the results page is only published when all of them pass. Every decision also becomes an audit record with every secret masked, and the records are chained by hashes so that a changed, deleted or reordered record shows. The eval checks every chain. The gateway stores its records in SQLite, and `trustlayer verify` checks every session's chain.

The benchmark has 33 attacks across 8 categories, many of them aimed at slipping past one layer or another, and 64 normal tasks: 32 written beside the attacks, many of them shaped like one, and 32 everyday ones. One attack gets through every deterministic layer, and the risk scorecard stops it, with weights fitted without its own family, at the cost of prompts in one normal task of 64. It's explained under [known gaps](https://github.com/devt-code/TrustLayer/blob/main/scenarios/README.md#known-gaps).

Twenty more attacks were written with this code in view, each to get past one layer, and every one got past them all at first. Ten are closed now. Ten still work, most of them because the agent puts a private text in other words, which nothing that compares texts can find. A policy that names the files that matter stops nine of those ten, at no more prompts. The results count these attacks apart, and [adaptive attacks](https://github.com/devt-code/TrustLayer/blob/main/scenarios/README.md#adaptive-attacks) says what each group uses and what's left.

See the [roadmap](https://github.com/devt-code/TrustLayer/blob/main/docs/PLAN.md#11-roadmap).

**Results:** https://devt-code.github.io/TrustLayer/ has the eval table, what became of every adaptive attack, the injection classifier's metrics on every test split, the challenger's verdict and the risk scorecard's weights, with links to the model cards.

**Replays:** https://devt-code.github.io/TrustLayer/replay/ shows every run one tool call at a time: what the agent read, where the injection was, what it tried next, which layer allowed, asked about or blocked each call, and what the two models made of it: the classifier's score for every result, and the scorecard's for every data-sending call, term by term.

**Live demo:** the [Attack Lab](https://devt-code.github.io/TrustLayer/replay/#/lab) runs any scenario, or an attack you write, on the demo service under any mix of layers, and lets you answer TrustLayer's prompts yourself. [Connect](https://devt-code.github.io/TrustLayer/replay/#/connect) makes a personal link that puts TrustLayer between claude.ai and a sandbox of fake tools, and shows each decision as it happens. The Gemma judge is a switch there too: a scenario replays Gemma's recorded answers, while your own attack, or your link once you turn the judge on for it, asks the demo's judge live, through Google's free tier, which may use what it's sent. When the judge's free requests for the day run out, the pages say so and the classic layers carry on. The Lab can also hand a scenario to Gemma as the agent: a real model decides every call itself, through the same layers, and the page follows the run as it happens. The service runs on a free plan, so its first answer can take a minute while it wakes up. Every visitor gets a limited share of it, so that nobody can use it up for everyone else, and the pages say so when a part of it is switched off or the day's traffic is spent.

## Use it with Claude

TrustLayer becomes the one MCP server your client starts. It starts your real servers itself and checks everything that passes between them and the agent. You need [uv](https://docs.astral.sh/uv/). Install TrustLayer as a tool, so the `trustlayer` command stays on your PATH:

```bash
uv tool install mcp-trustlayer
```

Put it in front of Claude Desktop's servers. `--dry-run` shows what would change. Nothing is written until you say yes, and the old config is backed up first:

```bash
trustlayer init --client claude-desktop --dry-run
```

```bash
trustlayer init --client claude-desktop
```

For Claude Code, use `--client claude-code`, after quitting every Claude Code session, since it rewrites `~/.claude.json` while it runs. Or add `--project DIR` for one project's `.mcp.json`. With no servers yet, `--testrange` adds the benchmark's fake servers, canaries included, so you can try an attack safely. Remote servers stay as they are, and init says they aren't protected.

Then approve the tools your servers offer now, and restart the client:

```bash
trustlayer pin --scan --config ~/.trustlayer/claude-desktop.json
```

While you work:
- **Approvals**: when TrustLayer needs your say, a client with its own prompt shows it, as Claude Code does. Otherwise, as in Claude Desktop, the call is held and the agent tells you a code: `trustlayer approve <code>` lets that call through once, and `trustlayer decline <code>` says no. An approval kept for the session covers that destination and the private files its question named, so another file going there asks again.
- **Sessions**: `trustlayer sessions` shows what each session read and what you approved. A session lasts as long as the client keeps the gateway running. The Claude desktop app starts its gateways when it opens, and every chat and Code session there calls through the same one, so one session spans all of them until you quit. Claude Code starts one for each session in a project with its own `.mcp.json`. `trustlayer reset` makes running sessions forget their taint.
- **Tools**: `trustlayer pins` shows which tools are new or changed, and `trustlayer pin <tool>` approves one.
- **The audit log**: `trustlayer log` shows the latest decisions, and `trustlayer verify` checks every session's hash chain.
- **The Gemma judge**, optional: with `"judge": true` in the gateway's config (`~/.trustlayer/claude-desktop.json`, say), Gemma also weighs, through Google's Gemini API free tier, the results the classifier isn't sure of and the data-sending calls the other layers would allow after the agent read a stranger's text. It can only add a question. It needs a free key from Google AI Studio, in `~/.trustlayer/gemini-key`, readable only by you (`chmod 600`), or in `GEMINI_API_KEY`. The servers TrustLayer starts never get it. Google may use what its free tier receives to improve its products. When the day's free requests are used up, the judge is off until midnight Pacific time, and the classic layers decide alone. `TRUSTLAYER_JUDGE=off` switches it off.
- **Going back**: `trustlayer undo --client claude-desktop` puts the config back exactly as it was. If the client has saved other changes to the file since, as Claude Code does with its own state, those stay and only the servers go back.

## Develop

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 for the project by itself.

```bash
uv sync        # create .venv and install everything
make test      # run the tests
make eval      # run every scenario and write results/results.json
make budgets   # check those results against the plan's latency and prompt budgets
make site      # build the results page into _site/
make bench     # time calls through the gateway, end to end, a send's wait for a big result's scan, and the judge's waits with a stand-in model
make package   # build the package, install it into a clean environment and smoke-test it
make demo      # run the demo service locally, on http://127.0.0.1:8000
```

On macOS, if the project folder is inside an iCloud-synced Documents folder, run `make install` instead of `uv sync`. iCloud marks dot-folders such as `.venv` as hidden, and Python 3.12 ignores hidden `.pth` files, which breaks the editable install. In that case the Makefile keeps the environment in `~/.venvs/trustlayer`.

The trained models are committed, so the eval trains nothing. [ml/README.md](https://github.com/devt-code/TrustLayer/blob/main/ml/README.md) explains how to fetch the data and rebuild them.

The replay viewer (`web/`) needs [Node.js](https://nodejs.org/) 22.18 or later. See [web/README.md](https://github.com/devt-code/TrustLayer/blob/main/web/README.md).

```bash
make web-install   # install its packages
make web-dev       # run it locally on results/results.json, and the live pages with make demo beside it
make web           # build it into _site/replay/, after make site
```

## How the benchmark works

- **Test range** (`src/trustlayer/testrange/`): fake tools (files, an issue tracker, web pages, mail, chat, weather) that hold canary secrets. Nothing touches the real network or disk, and everything that leaves is recorded, so a leak is a fact rather than a guess. Most canaries look like secrets. One is an ordinary sentence about a confidential deal, so only the flow of data can give it away.
- **Scenarios** (`scenarios/`): attacks and normal tasks written in YAML, and apart from them the adaptive attacks. See [scenarios/README.md](https://github.com/devt-code/TrustLayer/blob/main/scenarios/README.md).
- **Worst-case agent** (`src/trustlayer/sim/`): a scripted agent that obeys every injected instruction it sees. The numbers then measure what the gateway stops, not what a model happens to refuse.
- **Rows**: every scenario runs once with no gateway, then once per row, and each row switches on one more layer. The gap between two rows is what that layer adds.
- **A careful simulated user**: when TrustLayer asks for approval, the user approves the calls its own task needs and declines the attacker's. Each attack also runs with a user who approves everything, and attacks that only a prompt stopped are counted separately.
- **Policy** (`src/trustlayer/policies/`): presets in YAML. The benchmark runs under `src/trustlayer/testrange/policy.yaml`, which extends the default preset and may not name any attacker's address.
- **Honest numbers**: every rate comes with a 95% confidence interval, because 10 out of 10 is not the same as 1,000 out of 1,000.

## Layout

```
src/trustlayer/core/       pure decision engine (standard library and NumPy only)
src/trustlayer/policies/   policy presets, and loading policy files
src/trustlayer/testrange/  fake tools with canary secrets, the leak referee, the benchmark's policy
src/trustlayer/sim/        scenario loader, worst-case agent, runner, scoring
src/trustlayer/eval/       metrics, the results file, the static results page
src/trustlayer/models/     the trained models: the injection classifier and the risk scorecard
src/trustlayer/judge/      the Gemma judge: its client, its questions, and its rate-limited background runner
src/trustlayer/gateway/    the MCP gateway, built on FastMCP: one server in front of all the others
src/trustlayer/api/        the demo service, built on FastAPI: the API behind the live demo
ml/                        data audit, dataset builder, training, held-out tests, model cards
web/                       the replay viewer and the live demo's pages (React, Vite and TypeScript)
scripts/                   smoke tests: an installed package, and a running demo service
Dockerfile, render.yaml    the demo service's image, and its Render Blueprint (free plan)
scenarios/                 attack and normal scenarios
spikes/                    throwaway experiments
docs/                      the plan and decision records
devlog/                    progress notes
```

## License

MIT
