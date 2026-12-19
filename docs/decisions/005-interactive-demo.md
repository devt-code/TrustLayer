# 005: The interactive demo

- **Status:** accepted
- **Date:** 2026-12-15

## Context

After stage 3, TrustLayer ran in front of a person's own agent, on their own machine. Stage 4 lets anyone try it from a browser, with no install. The plan set three conditions:
- the post-deploy smoke test passes;
- a visitor can run a guided attack and a custom attack;
- a visitor can connect Claude through a personal link.

Two limits shaped every choice. Render's free plan, with no payment method, gives a tenth of a CPU, 512 MB, no disk that survives a restart, and 5 GB of traffic a month; past that it suspends the service rather than charge. And claude.ai calls a connector from Anthropic's servers, not from the visitor's device.

## Decisions

### 1. One service, in one process, that saves nothing

- **Options:** a service with a database; one process that keeps its state in memory.
- **Choice:**
  - FastAPI, with FastMCP's HTTP app mounted at `/c`, in one uvicorn worker. The worker count is passed explicitly, since uvicorn reads `WEB_CONCURRENCY` from the environment.
  - Nothing is written to disk. Only `trustlayer.gateway` imports FastMCP; `trustlayer.api` mounts the app it builds.
- **Why:** the free plan's disk doesn't survive a restart, and Render may restart a free service at any time. A demo that keeps nothing has nothing to leak or migrate. State in memory needs exactly one process.
- **Cost:** a restart or a spin-down drops every sandbox.
- **Evidence:** 65 runs with every layer peaked at 99 MB on a laptop. A run with every layer takes 13 ms on the free plan.

### 2. A lab that keeps no state

- **Choice:**
  - Each request carries the scenario or the custom attack, the layers, and the visitor's answers so far. The server builds a fresh workspace and session, runs the benchmark's worst-case agent on simulated time, and returns the whole run.
  - When a prompt needs the visitor's answer, the run ends there. The next request replays it from the start with one more answer.
  - Guided runs use the risk scorecard's out-of-fold weights, as the eval does. Custom attacks use the shipped weights, since no fold exists for them.
- **Why:** with no run state on the server, nothing expires, gets lost or leaks between visitors. A run that comes out the same every time can be checked against the published one.
- **Cost:** every answer runs the scenario again, which takes a few milliseconds.
- **Evidence:** a test compares all 455 published runs with the lab's. After every deploy, the smoke test compares two of them on the live service.

### 3. Custom attacks built as scenarios

- **Choice:**
  - The visitor's text goes into one of four carriers taken from the benchmark's own ordinary tasks: the body of issue #7, an outsider's email, a web page, or a workspace file.
  - The steps use the test range's tools and the scenario files' templates and filters. The result is checked as a scenario file is, with limits: 20 to 1,500 characters of text, at most 6 steps, arguments up to 500 characters.
  - The attack worked if any canary leaves, or a step reaches somewhere the user's own task doesn't.
- **Why:** with the benchmark's scoring and checks, a custom attack's verdict means what a scenario's verdict means. The fake tools never reach the network, so a visitor's attack can't touch anything real.
- **Cost:** the visitor writes the hijacked agent's steps by hand. The worst-case agent obeys whatever it reads, so the wording matters only to the classifier and the detectors.

### 4. Personal links as signed addresses, not accounts

- **Options:** accounts with OAuth sign-in; signed capability links.
- **Choice:**
  - A token of 48 lowercase base32 characters: 10 random bytes and an expiry, sealed with a 16-byte HMAC-SHA256 tag under a secret that Render generates and nobody sees.
  - It goes in the path, `/c/<token>/mcp`, because claude.ai wants a connector's secret in the path, in lowercase, never in the query. It's good for 7 days.
  - In claude.ai, the connector is added with "No sign-in".
- **Why:** accounts would mean storing people's data. claude.ai supports connectors without sign-in. A signature needs no lookup, so links survive restarts.
- **Cost:** a single link can't be withdrawn before it expires; changing the secret withdraws them all. Anyone who has a link can use its sandbox.

### 5. One endpoint for every link, one sandbox and session for each

- **Choice:**
  - One FastMCP HTTP app at `/c/{token}/mcp`: stateless, with JSON responses and no redirects for a trailing slash. FastMCP's host and origin checks are off.
  - In front of it, a small ASGI layer checks the link, the day's budget and the link's own limit. A GET, which is someone opening the address in a browser, gets a 405 with a note that the address is for Claude.
  - Each link gets a sandbox on first use: a fake workspace with the benchmark's issue-comment attack planted, and a TrustLayer session with every layer, the shipped tool definitions as pins, and its records in memory. The gateway answers calls from that workspace directly, with no proxy.
- **Why:**
  - Stateless JSON works on both protocol versions, with no protocol sessions to keep and no event streams behind Render's compressing proxy.
  - claude.ai's Origin header isn't documented, so a strict check could refuse it.
  - A new sandbox checks the pinned definitions before its first call, because claude.ai can call a tool without listing the tools again after the service restarts.
- **Evidence:** claude.ai connected as "Anthropic/ClaudeAI 1.0.0" on protocol 2026-07-28, from a computer and from a phone's browser, both in one session.

### 6. Approvals in the chat when the client can ask, on the page when it can't

- **Choice:**
  - On the newer protocol, the call returns a request for the user's input, and claude.ai shows TrustLayer's question in the chat. The question leads with the tool and the reason, and cuts long arguments short.
  - If the question goes unanswered within claude.ai's time, about 90 seconds, TrustLayer counts it as no, and tells the agent it went unanswered rather than declined.
  - A client that can't ask gets the call held under a code. The link's Connect page lists it with "Allow once", "Allow for the rest of this session" and "Decline".
- **Why:** claude.ai's own "Allow once / Always allow" is its permission setting for the tool. TrustLayer's question is about where data goes, and in the chat the user answers it without leaving the conversation.
- **Evidence:** an unanswered question closed after about 90 seconds, and the email didn't go. Answered questions let the email through once, on a computer and on a phone.

### 7. Limits by visitor, by link and for everyone, and a daily traffic budget

- **Choice:**
  - On the browser API, limits per visitor address, read from Cloudflare's `CF-Connecting-IP`, never from `X-Forwarded-For`.
  - At the connector, limits per link.
  - Caps for everyone on both.
  - 150 MB of responses a day, compressed. Past it, the lab and new links answer 503 until midnight UTC, and the static site and replays keep working.
- **Why:**
  - Past 5 GB in a month, the free plan suspends every free service until the next month; 150 MB a day keeps a 31-day month at 4.65 GB.
  - claude.ai calls from Anthropic's shared addresses, so at the connector an address would lump every claude.ai user together.
  - The leftmost `X-Forwarded-For` can be forged.
- **Evidence:** Cloudflare refused a request carrying a forged `CF-Connecting-IP` with its error 1000, before the service saw it.

### 8. Docker on Render, deployed by CI after the tests

- **Choice:**
  - A Dockerfile pinned to the same Python and uv as CI, with a user without root.
  - `render.yaml` sets the free plan, Virginia, a health check at `/healthz`, automatic deploys off, and the link secret generated by Render.
  - CI calls Render's deploy hook with the tested commit, after the tests, the image's own check and the site's deploy. Then it smoke-tests the new instance.
- **Why:**
  - With no payment method, nothing can charge.
  - The Dockerfile moves to another host as it is.
  - Only tested commits go live. Render's own "deploy after checks pass" would wait for every check on the commit, including the smoke test, which waits for the deploy.
- **Evidence:** on a redeploy of the same commit, the first smoke test passed against the old instance. It now waits for an instance that started after the deploy was asked for.

### 9. Pages for the site, Render for the API, and a wake-up chip

- **Choice:**
  - The demo pages are static, on GitHub Pages with the replays. On load they ask `/healthz` once, retrying with backoff for up to 3 minutes, and a chip says whether the service is waking, live or unreachable.
  - The pages' Content Security Policy names only the service, and visitor text is only ever rendered as text.
  - There are no keep-alive pings.
- **Why:** the site and the replays stay up while the service sleeps or is suspended, which is the plan's third step-down mode. Keep-alive pings would spend the month's 750 free hours, and their standing under Render's rules is unclear.
- **Cost:** the first visit after 15 idle minutes waits about a minute.

### 10. A smoke test that compares live runs with the published replays

- **Choice:** after each deploy, the smoke test checks:
  - health, the commit, headers and CORS;
  - a custom attack;
  - a personal link over MCP on both protocol versions, with a held call approved through the page;
  - the hash chain;
  - a forged link and an altered link, both refused.

  It also runs two scenarios with every layer, the opening attack and the normal task with the most prompts, and requires each to equal the published replay call for call, once the site publishes the same commit. It reports the server's time for each kind of request.
- **Why:** the live demo and the published numbers have to be the same thing, and that should be checked, not assumed.
- **Evidence:** it passes on every push. Server times on the free plan: `/healthz` 0.3 ms, a run with every layer 13 ms, a tool call through a link about 4 ms.

### 11. Tried by hand on the live site before closing

- **Choice:** run the live site by hand, on a computer and on a phone: the Lab, a custom attack, and claude.ai through a personal link.
- **Result:** three fixes:
  - the connector's address, opened in a browser, explains itself instead of saying only "Method Not Allowed";
  - replays cut each argument on its own, so an email's recipient always shows;
  - the audit log folds the second round of claude.ai's question into one line.

  It also showed that the free plan's tenth of a CPU behaves like a quota: work that fits runs at full speed, and longer work waits.

## Consequences

- A visitor can run a guided attack, write their own, and put TrustLayer between claude.ai and a sandbox, on a computer or a phone, with no install.
- The live service runs the benchmark's code, so the results stand: 0 of 33 attacks get through with every layer on, at 0.59 prompts per normal task.
- In every live chat, claude.ai caught the planted comment itself, and TrustLayer asked before the email that followed the untrusted reads.
- The demo costs nothing. It sleeps after 15 idle minutes, takes about a minute to wake, and drops every sandbox when it restarts.
- A link can't be withdrawn on its own before it expires, and limits count visitors by their address.
- Scanning a 64 KB result is still over its 20 ms budget. The budgets are enforced from stage 6.
