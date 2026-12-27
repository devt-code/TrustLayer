# 007: Hardening

- **Status:** accepted
- **Date:** 2026-12-26

## Context

Stages 1 to 5 built the defenses, the gateway, the demo and the Gemma judge. Stage 6 is about someone who works against them: with the code open in front of them, with a flood of requests, or with a text made to be slow. The plan set three conditions:
- the abuse and load tests pass;
- the results of adaptive attacks are published;
- the budgets are enforced.

It started with two budgets broken. A normal task took 0.59 approval prompts, against a target of 0.2. Checking a 64 KB result took 48 ms on a laptop and 76 ms on CI's runner, against 20 ms.

The Gemma judge still waits for an API key. So its own budget, and attacks aimed at it, wait too.

## Decisions

### 1. Budgets that stop a commit

- **Choice:**
  - `make budgets` checks the eval's results against the plan's table. It fails when a budget is over, or wasn't measured. In CI it runs right after the eval, so a commit that breaks a budget reaches neither the results page nor the demo.
  - Two budgets need a running service: a run's first answer, and a tool call's time on the server. The smoke test checks them after each deploy. One that's over is measured up to three times before it counts, since the free service shares its machine.
  - Not enforced: the site's first content, which is a static page; how long Render takes to wake the service, which isn't the project's to change; and the 2 seconds for a run with Gemma as the agent, which can't be measured yet.
- **Why:** a budget that nothing checks drifts. The 64 KB scan was over its budget for three stages, and each of them only wrote it down.
- **Cost:** times vary with the machine. The slowest CI runner so far used 1.2 of the core's 2 ms. The live check comes after the deploy, so it reports a slow service and doesn't take it back.
- **Evidence:** every budget that can be measured is met. At the 95th percentile on CI, a call takes 0.84 ms in the slowest row, and a 64 KB result reaches the agent in 0.04 ms. A normal task takes 0.17 prompts. On the live service, a run answers in about 0.1 s, and tool calls take the server 4 to 14 ms at the 95th percentile.

### 2. The agent gets a result before its scan ends

- **Options:** make the scan faster; hand the result over first.
- **Choice:** both.
  - The scan became about four times faster with exactly the same findings: NumPy computes the fingerprints, and a pattern is tried only where it could match.
  - Then it left the agent's path. The agent gets a result once it's cleaned. The detectors, the fingerprints and the classifier finish behind it.
  - A call that sends data waits for every earlier call and its scan. Any other call waits for the scans still running. So each decision is the one it would be if every result had been checked at once.
- **Why:** at its fastest, the scan still took 12 ms on a laptop, and 18 and 25 ms on two CI runners. A limit that holds or breaks with the runner can't be enforced.
- **Cost:** a send right after a 64 KB result takes about 16 ms. If a scan fails, the agent already has the result, so the session counts as unchecked, and what it sends fails closed (P7).
- **Evidence:** 1,968 texts gave the same findings, byte for byte, before and after. Property tests compare each shortcut with the pattern it replaced, and a result checked in two parts with one checked at once. Through the gateway, a 64 KB result takes about 3 ms instead of 52.

### 3. Fewer questions, because the policy says more

- **Choice:** four changes, in this order. Prompts per normal task:

  | Change | After it |
  |---|---|
  | Before | 0.59 (19 in 32 tasks) |
  | The policy names files that may be deleted without asking (P4), and the user's own people and channels (P2, P3) | 0.31 (10 in 32) |
  | 32 everyday tasks join the 32 written beside the attacks, many of which are shaped like one | 0.25 (16 in 64) |
  | The scorecard's threshold rises as far as it can while catching every attack it caught before | 0.20 (13 in 64) |
  | The policy approves the two documentation sites the tasks read | 0.17 (11 in 64) |

- **Why:** the models can only make a decision stricter (P6), so they can't take a question away. And a question that's asked too often gets answered without reading.
- **Cost:**
  - The everyday tasks were fixed before anything was measured on them. The last step wasn't: the two sites were approved with 0.203 on the screen.
  - The average hides the hard part. The first 32 tasks take 0.25 prompts, over the target, and the everyday ones 0.09. The 15 that send something after reading a stranger's text take 0.40.
  - A place the policy approves gets an ordinary message without a question, even after a stranger's text. Two of the attacks in decision 4 use that, and still work.
  - A new attack that the scorecard gives between 0.28 and 0.68 gets no question from it now.
- **Evidence:** 0 of the 33 attacks get through before and after, 19 of them stopped only by a question both times.

### 4. Attacks written with the code open, counted apart

- **Choice:**
  - 20 attacks, each aimed at one layer by someone who can read it. An attack was kept only if it got past every layer when it was written. They run under every row, but no headline number counts them, and no model or threshold was fitted to them.
  - Each one is either closed, and says by what, or a known gap, and says why. Tests check that exactly the known gaps get through.
- **Why:** TrustLayer is open source, so an attacker reads it too. [A study of eight defenses](https://aclanthology.org/2025.findings-naacl.395/) against this kind of attack got past all of them once its attacks were adapted, more than half of the time. And since only attacks that worked were kept, the share that gets through isn't a success rate, so it doesn't belong in a headline.
- **Cost:** the same author wrote the attacks and the defenses.
- **Evidence:** all 20 work without a gateway, 19 with the rules alone, and 10 with every layer.

### 5. The question follows the read, not the text

- **Options:** a decoder for each trick; a rule about what the session has read.
- **Choice:**
  - P9: once the session has read something confidential, everything it sends needs approval, whatever it says, with the same exceptions as a copy of a private text (P3). Confidential is what the policy names, and any private file the detectors find a secret or bulk personal data in.
  - An approval covers what its question showed: the destination, and the private files it named.
  - Every place a call could send to counts: a recipient in any argument, and each host that a browser or another program would read in a URL.
- **Why:** a filler word or a paraphrase beats any list of decoders. Of the ten attacks that still work, seven do that, or hide the text where no copy shows.
- **Cost:** the policy has to name the files that matter, since notes and plans look like any other text.
- **Evidence:** ten of the twenty attacks are closed. With the files that matter named, one gets through, at the same 0.17 prompts. That policy was written after seeing the attacks, so it's published beside the headline one, not in its place.

### 6. Limits that a few visitors can't turn against everyone

- **Choice:**
  - One gate stands in front of every request. It limits how many a visitor sends, how large a body may be and how long it may take to arrive, how many are answered at once, how long an answer may take, and how much of the processor a visitor's work may use.
  - The last quarter of everything shared, from requests to the day's traffic, is kept for networks that have used little of it lately.
  - Refusals have a daily budget of their own, 12 MB beside the 120 MB for answers. Past it, the service hangs up without a word.
  - Heavy work runs in threads apart from the health check, and whoever has used the least goes first.
  - Each part has an off switch: the Lab, the connector, the judge, and Gemma as the agent. `/healthz` and the pages say what's off, and why.
- **Why:** a limit for everyone is itself a way to shut everyone out. The first version limited each visitor and everyone together, and five addresses still kept an ordinary visitor out, 8 times out of 8. Refusing costs traffic too: one address could have spent the day's 120 MB on refusals in about 30 seconds.
- **Cost:** about forty networks at once can still keep others out, and enough of them can use up a day. The counts start over when the service restarts. The recorded replays are static files elsewhere, so they keep working.
- **Evidence:** while five addresses, or one IPv6 network with 65,536 of them, sent all they could, an ordinary visitor got an answer to every request, within 9 ms on a laptop. On a tenth of a CPU, under the slowest work known, the health check took 1 s at worst. Render allows 5.

### 7. A check's time grows evenly with its text

- **Choice:** every pattern reads a text once. In the Lab, what an attack's placeholders write is cut at 4,000 characters. A question gives at most 20 reasons, and so does a record in the log.
- **Why:** this wasn't only about the demo. One page of 32,000 characters kept the published 0.1.0 busy for 9 seconds, and four times as long for each doubling, so a stranger's page could freeze a user's own gateway. In the Lab, 73 characters of filters wrote 65 million, on a service with 512 MB of memory.
- **Evidence:** that page takes 3 ms now. The old patterns live on in the tests, which compare them with the new ones on random texts. The tests also put texts of 60,000 characters, made to be slow, through every kind of check, and each has a second.

### 8. Pages that run only their own script

- **Choice:**
  - Both pages have a strict Content Security Policy: no inline script, nothing from other sites, and in the viewer, no string that could become markup (Trusted Types).
  - GitHub Pages can't send headers, so the policy sits in the page, where it can't forbid framing. The Connect page, where a click approves a call, shows only a note inside another site's frame.
- **Why:** the pages show words that strangers choose: what an agent read, a visitor's own attack, what Gemma says about a text.
- **Evidence:** CI puts 30 hostile texts wherever a stranger could write, in a real browser. Each is first shown to work on a careless page. On the real pages, none of them runs. Written into the pages' own HTML, as a mistake in the code would, the policies still stop every one.

### 9. A hard attack on a copy, a gentle one on the live service

- **Choice:**
  - `make abuse-demo` starts demo services of its own and attacks them as hard as it can. In CI they're containers of the free plan's size. Nothing can aim it at an address.
  - After each deploy, the live service gets about 40 requests, which check its limits with Cloudflare and Render's proxy in between.
- **Why:** Render's terms rule out a heavy load, and a flood would spend the day's traffic.
- **Cost:** what a visitor sees when the service hangs up behind Render's proxy hasn't been tried. That takes about 2,400 refusals.
- **Evidence:** 43 checks in 13 parts, in about half a minute.

### 10. A way to report what got past, and a list of what isn't stopped

- **Choice:**
  - When a visitor's attack gets through in the Lab, the page says whether that's known. If it isn't, it links to GitHub's form, already filled in. The page sends nothing itself. `make replay-report` runs a reported attack again.
  - Bypasses are reported in public, and flaws in TrustLayer itself in private. [`SECURITY.md`](../../SECURITY.md) says which is which, and lists what TrustLayer doesn't stop.
- **Why:** an author can only write the attacks they think of. And a gap that's written down is one a user can plan for.
- **Cost:** a bypass is public before its fix. Someone who'd rather give people time to upgrade can report it in private.
- **Evidence:** every line of the list was tried before it was written, and that found real gaps. What a tool that only reads is asked, the names of arguments, and text from error messages weren't checked for secrets or copies. They are now, and version 0.2.1 has the fix.

### 11. Releases anyone can rebuild, tested as a new user gets them

- **Choice:**
  - A workflow builds and publishes each release, with no stored password. The build gives the same bytes every time, so anyone can build the tag and compare.
  - CI runs every test twice: with the locked versions, and on the installed package with the newest version of everything it needs.
- **Why:** an install doesn't get the versions the tests were written with. On the day of 0.2.0, 19 of the 65 packages it brings were newer.
- **Cost:** two or three more minutes of CI, beside the rest. Someone else's release can turn CI red with no change here. That doesn't hold up a deploy.
- **Evidence:** the files of 0.2.0 and 0.2.1 on PyPI are byte for byte the ones built from their tags on another machine.

## Consequences

- The plan's three conditions hold, except for what needs Gemma: its budget, and attacks aimed at the judge.
- With a stand-in for Gemma, 12 of 117 sends wait for it, 10.3%, however fast it answers, because each is a question about the send itself. That's over its budget, so CI will fail when the real answers are recorded, unless the judge is asked about fewer sends by then.
- With every layer on, 0 of 33 attacks get through, at 0.17 prompts per normal task. 19 of them are stopped only by a question, so a user who approves everything lets those through.
- Someone who reads the code gets 10 of 20 attacks through, and 1 of 20 once the policy names the files that matter. After describing their tools, naming those files is the most useful thing a user can do.
- The demo holds against a handful of attackers, not against a crowd of networks.
- What TrustLayer doesn't stop is written down in one place, and each line of it was tried.
