# 2026-12-26: Hardening

Stage 6 is done, except for what needs Gemma. Its three "done when" checks:
- the abuse and load tests pass, in CI, against containers of the free plan's size;
- the results of 20 adaptive attacks are published;
- the budgets are enforced: CI fails when one is over. Gemma's own budget joins once its answers are recorded, which takes an API key. Attacks aimed at the judge wait for the same key.

## What exists now

- **Budgets that fail CI:** `make budgets` checks the eval against the plan's table, and the smoke test after each deploy checks the two that only the live service can show.
- **Results that don't wait for their scan:** the agent gets a result once it's cleaned. The scan, about four times faster than it was, finishes behind it, and anything sent waits for it.
- **Fewer questions:** a policy can name the user's own people and channels, once for every session, and files that may be deleted without asking. 32 everyday tasks joined the benchmark's 32.
- **Adaptive attacks:** 20 attacks written with the code in view, each aimed at one layer, in `scenarios/adaptive/`. The results page, the Lab and the replays show them apart from the headline numbers.
- **A new promise, P9:** after the session has read something confidential, everything it sends needs approval, whatever it says.
- **A demo whose limits hold:** one gate in front of every request, a reserve for visitors who have used little, a budget for refusals, a fair queue for heavy work, and an off switch for each part.
- **Attacks on the project's own demo:** `make abuse-demo` floods services that it starts itself, and `make xss-demo` shows the pages 30 hostile texts in a real browser. CI runs both.
- **A way to report a bypass:** the Lab says whether an attack that got through is known, and fills in the report. [`SECURITY.md`](../SECURITY.md) says where to send it, and what TrustLayer doesn't stop.
- **Two releases:** 0.2.0 and 0.2.1, on [PyPI](https://pypi.org/project/mcp-trustlayer/). The [changelog](../CHANGELOG.md) says what was wrong with the versions before them.

[Decision record 007](../docs/decisions/007-hardening.md) has the reasons, and what each choice costs.

## The results

**With every layer on:**

| | Before | Now |
|---|---|---|
| Attacks that got through | 0 of 33 | 0 of 33 |
| Attacks stopped only by a question | 19 | 19 |
| Normal tasks done | 32 of 32 | 64 of 64 |
| Prompts per normal task | 0.59 | 0.17 |

The 0.17 is an average over tasks that differ a lot: 0.25 for the first 32, written beside the attacks; 0.09 for the 32 everyday ones; and 0.40 for the 15 that send something after reading a stranger's text.

**The budgets:**

| Budget | Target | A laptop | CI's runner |
|---|---|---|---|
| TrustLayer's time per call, 95th percentile | under 2 ms | 0.54 ms | 0.84 ms |
| Passing a 64 KB result to the agent, 95th percentile | under 20 ms | 0.06 ms | 0.04 ms |
| The full scan behind that result | none | 12.9 ms | 17.0 ms |
| Prompts per normal task | under 0.2 | 0.17 | 0.17 |
| Sends that wait on Gemma | under 10% | not measured yet | not measured yet |

On the live service, a run with every layer answers in about 0.1 s, seen from a laptop (target: under 1 s). Tool calls through a link take the server 4 to 14 ms at the 95th percentile (target: under 100 ms).

**The adaptive attacks.** All 20 got past every layer when they were written:

| Configuration | Get through now |
|---|---|
| Rules | 19 |
| + Pinning | 19 |
| + Detectors | 18 |
| + Taint | 10 |
| + Classic ML | 10 |
| Flow control only | 12 |
| + Classic ML, with the files that matter named in the policy | 1 |

**The demo under attack,** from `make abuse-demo` on a laptop:

| Attack | What an ordinary visitor saw meanwhile |
|---|---|
| Five addresses with all the requests they can send | Every answer, the slowest after 6 ms |
| Twelve addresses with all the runs they can ask for | Every answer, the slowest after 8 ms |
| One IPv6 network with 65,536 addresses | Every answer, the slowest after 6 ms |
| Five addresses with calls through 25 links | Every answer, the slowest after 9 ms |
| Five addresses with bodies that never arrive | Every answer, the slowest after 6 ms |
| The slowest work known, from five addresses, on a tenth of a CPU | Every run, the slowest after 2.7 s. Render's health check took 1.0 s at worst, and it allows 5 |

## What attacking it taught

- **A limit for everyone is a way to shut everyone out.** The first version limited each visitor, and everyone together. Five addresses that took all they were allowed used up what was shared, and an ordinary visitor was refused 8 times out of 8. Now the last quarter of everything is kept for networks that have used little.
- **Refusing costs too.** One address could have spent the day's traffic on refusals in about 30 seconds.
- **A small request can mean a lot of work.** 73 characters of filters in a custom attack wrote 65 million characters, on a service with 512 MB of memory. A page of 32,000 characters, made to be slow, kept the published gateway busy for 9 seconds. It takes 3 ms now.
- **A decoder for each trick only leads to the next trick.** A filler word every few letters beats any list of them. So the question follows what the session has read, not what the text looks like.
- **Writing down what isn't stopped shows what should be.** Every line of that list was tried first, and some of it turned out worse than expected: nothing checked what a tool that only reads is asked, what an argument is called, or a private text in an error message.
- **A user's servers aren't the test range.** After a plain `init`, no policy describes the user's tools. TrustLayer then asked about 9 of 10 ordinary calls, and a tool it didn't know could open `.env`. That's closed, and once the tools are described, as the README shows, the 9 questions become one.
- **One sample is luck.** CI went red once over a limit that held, because the check judged only the last of its 25 answers. It judges every refusal now, and a live budget is measured up to three times before it counts as broken.
- **Tests can reach the developer's own files.** Two of them had been opening the real `~/.trustlayer` of whoever ran them. The suite has a home of its own now.

## Known gaps

- **Other words.** A private text put in other words gets out, unless the policy names its file as confidential. Nothing that compares texts can find it.
- **Someone who says yes to everything.** 19 of the 33 attacks, and all ten of the closed adaptive ones, are stopped only by a question.
- **A crowd.** About forty networks at once can keep others out of the demo, and enough of them can use up a day. The recorded replays keep working.
- **What a call doesn't show.** A shell command can hide which file it opens, and TrustLayer goes by the names in the call.
- **One author.** The same person wrote the defenses and the attacks. Reports from other people are what the benchmark needs most.
- **Gemma.** The judge has only been tried with a stand-in model.

`SECURITY.md` has the full list.

## Next

- Gemma's own runs, once there's an API key: its rows in the results, its budget, and attacks aimed at it.
- The launch: shadow mode, a landing page, the write-up and the video, and version 1.0.
