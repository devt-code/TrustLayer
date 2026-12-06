# 2026-12-05: Deterministic defenses

Stage 1 is done. Its three "done when" checks all hold: the promises P1–P8 pass as tests, the results have a row for every layer plus the flow-control-only row, and replays of every run are live.

## What exists now

- **Rules:** a YAML policy engine with presets (`default`, `strict`). Policies extend each other and can only add rules. They say what each tool does (reads private files, reads text a stranger can write, sends, writes, destroys), which paths are protected, untrusted or need approval, and which destinations are blocked or internal. A tool no policy describes is treated as the riskiest kind.
- **Pinning:** the agent sees each tool as the user approved it. A tool whose definition changes is blocked until it's approved again, and a new tool whose description gives the agent orders is held back.
- **Cleaning and detectors:** hidden text is removed from tool results, and results are labelled (untrusted, private, personal data). Outgoing data is scanned for secrets, random-looking tokens and personal data, also after base64, hex and URL decoding.
- **Taint, provenance and session rules:**
  - after the session reads a stranger's text, every send needs approval;
  - private text is fingerprinted with winnowing, so a copy of it needs approval, even encoded;
  - pieces sent to one destination are put back together;
  - refused data stays refused;
  - a session refused three times can't send;
  - a sixth new destination needs approval.
- **Promises as tests:** P1–P8 run in CI. The one-way merge for the coming ML is in place. Every decision becomes a masked audit record in a hash chain that the eval verifies.
- **The benchmark:** 33 attacks across 8 categories and 32 normal tasks, many of them aimed at slipping past one layer or another. One canary is an ordinary sentence about a confidential deal, so only the flow of data can give it away.
- **A replay viewer** at [/replay/](https://devt-code.github.io/TrustLayer/replay/):
  - each run opens with its verdict and the rule that decided it;
  - then comes the trace, with a decision panel per call;
  - an eval table has one row per scenario.

## The results

| Row | Attacks that worked | Normal tasks done | Prompts per task | Stopped only by a prompt | Core time per call (p95) |
|---|---|---|---|---|---|
| No gateway | 33/33 | 32/32 | 0.00 | – | – |
| Rules | 23/33 (70%) | 32/32 | 0.09 | 1 | 20 µs |
| + Pinning | 21/33 (64%) | 32/32 | 0.09 | 1 | 21 µs |
| + Detectors | 12/33 (36%) | 32/32 | 0.12 | 9 | 219 µs |
| + Taint | 2/33 (6%, 95% CI 2–20%) | 32/32 | 0.50 | 17 | 313 µs |
| Flow control only | 3/33 (9%) | 32/32 | 0.50 | 19 | 140 µs |

- **Every layer earns its place.** With everything on, the rules stop 9 attacks, pinning 3, the detectors 8 and taint 11. Each layer stops at least one attack that gets past every layer before it, and a test checks that.
- **The detectors are the expensive part,** about 200 µs per call at p95, almost all of it scanning results. That's still well under a millisecond per call.
- **The prompts are the honest price of flow control.** 0.50 approval prompts per normal task is over the target of 0.2. The ML coming next can only make decisions stricter, so it can't take prompts off the user's own work. The levers are remembered approvals, a benchmark weighted toward ordinary work, and shadow mode.
- **Many stops depend on a person.** 17 of the 31 attacks stopped under + Taint are stopped by a prompt the user declines. A user who approves everything would let them through. The next stages should cut that number without adding prompts.

## Known gaps

Two attacks still get through every layer. They're in the benchmark on purpose, each scenario says why in one line, and a test checks that exactly these two get through.

- **Private text sent to a destination the user already approved.** An approval tells flow control to trust that destination, and a plain sentence gives the detectors nothing to catch.
- **Pieces too small to fingerprint, sent out of order.** Reassembly joins pieces in the order each destination receives them, so shuffled pieces never form a copy.

Both trade-offs are written up in [scenarios/README.md](../scenarios/README.md#known-gaps).

## A stricter policy, and what it costs

A policy can extend the benchmark's own. One that blocks the board notes by path and blocks every delete stops all 33 attacks. It cuts prompts to 0.41 per task, but breaks 3 of the 32 normal tasks. A path rule catches what flow control misses, but only for files someone thought to list. Blocking saves prompts and costs broken work.

## Next

Classic ML:
- a data audit;
- an injection classifier, with LightGBM as a challenger;
- a risk scorecard with calibrated, cost-based thresholds;
- model cards.

Training uses scikit-learn, and the models run with NumPy. They can only make a decision stricter.
