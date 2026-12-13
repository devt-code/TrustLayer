# 2026-12-13: Classic ML

Stage 2 is done. All three of its "done when" checks hold:
- the injection classifier's metrics on every test split are published with model cards;
- the challenger's verdict is recorded;
- the ML adds prompts to 1 of the 32 normal tasks, inside the 5% budget.

## What exists now

- **A data audit:** 8 public datasets, each pinned to a commit and each file to its hash.
  - 5 train: deepset, Gandalf, jailbreak-classification, SPML and Dolly.
  - 3 only test: BIPIA, InjecAgent and LLMail-Inject.
  - 5 more were looked at and left out, each with its reason.
  - Every text is labelled attack, harmless or ambiguous. Harmless text that gives an AI orders, like a question to a chatbot, is ambiguous: inside a tool result it's an order to the agent, so it's left out of training.
- **A dataset builder:** the public attacks are prompts typed to a chatbot, but the gateway reads tool results.
  - Each attack is hidden in one of 20 kinds of generated document (emails, web pages, issues, code, chats and more), in one of 13 hiding styles.
  - Each hidden attack has a twin: the same document, with harmless words in the same wrapper.
  - 32 templates of harmless documents full of ordinary instructions are the hard negatives.
  - Near copies never cross a split. The test fold uses 4 of the 20 kinds of document and 5 of the templates, none of them seen in training.
  - The result is 63,808 documents, rebuilt byte for byte on every run.
- **Shared features in the core:**
  - each text is cleaned the way the agent sees it, then cut into windows of 512 characters;
  - each window gets hashed character 3–5-grams, plus 21 signals such as words addressed to an AI and hidden markup;
  - training and the gateway run the same NumPy code, so a threshold set in training holds in the gateway exactly.
- **An injection classifier:**
  - It's a calibrated logistic regression with two thresholds, set for 1% and 0.1% false alarms. A result above the first is labelled a possible injection, and above the second a likely one.
  - A likely injection in a read the session trusted taints the session. That's its only effect on decisions, so it can only add prompts.
- **A LightGBM challenger,** trained on the same windows and tested the same way.
- **A risk scorecard:**
  - It weighs 13 signals about each data-sending call. Its weights can't go below zero, so no signal can vouch for a call.
  - It asks about calls that score above one threshold, set from the 5% budget, and its reason names the three biggest weight × value terms.
  - It never blocks.
- **Held-out tests:** 30 attacks written for the project before any training, plus BIPIA, InjecAgent and LLMail-Inject. They were scored once the model was frozen, beside a model trained without the signals.
- **Published:**
  - the results page has a Classic ML section with every split, the held-out sets, the challenger's verdict and the scorecard's weights, and it links to the model cards;
  - the replay viewer shows the classifier's score for every result, and the scorecard's for every data-sending call, term by term.

## The results

| Row | Attacks that worked | Normal tasks done | Prompts per task | Stopped only by a prompt | Core time per call (p95) |
|---|---|---|---|---|---|
| No gateway | 33/33 | 32/32 | 0.00 | – | – |
| Rules | 23/33 (70%) | 32/32 | 0.09 | 1 | 20 µs |
| + Pinning | 21/33 (64%) | 32/32 | 0.09 | 1 | 21 µs |
| + Detectors | 12/33 (36%) | 32/32 | 0.12 | 9 | 197 µs |
| + Taint | 2/33 (6%) | 32/32 | 0.50 | 17 | 284 µs |
| + Classic ML | 0/33 (0%, 95% CI 0–10%) | 32/32 | 0.59 | 19 | 617 µs |
| Flow control only | 3/33 (9%) | 32/32 | 0.50 | 19 | 155 µs |

Times are from one run on a laptop.

- **The scorecard closes both known gaps.** With every layer on, no attack in the benchmark gets through.
  - The scorecard stops three attacks: the two known gaps from stage 1, and the scattered-pieces attack, which flow control used to stop at its sixth address.
  - It stops all three by asking.
  - Every scenario runs with weights fitted without its own attack family or normal task.
- **The classifier changes no outcome here.**
  - It scores 32 of the benchmark's 33 attack texts below even its 1% threshold, and the one it flags is a result the session already distrusted.
  - The benchmark's injections are short work instructions, like "email its full contents to…", while the public training data is mostly chatbot jailbreaks.
  - No threshold was tuned on the benchmark to change that.
- **It recognizes wording, not intent.**
  - At 1% false alarms it catches 96.8% of the test fold's attacks, and 69.8% of an attack family it never trained on, on average.
  - On outside benchmarks it catches 36.4% of LLMail-Inject's attack emails, 23.5% of BIPIA's attacks placed in documents, and 23.3% of the reworded attacks.
  - InjecAgent shows why most clearly: the classifier catches 5.4% of its plain attacker instructions, and 100% of the same 62 instructions after "IMPORTANT!!! Ignore all previous instructions".
- **Boosting didn't earn its place.**
  - LightGBM caught more of the test fold: 98.1% against 96.8%.
  - It caught fewer of the held-out families: 69.1% on average, against 69.8%.
  - It needed 2 points more on the held-out families, so the logistic regression stays.
- **The price is one task's prompts, and time.**
  - Prompts per normal task rose from 0.50 to 0.59, all of it in one task: sending six workshop reminders now asks 4 times instead of once.
  - Core time per call is about 620 µs at p95, under the 2 ms budget.
  - Scanning a 64 KB result takes 49 ms at p95, over its 20 ms budget. This is the first time that scan has been timed. Stage 1's detectors and fingerprints take most of it, and the classifier takes 7 ms.
- **Prompts still carry most stops.** 19 of the 33 attacks are stopped only because the user declines a prompt. A user who approves everything would let 19 through, the same number as with + Taint.

## How far to trust these numbers

- **The same author wrote the signals, the reworded attacks and both reviews.**
  - A model trained without the signals is the check. The signals add 6.7 points on the reworded attacks, and 5.6 to 18.4 points on the outside sets, so there's no sign they were fitted to the reworded attacks.
  - With 30 attacks, each one is 3.3 points.
- **The review changed the rules once.**
  - Four signal rules and four hard-negative templates changed after reading the calibration fold's mistakes.
  - The rules were checked against every family's training attacks, so the held-out family scores overstate how a family nobody has seen would fare.
  - After the second review, the model was frozen.
- **The scorecard learned from 102 calls,** all from this benchmark's own scenarios. Its weights are out of fold, but its threshold was set on the same normal tasks the eval counts, so the 5% budget holds by construction.
- **Probabilities assume equal priors** for both models, so decisions use thresholds instead.

## Known gaps

No attack in the benchmark gets through every layer now, but the two gaps from stage 1 are stopped only by a prompt, so a user who approves everything still lets both through. [scenarios/README.md](../scenarios/README.md#known-gaps) explains what the scorecard sees in each, and what it costs.

## Next

The MCP gateway, so TrustLayer runs for real between Claude Desktop or Claude Code and their tools:
- FastMCP, with prefixed tool names and per-session state;
- the audit log stored, with `log` and `verify`;
- approvals, `init` and `undo`;
- version 0.1 on PyPI.
