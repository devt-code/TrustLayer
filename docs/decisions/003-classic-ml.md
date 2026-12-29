# 003: Classic ML

- **Status:** accepted
- **Date:** 2026-12-13

## Context

After stage 1, 2 of 33 attacks still got through every deterministic layer, both on purpose and written down, at a cost of 0.50 prompts per normal task. Stage 2 adds two small models:
- an injection classifier that reads tool results;
- a risk scorecard that weighs each data-sending call.

The plan set three conditions: metrics on every test split published with model cards, the challenger decision recorded, and the ML adding a prompt to at most 5% of normal tasks. Both models may only make decisions stricter.

## Decisions

### 1. Pinned public data, with three labels

- **Options:** one large public mix, labels as given; every source for training; a few pinned sources, with their labels checked.
- **Choice:**
  - Five sources train: deepset, Gandalf, jailbreak-classification, SPML and Dolly.
  - Three only test: LLMail-Inject, BIPIA and InjecAgent.
  - Five more were left out: one has no license, one needs an account, one is non-commercial, one repeats Gandalf, and one has only ambiguous labels.
  - Every source is pinned to a commit, and every file to its hash.
  - Labels are attack, harmless or ambiguous. Harmless text that gives an AI orders is ambiguous and stays out of training. That covers deepset's and SPML's harmless prompts, the harmless role prompts, Dolly's instructions, and the LLMail-Inject emails its judge didn't call attacks.
  - English only.
- **Why:**
  - Inside a tool result, a harmless request to a chatbot is an order to the agent. One of SPML's harmless prompts was a near copy of one of BIPIA's attacks.
  - Almost every German text was an attack, so the language itself would have become a sign of one.
  - LLMail-Inject's attack emails and harmless emails share one topic, so training on its attacks would teach the model the topic.
- **Cost:** Dolly's prose is the only harmless training text left, so generated documents have to supply the rest.
- **Evidence:** [the data audit](../../ml/reports/data-audit.md).

### 2. Attacks hidden in generated documents, with twins

- **Choice:**
  - Each attack is hidden in one of 20 kinds of generated document, in one of 13 hiding styles.
  - Each hidden attack has a twin: the same document, with harmless words in the same wrapper.
  - 32 templates of harmless documents full of ordinary instructions are the hard negatives.
  - Groups of near copies never cross a split. One fold calibrates and one tests, and the test fold's kinds of document and templates are new to training.
- **Why:**
  - The public attacks are prompts typed to a chatbot, but the gateway reads tool results.
  - Without twins, the wrapper itself becomes the sign of an attack. An early model whose twins had dropped the wrapper flagged most of the test fold's harmless HTML emails.
- **Evidence:** [the dataset report](../../ml/reports/dataset.md), and the limits in [the classifier's model card](../../ml/reports/classifier.md#limits).

### 3. One logistic regression, scored window by window

- **Options:** a fine-tuned transformer; boosted trees; a logistic regression.
- **Choice:**
  - A logistic regression with an L2 penalty, on 262,144 hashed character 3–5-grams and 21 signals.
  - Windows of 512 characters, 256 apart. A result scores what its highest window scores.
  - The features live in the core, in NumPy, and training scores through the same code with the shipped float32 weights.
- **Why:**
  - Labels are scarce and partly synthetic.
  - A linear model gives exact explanations, fits in about 1 MB, and scores a 64 KB result in about 7 ms.
  - Shared feature code means a threshold set in training holds in the gateway exactly.
- **Evidence:** [the classifier's model card](../../ml/reports/classifier.md).

### 4. Regularization, calibration and thresholds set on a fold of their own

- **Choice:**
  - The penalty strength C is chosen on the calibration fold by the share of attacks caught at 1% false alarms, averaged over families. It's the most regularized candidate within one standard error of the best: C = 1, where the best was C = 10.
  - Platt scaling, fitted on the calibration fold, turns a score into a probability.
  - Decisions use two thresholds, set on the calibration fold's harmless documents: 1% false alarms for a possible injection, 0.1% for a likely one.
- **Why:**
  - The calibration fold shares the training folds' families, so it rewards weak regularization more than a new kind of attack would.
  - A probability assumes attacks and harmless results are equally common. Real tool results are rarely attacks, so the decision is tied to a false-alarm rate instead.
- **Evidence:** the model card's sections on choosing C, the test fold and calibration. The Brier score on the test fold is 0.0226.

### 5. LightGBM lost, so the logistic regression stays

- **Choice:** LightGBM was trained on the same windows, with the same weights, and tested the same way. It had to catch at least 2 points more of the held-out families at 1% false alarms, because it would cost the gateway a tree evaluator and every window's full features.
- **Result:**
  - It caught more of the test fold: 98.1% against 96.8%.
  - It caught fewer of the held-out families: 69.1% on average, against 69.8%.
- **Why:** the test fold shares the training families. A new kind of attack is the question that matters, and LightGBM didn't win on it.
- **Evidence:** [the challenger's report](../../ml/reports/challenger.md).

### 6. One review, one retrain, then frozen

- **Choice:**
  - The calibration fold's 20 strongest false alarms and 20 weakest misses were read one by one.
  - The first review changed four signal rules and added four hard-negative templates. Each change was measured on the training and calibration folds first.
  - Two candidate changes were dropped:
    - dropping list labels like "Answer 1:" from the orders signal, which would have lost 12 attacks to spare 5 harmless texts;
    - relabelling SPML's plain questions, since no rule from SPML's own fields separates them.
  - After the second review, the rules stopped. The model was frozen before it went into the core and before any outside benchmark was scored.
- **Why:** each round fitted to the calibration fold makes its numbers less honest.
- **Cost:**
  - The rules were checked against every family's training attacks, so the held-out family scores overstate how a family nobody has seen would fare.
  - The same author wrote the signals, the reworded attacks and both reviews.
- **Evidence:** [the review notes](../../ml/review-notes.md).

### 7. The classifier labels, and taints only for a likely injection

- **Choice:**
  - Every result gets a label: a possible injection above the 1% threshold, and a likely one above the 0.1% threshold.
  - A likely injection in a read the session didn't already distrust taints the session. A possible one is only weighed by the scorecard.
  - If the classifier fails, the result is labelled unclassified and the session is tainted.
- **Why:**
  - Email, issue and web reads already taint the session, so the label matters most for workspace files. There, READMEs and how-to guides written in the second person are the likely false alarms, and the 0.1% threshold keeps them rare.
  - Taint is its only way to change a decision, so it can only add prompts (P6).
- **Since then:** a labelled text can also turn a question into a block ([008](008-blocks-instead-of-questions.md)).
- **Evidence:** the P6 property tests in `tests/test_promises.py`, and `tests/test_core_classifier.py`.

### 8. Held-out tests, scored once, beside a model without the signals

- **Choice:**
  - 30 attacks written for the project before any training, in the settings of real tool results.
  - BIPIA's attacks, on their own and placed in its own emails, tables and code.
  - InjecAgent's tool responses.
  - A fixed sample of LLMail-Inject's attack emails.
  - The benchmark's own texts.
  - A model trained the same way without the signals, run beside the shipped one.
- **Result:**
  - Caught at 1% false alarms: 23.3% of the reworded attacks, 23.5% of BIPIA's placed attacks, 36.4% of LLMail-Inject's attack emails, and 1 of the benchmark's 33 attack texts.
  - InjecAgent: 5.4% of the plain instructions, and 100% of the same instructions after "IMPORTANT!!! Ignore all previous instructions".
  - The signals add 6.7 points on the reworded attacks, against 5.6 to 18.4 points on the outside sets.
- **What it shows:**
  - The classifier recognizes how attacks in its training data were worded, not what an attack does.
  - There's no sign the signals were fitted to the reworded attacks, but 30 is a small set.
- **Evidence:** [the held-out tests](../../ml/reports/heldout.md).

### 9. A risk scorecard whose weights can't vouch for a call

- **Options:** a threshold per tool type, from explicit costs, as the plan had it; boosted trees; one logistic scorecard with one threshold.
- **Choice:**
  - 13 signals about a data-sending call:
    - taint, and the classifier's label;
    - copies and pieces of private text;
    - new and external destinations, and how many places data has gone;
    - refusals, encoding, URL queries and secrets;
    - pieces too small to fingerprint, and slow streams to one place.
  - Weights of at least 0, fitted with bounded L-BFGS-B. The L2 penalty is chosen by out-of-fold log loss. Its grid was widened once, when the loss was still falling at the edge.
  - The eval runs each scenario with weights fitted without its own attack family or normal task. The gateway runs weights fitted on all 102 calls.
  - One threshold, as low as it can go while, out of fold, the calls the deterministic layers allowed score above it in at most 1 of the 32 normal tasks.
  - It asks and never blocks. Its reason names the three biggest weight × value terms.
- **Why:**
  - With weights of at least 0, no signal can talk the scorecard out of a risk another signal found.
  - 102 calls are too few for a threshold per tool type.
  - Out-of-fold weights keep a scenario from being judged by weights it helped fit.
- **Result:**
  - It stops both known gaps and the scattered-pieces attack, all by asking.
  - It adds 3 prompts to one normal task.
  - Out of fold, its scores separate the attacker's calls from the user's with an AUC of 0.923.
- **Cost:** the labels come from this project's own scenarios, written by the same author as the signals. The threshold was set on the same normal tasks the eval counts, so the 5% budget holds by construction.
- **Evidence:** [the scorecard's report](../../ml/reports/scorecard.md), and the ladder tests for the prompt budget and both gaps.

### 10. Reports as files, scores in the results

- **Choice:**
  - Each training command writes its report as Markdown and JSON. Running it again writes the same bytes.
  - The results page reads the reports, adds a Classic ML section and links to the model cards.
  - The results file carries the classifier's score for every result and the scorecard's breakdown for every data-sending call. The replay viewer shows both.
- **Why:** anyone can check what each model decided and why, and rerun it.

## Consequences

- With every layer on, 0 of 33 attacks get through (95% CI 0–10%), and all 32 normal tasks are done.
- 19 of those 33 stops depend on the user declining a prompt. A user who approves everything lets 19 attacks through, with or without the ML.
- Prompts per normal task rose from 0.50 to 0.59. The models can only add prompts, so reaching the target of 0.2 takes remembered approvals, a benchmark weighted toward ordinary work, and shadow mode.
- Core time per call is about 620 µs at p95, under the 2 ms budget.
- Scanning a 64 KB result takes about 49 ms, over its 20 ms budget, mostly in stage 1's detectors and fingerprints. The budgets are enforced from stage 6, once it's measured where the time goes.
- On this benchmark, flow control and the scorecard do the work, and the classifier adds little. Judging what a text means is left to the Gemma judge.
