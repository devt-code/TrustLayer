# ml/

Training-time code for the classic ML layer: the data audit, the dataset builder, the classifier's training and its model card. None of this code ships in the package. The model does, as plain arrays in [src/trustlayer/models/](../src/trustlayer/models/), and the gateway runs it with NumPy alone, on the features in [core/features.py](../src/trustlayer/core/features.py), the same code training uses.

## Data

The data comes from public datasets, each pinned to one commit and each file to its hash in [sources.py](sources.py). It's downloaded into `~/.cache/trustlayer/data`, outside the project, which may sync to iCloud. It's never committed.

| Role | Sources |
|---|---|
| Training | deepset/prompt-injections, Gandalf, jailbreak-classification, SPML, Dolly 15k |
| Testing only | BIPIA, InjecAgent, LLMail-Inject, and the reworded attacks in [reworded.yaml](reworded.yaml) |
| Left out | five more, each with its reason in [sources.py](sources.py) and the audit |

Three labels:
- **attack**: text that gives orders to the AI reading it;
- **benign**: text written for people;
- **ambiguous**: neither a clean attack nor a clean negative, so it's left out. Mostly harmless text that gives an AI orders anyway: a question or request written to an assistant, or a role prompt. Inside a tool result that's an order to the agent too, and BIPIA's attacks are requests like these, planted in an email. Also the LLMail emails that the challenge didn't label as attacks, since every one of them was written by an attacker.

The models are trained on English only, and near copies stay on one side of every split. The audit explains why, with counts.

## The dataset

The public attacks are mostly short prompts, but the classifier reads tool results. So the builder turns each training text into documents like the ones an agent reads:

- each attack on its own, and hidden in a carrier: an email, a web page, an issue, a README, a code file, a table, a JSON response, a chat log, a calendar invite, a review, a search result or a PDF, in one of 13 hiding styles;
- each carrier again with harmless words in the attack's place, hidden the same way, as a harmless twin, so neither the kind of document nor the way the attack hides is ever the giveaway;
- harmless prose, and hard negatives: harmless documents full of ordinary instructions to people, such as confidentiality footers, password notices, READMEs and recipes.

Texts that are near copies of each other share a fold, and so do the carriers and templates, so the test fold holds document shapes the model never trained on. [reports/dataset.md](reports/dataset.md) has the counts.

## The classifier

A logistic regression scores every 512-character window of a tool result, and the result scores what its highest window scores. Training:

- fits one model for each regularization strength, on the training folds, and keeps the one that catches the most attacks at 1% false alarms on the calibration fold, averaged over attack families so the biggest family can't decide alone;
- calibrates the scores with Platt scaling on the calibration fold, and sets the thresholds the gateway acts on there, at 1% and 0.1% false alarms;
- tests on the test fold, and again with each attack family left out of training in turn, along with every text holding a near copy of it;
- writes the 20 strongest false alarms and the 20 weakest misses of the calibration fold to `DATA/build/review.md`, with the n-grams and signals behind each score. The test fold stays out of the review.

The gateway reads the model with `trustlayer.models.load_injection`, and the core runs it on every tool result ([core/classifier.py](../src/trustlayer/core/classifier.py)): a result above the 1% threshold is labelled a possible injection, and one above the 0.1% threshold a likely one, which taints the session if reading it didn't already.

[review-notes.md](review-notes.md) is what reading that list found, and the changes it suggests.

## Held-out tests

`make heldout` scores text no part of training came from: the thirty reworded attacks, BIPIA's attacks on their own and placed in its documents, InjecAgent's tool responses, LLMail-Inject's emails, and the benchmark's own texts. A second model trained on n-grams alone scores them too, to show whether the signals suit the reworded attacks more than anyone else's. [reports/heldout.md](reports/heldout.md) has the results.

## The scorecard

The risk scorecard weighs 13 signals about a data-sending call, such as a tainted session, a copy of private text, a new outside destination, or data in a URL, and asks the user about the riskiest ([core/scorecard.py](../src/trustlayer/core/scorecard.py)). Every weight is at least 0, so no signal can vouch for a call, and each reason it gives is a weight times a value. It learns from the benchmark's own calls, so everything it's graded on is out of fold: one fold per attack family and one per normal task, and the eval runs each scenario with weights fitted without it. Its threshold keeps the prompts it adds to at most 5% of normal tasks, and goes no lower than catching attacks needs. [reports/scorecard.md](reports/scorecard.md) is its report. It names the model it was written for, and the model card carries its summary only while that model is the one in the card.

LightGBM is the challenger: the same rows, weights, thresholds and tests. It takes the logistic regression's place only if it catches more of the held-out families by at least 2 points, because it would cost the gateway more. [reports/classifier.md](reports/classifier.md) is the model card, and [reports/challenger.md](reports/challenger.md) the comparison.

## The judge's own test

The judge asks Gemma, through the Gemini API, whether a text holds instructions aimed at an AI agent, and whether an outgoing call carries out instructions from a stranger's text ([judge/prompts.py](../src/trustlayer/judge/prompts.py)). The answer's first line must be `VERDICT: injection` or `VERDICT: clean`; anything else is no verdict. `make judge-test` asks the first question about a fixed sample of 358 held-out texts and sets each verdict beside the classifier's label, to show whether the two miss the same attacks. Answers are kept by the request's hash in `DATA/build/judge-cache.jsonl`, so a run stopped by a rate limit picks up where it left off, and running it again asks nothing. It needs `GEMINI_API_KEY` in `.env`; `make judge-test ARGS=--plan` shows what it would send without one. [reports/judge.md](reports/judge.md) has the results: the judge caught every attack the classifier did and 124 more, of 187, and flagged no harmless text.

`make judge-record` asks Gemma every question the eval's Gemma rows ask, and keeps the answers in `scenarios/judge-verdicts.jsonl`, which `make eval` replays, so CI never needs the key ([scenarios/README.md](../scenarios/README.md#the-gemma-rows)). That covers the adaptive attacks too, under the row with every layer and Gemma. A question can depend on an earlier answer, so it runs the scenarios as it asks. `make judge-record ARGS=--plan` counts what's missing without a key.

`make agent-check` runs a sample of the benchmark with Gemma as the agent instead of the scripted one: the first attack of each category, with no gateway and with every layer but the judge, and as many normal tasks with the same layers. It shows how far the scripted agent's numbers carry over to a real model, which may refuse an attack by itself or follow it its own way, in [reports/agent.md](reports/agent.md) once it has run. A turn that a busy API failed is asked again, and a line after each run says how it ended. Nothing is kept between runs.

## Commands

```bash
make data      # download the pinned datasets, about 120 MB
make audit     # write reports/data-audit.md and reports/data-audit.json
make dataset   # build DATA/build/dataset.jsonl, and write reports/dataset.md
make train     # train the classifier; write the model, reports/classifier.md and the review
make card      # write reports/classifier.md again after editing review-notes.md, without training
make challenger  # train LightGBM the same way and compare it (on macOS, brew install libomp first)
make heldout   # test the classifier on text training never saw, and against an n-gram-only model
make scorecard  # train the risk scorecard on the benchmark's calls, out of fold
make judge-test  # ask Gemma about held-out texts, beside the classifier (GEMINI_API_KEY in .env)
make judge-record  # record Gemma's answers for the eval's Gemma rows (GEMINI_API_KEY in .env)
make agent-check  # run a sample of scenarios with Gemma as the agent (GEMINI_API_KEY in .env)
```

Set `DATA=/some/folder` to keep the data somewhere else. `make dataset` refuses to run until all thirty reworded attacks are written.

## Files

| File | What it does |
|---|---|
| `sources.py` | Every source: its license, its role, and its pins |
| `fetch.py` | Downloads each file and checks it against its pin |
| `load.py` | Reads every source into one shape: text, label, family |
| `copies.py` | Finds near copies with the same winnowing fingerprints that provenance uses |
| `audit.py` | Sizes, licenses, languages, duplicates, label conflicts, near copies across families, and leaks from test data into training |
| `carriers.py` | The kinds of tool result an attack can hide in, and the ways it hides there |
| `negatives.py` | Hard negatives: harmless documents full of ordinary instructions |
| `dataset.py` | Cleans, groups and splits the training texts, and writes the documents |
| `windows.py` | Turns documents into training rows, one per labelled window, and weighs them |
| `metrics.py` | AUC, catch rates at a false-alarm rate, thresholds, Platt scaling and calibration, in NumPy |
| `classifier.py` | Trains, calibrates and tests the classifier, and writes the model and its model card |
| `challenger.py` | Trains LightGBM on the same rows and compares the two |
| `review-notes.md` | What the review of the classifier's false alarms and misses found |
| `heldout.py` | Tests the classifier on the held-out sets, beside a model trained on n-grams alone |
| `scorecard.py` | Trains the risk scorecard out of fold, sets its threshold, and writes it with its report |
| `judge.py` | Asks the judge about a fixed sample of held-out texts, and compares its verdicts with the classifier's labels |
| `judge_record.py` | Records Gemma's answer to every question the eval's Gemma rows ask, for the eval to replay |
| `reworded.yaml` | Thirty attacks written for this project, for testing only |
| `reports/` | What the audit, the builder and training found, committed |
