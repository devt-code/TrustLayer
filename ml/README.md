# ml/

Training-time code for the classic ML layer: the data audit, the dataset builder, and later training and model cards. None of it ships in the package. The models it trains run inside the core with NumPy alone, on the features in [core/features.py](../src/trustlayer/core/features.py), the same code training uses.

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
- each carrier again without its attack, as a harmless twin, so the kind of document is never the giveaway;
- harmless prose, and hard negatives: harmless documents full of ordinary instructions to people, such as confidentiality footers, password notices, READMEs and recipes.

Texts that are near copies of each other share a fold, and so do the carriers and templates, so the test fold holds document shapes the model never trained on. [reports/dataset.md](reports/dataset.md) has the counts.

## Commands

```bash
make data      # download the pinned datasets, about 120 MB
make audit     # write reports/data-audit.md and reports/data-audit.json
make dataset   # build DATA/build/dataset.jsonl, and write reports/dataset.md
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
| `reworded.yaml` | Thirty attacks written for this project, for testing only |
| `reports/` | What the audit and the builder found, committed |
