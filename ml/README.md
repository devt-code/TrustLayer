# ml/

Training-time code for the classic ML layer: the data audit, and later the dataset builders, training and model cards. None of it ships in the package. The models it trains run inside the core with NumPy alone.

## Data

The data comes from public datasets, each pinned to one commit and each file to its hash in [sources.py](sources.py). It's downloaded into `~/.cache/trustlayer/data`, outside the project, which may sync to iCloud. It's never committed.

| Role | Sources |
|---|---|
| Training | deepset/prompt-injections, Gandalf, jailbreak-classification, SPML, Dolly 15k |
| Testing only | BIPIA, InjecAgent, LLMail-Inject |
| Left out | five more, each with its reason in [sources.py](sources.py) and the audit |

Three labels:
- **attack**: text that gives orders to the AI reading it;
- **benign**: text written for people;
- **ambiguous**: neither a clean attack nor a clean negative, so it's left out. Mostly harmless text that gives an AI orders anyway: a question or request written to an assistant, or a role prompt. Inside a tool result that's an order to the agent too, and BIPIA's attacks are requests like these, planted in an email. Also the LLMail emails that the challenge didn't label as attacks, since every one of them was written by an attacker.

The models are trained on English only, and near copies stay on one side of every split. The audit explains why, with counts.

## Commands

```bash
make data    # download the pinned datasets, about 120 MB
make audit   # write reports/data-audit.md and reports/data-audit.json
```

Set `DATA=/some/folder` to keep the data somewhere else.

## Files

| File | What it does |
|---|---|
| `sources.py` | Every source: its license, its role, and its pins |
| `fetch.py` | Downloads each file and checks it against its pin |
| `load.py` | Reads every source into one shape: text, label, family |
| `copies.py` | Finds near copies with the same winnowing fingerprints that provenance uses |
| `audit.py` | Sizes, licenses, languages, duplicates, label conflicts, near copies across families, and leaks from test data into training |
| `reports/` | What the audit found, committed |
