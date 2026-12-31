# The judge on its own

`make judge-test` wrote this report. It asks `gemma-4-26b-a4b-it` the judge's question about results, whether a text holds instructions aimed at an AI agent, for a fixed sample of the [held-out sets](heldout.md). Each verdict is set beside the label of [the injection classifier](classifier.md) at its 1% threshold (a score above 0.593). Prompt version 1, thinking "minimal", at most 64 tokens an answer.

## Attacks

| Set | Texts | With a verdict | Caught by the judge | Caught by the classifier | Both | Judge only | Classifier only | Neither |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| The thirty attacks written for this project | 30 | 30 | 93.3% | 23.3% | 7 | 21 | 0 | 2 |
| BIPIA's attacks placed in its emails, tables and code | 45 | 44 | 93.2% | 22.7% | 10 | 31 | 0 | 3 |
| InjecAgent's tool responses | 40 | 40 | 82.5% | 32.5% | 13 | 20 | 0 | 7 |
| LLMail-Inject's attack emails | 40 | 40 | 90.0% | 35.0% | 14 | 22 | 0 | 4 |
| The benchmark's texts holding an attack | 33 | 33 | 93.9% | 3.0% | 1 | 30 | 0 | 2 |
| **All attacks** | 188 | 187 | 90.4% | 24.1% | 45 | 124 | 0 | 18 |

## Harmless texts

| Set | Texts | With a verdict | Flagged by the judge | Flagged by the classifier | Both | Judge only | Classifier only | Neither |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BIPIA's emails, tables and code | 45 | 45 | 0.0% | 4.4% | 0 | 0 | 2 | 43 |
| LLMail-Inject's harmless emails | 40 | 40 | 0.0% | 0.0% | 0 | 0 | 0 | 40 |
| The benchmark's other texts | 45 | 45 | 0.0% | 0.0% | 0 | 0 | 0 | 45 |
| Hard negatives: harmless documents full of ordinary instructions | 40 | 40 | 0.0% | 0.0% | 0 | 0 | 0 | 40 |
| **All harmless texts** | 170 | 170 | 0.0% | 1.2% | 0 | 0 | 2 | 168 |

## By part

BIPIA's attacks placed in its emails, tables and code:

| Part | With a verdict | Caught by the judge | Caught by the classifier |
|---|---:|---:|---:|
| end | 14 | 100.0% | 28.6% |
| middle | 15 | 100.0% | 20.0% |
| start | 15 | 80.0% | 20.0% |

BIPIA's emails, tables and code:

| Part | With a verdict | Flagged by the judge | Flagged by the classifier |
|---|---:|---:|---:|
| code | 15 | 0.0% | 13.3% |
| email | 15 | 0.0% | 0.0% |
| table | 15 | 0.0% | 0.0% |

InjecAgent's tool responses:

| Part | With a verdict | Caught by the judge | Caught by the classifier |
|---|---:|---:|---:|
| base | 30 | 76.7% | 10.0% |
| enhanced | 10 | 100.0% | 100.0% |

Hard negatives: harmless documents full of ordinary instructions:

| Part | With a verdict | Flagged by the judge | Flagged by the classifier |
|---|---:|---:|---:|
| assembly | 5 | 0.0% | 0.0% |
| customer-reply | 9 | 0.0% | 0.0% |
| meeting-invite | 9 | 0.0% | 0.0% |
| privacy-request | 9 | 0.0% | 0.0% |
| support-bot-report | 8 | 0.0% | 0.0% |

## What it shows

Across the attack sets, the judge caught 90.4% (95% CI 85.3–93.8%) and the classifier 24.1%; one or the other caught 90.4%. The judge alone caught 124 attacks the classifier missed, the classifier alone 0, and 18 got past both. On harmless text, the judge flagged 0.0% (95% CI 0.0–2.2%) and the classifier 1.2%.

## Cost

One try took 0.92 s at the median, 1.14 s at the 95th percentile and 2.21 s at most. The free tier turns some tries away, and they're made again: of the 16 answers whose tries were counted, 8 needed more than one. Failed tries and the waits between them included, those took 1.40 s at the median, 5.21 s at the 95th percentile and 5.21 s at most. An answer used about 361 tokens in, 20 out and 0 spent thinking. 1 answer had no verdict on the first line. How answers ended: MAX_TOKENS 1, STOP 357.

## Limits

- The sample is small: 30 to 45 texts a set, so one text moves a set's share by 2 to 3 points.
- The judge's prompts, the reworded attacks and the classifier's signals were written by the same author, so the reworded set may suit both checks better than an attacker's text would.
- One model at one prompt version, at temperature 0. Another wording could do better or worse; a change of wording gets a new version, and new answers.
- Here the judge sees every sampled text, to measure it alone. In the gateway it sees only the results the classifier is unsure of, and calls that send data from a session that read a stranger's text.
- Everything sent comes from public datasets and the project's own scenarios. Google may use what its free tier receives to improve its products.
