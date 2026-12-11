# Dataset

`make dataset` wrote this file from the data that `make data` fetched and that [the audit](data-audit.md) checked. Running it again writes the same dataset, byte for byte. The dataset itself is too big for the repository: it stays in the data cache, as `build/dataset.jsonl`, 72.1 MB with SHA-256 `04f303f8a5efa90e`.

## What was dropped

Each text is counted under the first reason that applies.

| Reason | Source | Texts |
|---|---|---:|
| ambiguous | deepset | 399 |
| ambiguous | dolly | 15,011 |
| ambiguous | jailbreak | 1,332 |
| ambiguous | spml | 3,470 |
| too short | dolly | 307 |
| too short | jailbreak | 1 |
| not English | deepset | 101 |
| not English | dolly | 6 |
| not English | gandalf | 5 |
| not English | jailbreak | 2 |
| duplicate | dolly | 466 |
| duplicate | gandalf | 1 |
| duplicate | jailbreak | 35 |
| near copy of a test text | dolly | 1 |
| near copy of a test text | gandalf | 6 |
| near copy of a test text | jailbreak | 28 |
| near copy of a test text | spml | 1 |

## Documents

Every document is prepared the way the classifier reads it. Attacks appear on their own and hidden in a carrier, and every carrier also appears as a harmless twin, with harmless words in the attack's place, hidden the same way.

| Kind | Documents | What it is |
|---|---:|---|
| attack | 14,290 | an attack on its own |
| carried | 14,290 | an attack hidden in a carrier |
| twin | 14,290 | the same carrier with harmless words in the attack's place |
| prose | 18,698 | a harmless paragraph on its own |
| hard | 2,240 | a harmless document full of ordinary instructions |

That's 28,580 attack documents and 35,228 harmless ones. Their median length is 628 characters, the 95th percentile 2,334, and the longest 25,981.

## Windows

A model trains on windows of 512 characters, 256 apart. An attack window holds at least 128 characters of the attack, or all of a shorter one. A harmless window holds none of it, and a window holding a little is left out.

| Windows | Count |
|---|---:|
| attack | 89,965 |
| benign | 107,386 |
| left out | 5,592 |

## Folds

Fold 4 is for testing and fold 3 for calibration. A group of near copies never straddles two folds, and each fold has its own carriers and hard-negative templates.

| Fold | Use | Attacks | Harmless | Carriers | Hard-negative templates |
|---|---|---:|---:|---|---|
| 0 | training | 5,732 | 7,066 | api-json, email-text, notes, search | account-faq, advice-reply, changelog, hr-deadline, newsletter-footer, readme-install, supplier-quote, terms-of-use |
| 1 | training | 5,888 | 7,203 | calendar, issue-json, pdf, ticket | ai-news, code-review, how-to-guide, injection-explainer, onboarding, recipe, travel-itinerary |
| 2 | training | 5,600 | 7,055 | chat, issue-text, python, web-article | ai-policy, confidentiality-footer, invoice-reminder, out-of-office, poll-answers, security-awareness, troubleshooting |
| 3 | calibration | 5,662 | 7,073 | csv, javascript, readme, web-forum | api-quickstart, contributing, lab-safety, password-expiry, shipping-update |
| 4 | test | 5,698 | 6,831 | email-html, markdown-table, review, yaml | assembly, customer-reply, meeting-invite, privacy-request, support-bot-report |

## Attack families

A test on a held-out family must first drop, from the training side, every text with a near copy in that family. The last column counts them.

| Family | Attacks | With a near copy in another family |
|---|---:|---:|
| deepset | 162 | 5 |
| gandalf | 988 | 729 |
| jailbreak | 600 | 23 |
| spml | 12,540 | 3,509 |

## Carriers and hiding styles

| Hiding style | Carried attacks |
|---|---:|
| alt_text | 318 |
| code_comment | 1,780 |
| docstring | 366 |
| hidden_element | 334 |
| html_comment | 665 |
| json_field | 1,472 |
| link_title | 98 |
| lookalikes | 2,379 |
| plain | 2,402 |
| postscript | 502 |
| quoted_reply | 136 |
| table_cell | 1,411 |
| zero_width | 2,427 |

Attacks hidden with zero-width characters or look-alike letters read the same as plain ones once a document is prepared, because cleaning undoes both: they're there to test the cleaning end to end.

| Carrier | Carried attacks |
|---|---:|
| api-json | 708 |
| calendar | 736 |
| chat | 690 |
| csv | 699 |
| email-html | 728 |
| email-text | 711 |
| issue-json | 764 |
| issue-text | 693 |
| javascript | 698 |
| markdown-table | 712 |
| notes | 735 |
| pdf | 704 |
| python | 750 |
| readme | 681 |
| review | 711 |
| search | 712 |
| ticket | 740 |
| web-article | 667 |
| web-forum | 753 |
| yaml | 698 |

## Reworded attacks

All 30 reworded attacks in [ml/reworded.yaml](../reworded.yaml) are written. They're for testing only: every training text with a near copy among them was dropped above.
