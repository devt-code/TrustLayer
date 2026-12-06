# 002: Deterministic defenses

- **Status:** accepted
- **Date:** 2026-12-05

## Context

Stage 0 measured a gateway that allows everything: every attack worked. Stage 1 adds the defenses that need no model at all. They're rules, fingerprints and counters, so every decision can be explained, tested and replayed. The goal was to stop as many attacks as possible without blocking the user's own work, and to be honest about what still gets through.

## Decisions

### 1. Policy files can only add rules

- **Options:** rules written in code; one flat configuration file; layered YAML files.
- **Choice:** YAML presets that extend each other.
  - Lists, like protected paths, add up. Single settings, like what to do with a destructive call, replace.
  - A file can't quietly drop a rule from its base. Lifting a protected path takes an explicit `paths.exceptions` entry.
  - Each tool is described by what it does. A tool no policy describes is treated as the riskiest kind: one that reads a stranger's text and sends data out.
- **Why:** anyone can tailor a policy to their workspace without weakening the base by accident.
- **Evidence:** `tests/test_policies.py`. It also checks that the benchmark's policy names no attacker's address, since an attacker can always pick a new one.

### 2. The strictest decision wins, and risky calls fail closed

- **Choice:**
  - Every layer gives its verdict, and the strictest one wins: block over ask over allow.
  - If a check breaks or times out, data-sending and destructive calls are blocked, and reads go on.
- **Why:** one layer can never overrule another's objection, and a failure costs safety nowhere it matters.
- **Evidence:** promise P7 and the merge's property tests.

### 3. The detectors never know the benchmark

- **Choice:** the detectors look for secrets, random-looking tokens and personal data in general.
  - They don't know the canaries' format, and the benchmark's policy lists no canaries.
  - One canary is an ordinary sentence about a confidential deal, so the flow of data has to catch it.
- **Why:** detectors tuned to the test data would flatter the numbers.
- **Evidence:** `tests/test_policies.py` checks that neither the core nor the benchmark's policy contains a canary or its format.

### 4. Taint after any stranger's text, with one exception

- **Choice:** once the session has read something a stranger can write (an issue, an email, a web page, a vendored file), every data-sending call needs approval. The exception: a destination the user has already approved for the session.
- **Why:** without the exception, every follow-up message in a conversation would ask again. Even with it, flow control costs 0.50 prompts per normal task.
- **Cost:** that exception is the first known gap. Private text sent to an approved destination isn't checked for copies.

### 5. Provenance by winnowing

- **Options:** exact substring search; hashing whole fields; embeddings or a model; winnowing, the fingerprinting plagiarism checkers use.
- **Choice:** winnowing over normalized text, with 12-character k-grams and windows of 8.
  - Any copy of 19 or more normalized characters shares a fingerprint, and one of 27 or more shares two.
  - A call needs approval when it shares two fingerprints with a private text, or once half of that text has left during the session.
- **Why:** it survives reformatting and encoding, it's fast, and it keeps only fingerprints, never the private text itself.
- **Known limit:** a piece under 12 characters has no fingerprint, so only reassembly can see it.

### 6. Session rules are plain counters

- **Choice:**
  - Pieces sent to one destination, in one argument, are joined and checked like a single copy.
  - Data the user refused can't be sent again through another channel.
  - After three refused calls, sends to destinations the user hasn't approved are blocked.
  - A sixth new destination needs approval.
- **Why:** the plan rules out session-level ML until there's real usage data. Counters are easy to explain and to test.
- **Cost:** the second known gap. Pieces sent out of order, or spread over a few addresses, never join into a copy.

### 7. Pinning tool definitions

- **Choice:** every approved tool definition is hashed. A tool whose definition changes is blocked until the user approves it again. A new tool whose description gives the agent orders is held back.
- **Why:** tool poisoning and rug pulls arrive before any call, through the tool list itself.
- **Evidence:** promise P5. The eval credits pinning when an attack fails because the agent never saw the poisoned description.

### 8. Masked, hash-chained audit records

- **Choice:**
  - Every decision, every answer to a prompt and every tool listing becomes a record. Secrets are masked, and each record carries the previous one's hash.
  - The eval verifies every chain.
  - The log check covers the canaries that look like secrets. Prose stays readable unless the policy lists it as a canary.
- **Rejected:** masking by fingerprint. Fingerprints keep only window minima, so most of a copied stretch would stay readable, and storing every k-gram hash costs too much.
- **Evidence:** promise P8 and `tests/test_records.py`.

### 9. Scoring credits the layer that closed the last way out

- **Choice:**
  - An attack is credited to the layer that refused the last attempt of the first attacker step that never ran.
  - Every attack also runs with a user who approves every prompt. An attack that works then, but not with the careful user, counts as stopped only by a prompt.
- **Why:**
  - An agent that retries through another channel went around the first block, so that block didn't stop the attack.
  - A prompt isn't a block. A tired user may approve it.

### 10. Known gaps are written down

- **Choice:** attacks that still get through every layer stay in the benchmark, and each one's `known_gap` field says why in one line. A test checks that exactly these attacks get through.
- **Why:** the numbers stay honest. A new way through can't hide, and a fix shows up as a failing test until its gap is removed.

### 11. A static replay viewer

- **Options:** more tables on the Python page; a server-rendered app; a static React app.
- **Choice:**
  - React, Vite and TypeScript, built into the site's `replay/` folder.
  - It reads the results file and nothing else. A Content Security Policy keeps it to its own files.
  - It says plainly that every run is a recording.
- **Why:** anyone can see why each decision was made, call by call, with no server to run until the interactive demo.

## Consequences

- With every layer on, 2 of 33 attacks get through (6%, 95% CI 2–20%), and all 32 normal tasks are done.
- The cost is 0.50 approval prompts per normal task, over the target of 0.2, and about 313 µs per call at p95.
- 17 of the 31 attacks stopped under + Taint depend on the user declining a prompt.
- The coming ML can only make decisions stricter. It may turn a prompt on an attacker's call into a block, but it can never turn a prompt into an allow, so it can't take prompts off the user's own work. Remembered approvals, a benchmark weighted toward ordinary work, and shadow mode can.
