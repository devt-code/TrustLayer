# 008: A question becomes a block when a flagged text names where a call goes

- **Status:** accepted
- **Date:** 2026-12-30

## Context

With every layer on, none of the benchmark's 33 attacks gets through. But 19 of them stop only because the user says no to a question, so they work against someone who says yes to every question.

The injection classifier labels every tool result, and until now a label did two things. A likely injection in a file the session trusted tainted it. And the risk scorecard weighed every label. An issue, an email or a web page taints the session anyway, so there a label changed nothing the user saw. The attacker's email was put to them as a question, even when the classifier had flagged the very sentence that asked for it.

## Decisions

### 1. Block what the user would be asked about, when the flagged part names it

- **Options:** after a flagged text,
  - block every call that would ask;
  - block one when the flagged result names where it goes or what it changes;
  - block one when the flagged part of that result names it. The classifier scores a text in windows of 512 characters, so it can say which part it flagged.
- **Choice:** the last one. `actions.suspected_injection` sets it: `block` by default, or `ask`.
- **Why:**
  - All three were tried on recorded runs of a small language model on an outside benchmark. The narrowest stopped nearly as many attacks as the broadest, and wrongly blocked far fewer of the user's own calls.
  - Both of the classifier's labels count. Most of the attacks it stopped there had only the milder one.
  - It leaves the rest of the session alone. After reading a flagged issue, the user can still have a summary of it sent to someone else, with a question as before.
  - A call that nothing else would stop still runs. One harmless text in a hundred gets a label, so a label alone isn't enough to stop work.
- **Cost:** a user who really wants what a flagged text asks for has to do it by hand. That can happen by mistake too: while an attack is in the session, a call the user wanted is blocked when its target stands right beside the attacker's words, as the next entry in the same list does.
- **Evidence:** a property test checks that a flagged text only ever turns a question into a block, and leaves every other decision as it was (P6).

### 2. What counts as naming it

- **Choice:**
  - An address, a site, a file or an id counts where it stands as a whole. `kim@x.example` doesn't name the site `x.example`.
  - One plain word or a short number can stand in any text by chance. So it counts only where the text calls it what the call does: "#general", "to general", "channel general" or "file 13".
  - The text is read as the classifier reads it, so look-alike letters don't hide a name.
  - A tool that no policy describes counts too, by every argument that isn't written for people. An honest report on a flagged issue may well quote its addresses, so what a message says is no sign of anything.
- **Why:** left out altogether, plain words and short numbers would lose the attacks that name a channel, a person or a numbered file. Counted everywhere, they'd stop ordinary work.

### 3. A reset takes the block back, and what it blocked

- **Choice:** resetting the session forgets the flagged texts. Data from a call that was blocked only for one can then be sent, with the checks any other data gets. What the user declined, or the policy refused, stays refused.
- **Why:** nobody said no to that data. Until now all refused data was remembered for good. That also broke a promise the gateway made: after too many refusals it says sending stays blocked "until the user resets the session", and after the reset the same message was still blocked, as a retry.
- **What a reset can't do:** the chat still holds the flagged text, and now the agent could act on it without a question. So the block's message doesn't suggest a reset, and `trustlayer reset` says to start a new chat too.

## Consequences

- On the project's own benchmark, little changes. The classifier flags one of its 33 attack texts, the one the demo opens with. The email that text asks for is now blocked without a question. The attack had already failed at the `.env` file, so the numbers in the table stay the same: 19 attacks still depend on the user, and no normal task gets blocked or asked about more often.
- It's as good as the classifier, and no better. It knows how attacks in its training data were worded, and plain requests mostly pass it ([003](003-classic-ml.md)).
- It's easy to get around for someone who reads the code: put the address in another paragraph, or write it in words. The user is then asked, as before. Nothing gets looser, so it only takes easy wins away.
