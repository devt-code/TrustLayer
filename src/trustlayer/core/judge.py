"""The Gemma judge's part in the core: when it's asked, and what its answers can do.

The judge is the one layer the core can't run itself. Its answers come from a model that
the shell asks over the network (trustlayer.judge), in the model's own time, so the core
never waits and never calls out. It says which results and calls are worth a question, and
folds an answer in once the shell has one: `engine.observe_verdict` for a result, and
`engine.inspect_call(..., ruling=...)` for a call.

What an answer can do (P6):
- On a call, an injection verdict raises the decision to ask, never to block: it joins
  through merge.tighten, where the judge's ceiling is ask. A clean verdict adds a note.
- On a result, an injection verdict counts as a confirmed injection: the scorecard sees
  it, and a result whose reading didn't taint the session (the user's own file, say)
  taints it now. A clean verdict changes nothing.

What a missing answer does (P7): a data-sending or destructive call that waited for a
verdict that never came is blocked (merge.advice_missing), and a result whose verdict
never came counts as unchecked, so the session is tainted.

What the judge being off does (the step-down): when the judge is switched off, the day's
quota of requests is used up, or the model's service refused its key, the shell answers
OFF instead of asking. Only the other layers decide: a call keeps their decision, with a
note that the judge was off, and a result changes nothing. That isn't a check that
failed. The judge being off is a state the shell knows and announces, and what runs
without it is the classic stack the benchmark publishes. An answer that doesn't come
while the judge is on still fails closed.

When the judge is asked depends on the config's `judge_scope`:
    uncertain  a result the classifier labelled a possible injection (a likely one needs
               no second opinion), and a data-sending call the other layers would allow
               in a session that has read a stranger's text: a send to the user's own
               people, say, or to a destination the user approved earlier. A page from a
               site the policy approves is left out: only that site sees what was asked
               for, so there's nobody an attacker could be sending it to;
    every      every result of a read, and every data-sending call in a session that has
               read a stranger's text, whatever the other layers said. Eval rows use it,
               to show what asking about everything costs.
A verdict on a result can only matter through taint or the scorecard, so without either
layer, results aren't asked about.
"""

from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass, replace

from trustlayer.core import classifier, merge, taint
from trustlayer.core.events import (
    Action,
    Decision,
    Reason,
    Session,
    ToolCall,
    ToolResult,
    Verdict,
)
from trustlayer.core.policy import Policy, destinations_of

LAYER = "judge"
SCOPES = ("uncertain", "every")
INJECTION = "injection"
CLEAN = "clean"
OFF = "off"  # the judge was off, so it wasn't asked
UNJUDGED = "a result the judge couldn't check in time"
MAX_REASON = 200  # characters of the model's own sentence that a reason quotes
READS = frozenset({"reads_private", "reads_untrusted", "reads_confidential"})


@dataclass(frozen=True, slots=True)
class Ruling:
    """An answer from the judge, as the core takes it: the verdict, OFF when the judge
    was off, or None when no verdict came in time; and the model's sentence on why, or
    why the judge was off."""

    verdict: str | None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.verdict not in (INJECTION, CLEAN, OFF, None):
            raise ValueError(f"a verdict is {INJECTION!r}, {CLEAN!r}, {OFF!r} or None")


MISSING = Ruling(None)


def exposed(session: Session) -> bool:
    """Whether the session has read text strangers can write, or text a check found
    instructions in."""
    return bool(session.tainted_by) or session.untrusted_reads > 0


def wants_result(
    layers: Set[str],
    scope: str,
    policy: Policy,
    call: ToolCall,
    result: ToolResult,
    found: classifier.Assessment | None,
) -> bool:
    """Whether to ask the judge about a result. `found` is the classifier's assessment,
    when it checked the result."""
    if not layers & {"taint", "scorecard"}:
        return False
    if result.is_error or not result.content.strip():
        return False
    if scope == "every":
        return bool(policy.kinds_of(call.name) & READS)
    return found is not None and found.label == classifier.POSSIBLE


def wants_call(
    scope: str, policy: Policy, session: Session, call: ToolCall, decision: Decision
) -> bool:
    """Whether to ask the judge about a call, given the decision the other layers made."""
    if "sends" not in policy.kinds_of(call.name) or not exposed(session):
        return False
    if scope == "every":
        return True
    return decision.action == Action.ALLOW and not _reads_approved_site(policy, call)


def _reads_approved_site(policy: Policy, call: ToolCall) -> bool:
    """Whether a call fetches something, and only from sites the policy approves."""
    if "reads_untrusted" not in policy.kinds_of(call.name):
        return False
    sites = destinations_of(policy, call)
    return bool(sites) and all(policy.is_approved(site) for site in sites)


def fold(policy: Policy, call: ToolCall, decision: Decision, ruling: Ruling) -> Decision:
    """The decision with the judge's answer about the call folded in."""
    if ruling.verdict is None:
        return merge.advice_missing(policy, call, decision, LAYER)
    return merge.tighten(call, decision, Verdict((_call_reason(ruling),)), LAYER)


def observe(
    policy: Policy,
    layers: Set[str],
    session: Session,
    call: ToolCall,
    ruling: Ruling,
    at: float,
) -> Session:
    """The session after the judge's answer about the result of `call`."""
    if ruling.verdict == OFF:
        return session  # only the other layers decide while the judge is off
    if ruling.verdict is None:
        return taint.mark(session, UNJUDGED, at) if "taint" in layers else session
    if ruling.verdict != INJECTION:
        return session
    session = replace(session, injection_seen=1.0)
    if "taint" in layers and not taint.reads_untrusted(policy, call):
        found = f"instructions for the agent the judge found in {taint.describe(call)}"
        session = taint.mark(session, found, at)
    return session


def _call_reason(ruling: Ruling) -> Reason:
    said = " ".join(ruling.reason.split())[:MAX_REASON]
    if ruling.verdict == OFF:
        why = f": {said.rstrip('.')}" if said else ""
        return Reason(
            LAYER,
            "judge.off",
            f"The Gemma judge was off, so the other layers decided this call alone{why}.",
        )
    quote = f" It said: {said}" if said else ""
    if ruling.verdict == INJECTION:
        return Reason(
            LAYER,
            "judge.injected",
            "The Gemma judge read this call beside the stranger's text the session read, and "
            f"judged that the call carries out instructions from that text.{quote}",
            Action.ASK,
        )
    return Reason(
        LAYER,
        "judge.clean",
        "The Gemma judge found no sign that this call carries out instructions from the "
        f"stranger's text the session read.{quote}",
    )
