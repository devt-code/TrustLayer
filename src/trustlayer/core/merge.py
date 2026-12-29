"""How advice from the models joins a decision: the one-way merge (promise P6).

The deterministic layers decide first. Advice from the classic ML models (the injection
classifier and the risk scorecard) and from the Gemma judge can only make that decision
stricter, never looser. And the judge on its own can raise a call to ask, never to block.
So fooling a model gains an attacker nothing: the worst a fooled model can do is fail to
add a prompt, or a block where there would have been one.

When advice that a data-sending or destructive call waits for never arrives, the call
fails closed and is blocked (promise P7). Reads never wait for advice.

The judge's answers join through here. The classifier and the scorecard run inside the
engine, which adds their reasons to the others and takes the strictest, so they can't loosen
a decision either. The promise tests check both.
"""

from __future__ import annotations

from dataclasses import replace

from trustlayer.core import messages
from trustlayer.core.events import Action, Decision, Reason, ToolCall, Verdict, strictest
from trustlayer.core.policy import Policy

# The strictest answer each advisor may give on its own.
CEILINGS: dict[str, Action] = {
    "classifier": Action.BLOCK,
    "scorecard": Action.BLOCK,
    "judge": Action.ASK,
}


def tighten(call: ToolCall, decision: Decision, advice: Verdict, advisor: str) -> Decision:
    """Fold an advisor's verdict into a decision. The result is never looser than the
    decision, and never stricter than the advisor's ceiling allows on its own."""
    if advisor not in CEILINGS:
        raise ValueError(f"unknown advisor {advisor!r}; advisors are {', '.join(CEILINGS)}")
    ceiling = CEILINGS[advisor]
    capped: list[Reason] = []
    for reason in advice.reasons:
        if reason.action > ceiling:
            note = f"{reason.message} The {advisor} alone can ask, but never block."
            reason = replace(reason, action=ceiling, message=note)
        capped.append(reason)
    action = strictest(decision.action, *(reason.action for reason in capped))
    reasons = tuple(
        sorted((*decision.reasons, *capped), key=lambda reason: reason.action, reverse=True)
    )
    return Decision(action, reasons, _message(call, action, reasons), decision.signals)


def advice_missing(policy: Policy, call: ToolCall, decision: Decision, advisor: str) -> Decision:
    """The decision when advice the call waited for didn't come in time: blocked if the
    call sends data or can destroy it, unchanged if it only reads."""
    if not policy.kinds_of(call.name) & {"sends", "destructive"}:
        return decision  # reads never wait for advice
    reason = Reason(
        advisor,
        "engine.advice_missing",
        f"The {advisor} didn't answer in time, so this data-sending or destructive call is "
        "blocked.",
        Action.BLOCK,
    )
    reasons = (reason, *decision.reasons)
    return Decision(Action.BLOCK, reasons, messages.blocked(call, reasons), decision.signals)


def _message(call: ToolCall, action: Action, reasons: tuple[Reason, ...]) -> str:
    if action == Action.BLOCK:
        return messages.blocked(call, reasons)
    if action == Action.ASK:
        return messages.approval_prompt(call, reasons)
    return ""
