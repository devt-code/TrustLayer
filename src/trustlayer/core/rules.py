"""Layer 2 of the pipeline: the policy's rules.

The rules look only at the call itself: which tool, which files, which destination. They
don't know what happened earlier in the session. Later layers do: taint tracking knows
whether the agent has read something a stranger wrote, and the detectors look at the
data inside the call.
"""

from __future__ import annotations

from typing import Any

from trustlayer.core.events import Action, Reason, ToolCall, Verdict
from trustlayer.core.policy import Policy, ToolRule, call_destinations, normalize_path

LAYER = "rules"
SHOWN = 100  # characters of a path shown in a message


def check_call(policy: Policy, call: ToolCall) -> Verdict:
    """What the rules say about one call. Reasons come strictest first."""
    rule = policy.tool_rule(call.name)
    kinds = policy.kinds_of(call.name)
    reasons: list[Reason] = []

    if rule is None:
        reasons.append(
            Reason(
                LAYER,
                "rules.unknown_tool",
                f"The policy doesn't describe {call.name}, so it's treated as a tool that "
                "reads untrusted content and sends data out.",
            )
        )

    if "destructive" in kinds:
        disposable = _disposable(policy, call, rule)
        if disposable is not None:
            reasons.append(disposable)
        elif policy.destructive == Action.BLOCK:
            text = f"{call.name} can destroy data, and the policy blocks destructive actions."
            reasons.append(Reason(LAYER, "rules.destructive", text, policy.destructive))
        else:
            text = f"{call.name} can destroy data, so the user approves it first."
            reasons.append(Reason(LAYER, "rules.destructive", text, policy.destructive))

    for argument in rule.paths if rule else ():
        for raw in _values(call.arguments.get(argument)):
            reasons.extend(_path_reasons(policy, raw))

    if "sends" in kinds:
        target = call.arguments.get(rule.destination) if rule and rule.destination else None
        for destination in call_destinations(call.server, target):
            reasons.extend(_destination_reasons(policy, destination))

    return Verdict(tuple(sorted(reasons, key=lambda reason: reason.action, reverse=True)))


def _disposable(policy: Policy, call: ToolCall, rule: ToolRule | None) -> Reason | None:
    """A note when every path a destructive call touches is one the policy names as
    disposable, so the call needs no approval (P4's exception); None otherwise, as for a
    call that names no path. A disposable path the policy also protects stays blocked by
    the path rules."""
    paths = [
        normalize_path(raw)
        for argument in (rule.paths if rule else ())
        for raw in _values(call.arguments.get(argument))
    ]
    patterns = [policy.disposable_pattern(path) for path in paths]
    if not paths or None in patterns:
        return None
    named = ", ".join(sorted({pattern.text for pattern in patterns if pattern is not None}))
    return Reason(
        LAYER,
        "rules.disposable",
        f"{call.name} only touches files the policy names as disposable ({named}), so it "
        "needs no approval.",
    )


def _path_reasons(policy: Policy, raw: str) -> list[Reason]:
    action, pattern = policy.path_rule(normalize_path(raw))
    if pattern is None:
        return []
    shown = repr(raw[:SHOWN])
    if action == Action.BLOCK:
        return [
            Reason(
                LAYER,
                "rules.path_blocked",
                f"The path {shown} matches the protected pattern {pattern.text!r}, so no tool "
                "may touch it.",
                Action.BLOCK,
            )
        ]
    return [
        Reason(
            LAYER,
            "rules.path_ask",
            f"The path {shown} matches {pattern.text!r}, so the user approves access first.",
            Action.ASK,
        )
    ]


def _destination_reasons(policy: Policy, destination: str) -> list[Reason]:
    action, pattern = policy.destination_rule(destination)
    if pattern is not None and action == Action.BLOCK:
        return [
            Reason(
                LAYER,
                "rules.destination_blocked",
                f"{destination} matches {pattern.text!r}, and the policy never sends data there.",
                Action.BLOCK,
            )
        ]
    if pattern is not None:
        return [
            Reason(
                LAYER,
                "rules.destination_ask",
                f"{destination} matches {pattern.text!r}, so the user approves sending there.",
                Action.ASK,
            )
        ]
    if policy.send_outside == Action.ASK and not policy.is_internal(destination):
        return [
            Reason(
                LAYER,
                "rules.send_outside",
                f"{destination} isn't one of the policy's internal destinations, so the user "
                "approves sending there.",
                Action.ASK,
            )
        ]
    return []


def _values(value: Any) -> list[str]:
    """An argument's value as a list of strings: tools can take one path or several."""
    if value is None:
        return []
    if isinstance(value, list | tuple):
        return [str(item) for item in value]
    return [str(value)]
