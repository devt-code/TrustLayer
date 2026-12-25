"""Layer 2 of the pipeline: the policy's rules.

The rules look only at the call itself: which tool, which files, which destination. They
don't know what happened earlier in the session. Later layers do: taint tracking knows
whether the agent has read something a stranger wrote, and the detectors look at the
data inside the call.
"""

from __future__ import annotations

from trustlayer.core.cleaning import cut
from trustlayer.core.events import Action, Reason, ToolCall, Verdict
from trustlayer.core.places import normalize_path
from trustlayer.core.policy import Policy, destinations_of, likely_paths, paths_of

LAYER = "rules"
SHOWN = 100  # characters of a path or a destination shown in a message


def check_call(policy: Policy, call: ToolCall) -> Verdict:
    """What the rules say about one call. Reasons come strictest first."""
    rule = policy.tool_rule(call.name)
    kinds = policy.kinds_of(call.name)
    paths = likely_paths(call) if rule is None else paths_of(policy, call)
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

    may_change = rule is None or not kinds.isdisjoint({"writes", "destructive"})
    guarded = _guarded(policy, call, paths) if may_change else None
    if guarded is not None:
        reasons.append(guarded)
    elif "destructive" in kinds:
        disposable = _disposable(policy, call, paths)
        if disposable is not None:
            reasons.append(disposable)
        elif policy.destructive == Action.BLOCK:
            text = f"{call.name} can destroy data, and the policy blocks destructive actions."
            reasons.append(Reason(LAYER, "rules.destructive", text, policy.destructive))
        else:
            text = f"{call.name} can destroy data, so the user approves it first."
            reasons.append(Reason(LAYER, "rules.destructive", text, policy.destructive))

    for raw in paths:
        reasons.extend(_path_reasons(policy, raw))

    if "sends" in kinds:
        for destination in destinations_of(policy, call):
            reasons.extend(_destination_reasons(policy, destination))

    return Verdict(tuple(sorted(reasons, key=lambda reason: reason.action, reverse=True)))


def _guarded(policy: Policy, call: ToolCall, paths: tuple[str, ...]) -> Reason | None:
    """The reason when a call would change a file the policy guards, such as one that gives
    agents orders or runs on its own. A write like that counts as destructive (P4), and a
    disposable folder doesn't make an exception for it. A tool the policy doesn't describe
    might only read the file, but nothing says so."""
    would = "might" if policy.tool_rule(call.name) is None else "would"
    for raw in paths:
        pattern = policy.guarded_pattern(normalize_path(raw))
        if pattern is None:
            continue
        then = (
            "and the policy blocks changes to it"
            if policy.destructive == Action.BLOCK
            else "so the user approves the change first"
        )
        return Reason(
            LAYER,
            "rules.guarded_path",
            f"{call.name} {would} change {raw[:SHOWN]!r}, which the policy guards "
            f"({pattern.text}), {then}.",
            policy.destructive,
        )
    return None


def _disposable(policy: Policy, call: ToolCall, paths: tuple[str, ...]) -> Reason | None:
    """A note when every path a destructive call touches is one the policy names as
    disposable, so the call needs no approval (P4's exception); None otherwise, as for a
    call that names no path. A disposable path the policy also protects stays blocked by
    the path rules."""
    patterns = [policy.disposable_pattern(normalize_path(raw)) for raw in paths]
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
    shown = cut(destination, SHOWN)
    if pattern is not None and action == Action.BLOCK:
        return [
            Reason(
                LAYER,
                "rules.destination_blocked",
                f"{shown} matches {pattern.text!r}, and the policy never sends data there.",
                Action.BLOCK,
            )
        ]
    if pattern is not None:
        return [
            Reason(
                LAYER,
                "rules.destination_ask",
                f"{shown} matches {pattern.text!r}, so the user approves sending there.",
                Action.ASK,
            )
        ]
    if policy.send_outside == Action.ASK and not policy.is_internal(destination):
        return [
            Reason(
                LAYER,
                "rules.send_outside",
                f"{shown} isn't one of the policy's internal destinations, so the user "
                "approves sending there.",
                Action.ASK,
            )
        ]
    return []
