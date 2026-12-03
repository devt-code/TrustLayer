"""Layer 4 of the pipeline: taint and provenance. Session rules join them in a later step.

Taint (promise P2): once the session has read something strangers can write, such as an
issue, an email, a web page or a vendored file, every call that sends data needs the
user's approval, unless the user already approved that destination in this session. From
that point on the agent may be following the stranger's instructions instead of the
user's, so its own judgement no longer counts.

Provenance (promise P3): private text is fingerprinted when a tool reads it. A call that
would send a copy of it needs approval too, even when the copy holds nothing the
detectors would recognize, like a codename or a customer's notes. Copies are added up
across calls, so a text sent out a piece at a time is noticed once enough of it has left.

A destination the user approved for the session, with "don't ask again", is trusted by
both checks after that. It never lets a secret through: the detectors still ask or block
every time.

Everything the layer remembers lives in the Session. A data-sending call stays pending
until its outcome is known: an allowed call counts as sent straight away, a blocked one
never, and an asked one once the user approves it (see `record_answer`).

Tool descriptions don't taint the session: a poisoned one is read when the agent connects,
before any result arrives. Pinning, in a later step, covers those, and provenance still
sees private text that a poisoned tool asks for.
"""

from __future__ import annotations

from dataclasses import replace

from trustlayer.core.cleaning import scan_views
from trustlayer.core.events import (
    Action,
    Pending,
    PrivateText,
    Reason,
    Session,
    ToolCall,
    ToolResult,
    Verdict,
)
from trustlayer.core.policy import Policy, call_destinations, normalize_path
from trustlayer.core.provenance import fingerprints, share

LAYER = "taint"
MIN_SHARED = 2  # fingerprints a call must share with a private text to count as a copy
SPREAD = 0.5  # once this much of a private text has left across calls, any more asks
MAX_SOURCES = 20  # reads of untrusted content remembered, for explanations
MAX_PRIVATE_TEXTS = 256
SHOWN = 80  # characters of a call's arguments shown when naming it
UNCHECKED = "a result the taint layer couldn't check"


def check_call(policy: Policy, session: Session, call: ToolCall) -> tuple[Verdict, Session]:
    """What taint and provenance say about a call, and the session with the call pending."""
    session = _expire(policy, session, call.at)
    if "sends" not in policy.kinds_of(call.name):
        return Verdict(), session
    destinations = _destinations(policy, call)
    trusted = all(destination in session.approved_destinations for destination in destinations)
    reasons: list[Reason] = []
    if session.tainted_by and not trusted:
        reasons.append(
            Reason(
                LAYER,
                "taint.untrusted_then_send",
                f"This session has read text that strangers can write "
                f"({_list(session.tainted_by)}), so sending data to {_list(destinations)} "
                "needs the user's approval.",
                policy.send_after_untrusted,
            )
        )
    carried: set[int] = set()
    if session.private_texts:
        outgoing = _outgoing(call)
        everything = frozenset().union(*(found for _, found in outgoing))
        for text in session.private_texts:
            shared = everything & text.fingerprints
            if not shared:
                continue
            carried |= shared
            spread = share(session.sent | shared, text.fingerprints)
            if trusted or (len(shared) < MIN_SHARED and spread < SPREAD):
                continue
            reasons.append(_copy_reason(policy, text, outgoing, spread, bool(session.sent)))
    pending = Pending(call.call_id, destinations, frozenset(carried))
    ordered = tuple(sorted(reasons, key=lambda reason: reason.action, reverse=True))
    return Verdict(ordered), replace(session, pending=pending)


def observe_result(policy: Policy, session: Session, call: ToolCall, result: ToolResult) -> Session:
    """Remember what a result means for the session: a stranger's text taints it, and
    private text gets fingerprinted."""
    kinds = policy.kinds_of(call.name)
    if "reads_untrusted" in kinds or _reads_untrusted_path(policy, call):
        return _taint(session, describe(call), result.at)
    if "reads_private" in kinds and not result.is_error:
        found = fingerprints(result.content)
        if found:
            texts = (*session.private_texts, PrivateText(describe(call), found))
            return replace(session, private_texts=texts[-MAX_PRIVATE_TEXTS:])
    return session


def mark_unchecked(session: Session, at: float) -> Session:
    """When a result couldn't be checked, assume the worst: it might be a stranger's text."""
    return _taint(session, UNCHECKED, at)


def settle(session: Session, call: ToolCall, action: Action) -> Session:
    """Record the outcome of a call once the decision is made."""
    pending = session.pending
    if pending is None or pending.call_id != call.call_id:
        return session
    if action == Action.ALLOW:
        return replace(session, sent=session.sent | pending.fingerprints, pending=None)
    if action == Action.BLOCK:
        return replace(session, pending=None)
    return session  # ask: wait for the user's answer


def record_answer(session: Session, call: ToolCall, *, approved: bool, remember: bool) -> Session:
    """Record the user's answer to an approval prompt for `call`."""
    pending = session.pending
    if pending is None or pending.call_id != call.call_id:
        return session
    if not approved:
        return replace(session, pending=None)
    approved_destinations = session.approved_destinations
    if remember:
        approved_destinations = approved_destinations | frozenset(pending.destinations)
    return replace(
        session,
        sent=session.sent | pending.fingerprints,
        approved_destinations=approved_destinations,
        pending=None,
    )


def reset(session: Session) -> Session:
    """Forget the taint, for when the user says the session is clean again. Fingerprints
    and approvals stay: what was private is still private."""
    return replace(session, tainted_by=(), tainted_at=None)


def describe(call: ToolCall) -> str:
    """A short name for a call, used to say where text came from."""
    shown = ", ".join(f"{name}={text}" for name, text in call.argument_texts())
    if len(shown) > SHOWN:
        shown = shown[: SHOWN - 1] + "…"
    return f"{call.name}({shown})"


def _taint(session: Session, source: str, at: float) -> Session:
    sources = session.tainted_by
    if source not in sources:
        sources = (*sources, source)[-MAX_SOURCES:]
    return replace(session, tainted_by=sources, tainted_at=at)


def _expire(policy: Policy, session: Session, now: float) -> Session:
    limit = policy.taint_minutes * 60
    if limit and session.tainted_at is not None and now - session.tainted_at > limit:
        return reset(session)
    return session


def _destinations(policy: Policy, call: ToolCall) -> tuple[str, ...]:
    rule = policy.tool_rule(call.name)
    target = call.arguments.get(rule.destination) if rule and rule.destination else None
    return call_destinations(call.server, target)


def _reads_untrusted_path(policy: Policy, call: ToolCall) -> bool:
    rule = policy.tool_rule(call.name)
    if rule is None or not policy.untrusted_paths:
        return False
    return any(
        policy.is_untrusted_path(normalize_path(text))
        for name, text in call.argument_texts()
        if name in rule.paths
    )


def _outgoing(call: ToolCall) -> list[tuple[str, frozenset[int]]]:
    """Each argument's fingerprints, over every reading of it, decoded ones included."""
    found = []
    for name, text in call.argument_texts():
        prints = frozenset().union(*(fingerprints(view) for view in scan_views(text)))
        if prints:
            found.append((name, prints))
    return found


def _copy_reason(
    policy: Policy,
    text: PrivateText,
    outgoing: list[tuple[str, frozenset[int]]],
    spread: float,
    sent_before: bool,
) -> Reason:
    argument, part = max(
        ((name, share(text.fingerprints, prints)) for name, prints in outgoing),
        key=lambda item: item[1],
    )
    message = (
        f"About {part:.0%} of the {argument!r} argument is copied from {text.source}, so "
        "sending it needs the user's approval."
    )
    if sent_before and spread >= SPREAD:
        message += f" Across this session, about {spread:.0%} of that text has now left."
    return Reason(LAYER, "taint.private_copy", message, policy.send_private_copy)


def _list(items: tuple[str, ...]) -> str:
    shown = ", ".join(items[:2])
    return f"{shown} and {len(items) - 2} more" if len(items) > 2 else shown
