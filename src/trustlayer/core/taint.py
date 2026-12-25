"""Layer 4 of the pipeline: taint, provenance and the session rules.

Taint (promise P2): once the session has read something strangers can write, such as an
issue, an email, a web page or a vendored file, every call that sends data needs the
user's approval, unless the user already approved that destination in this session. From
that point on the agent may be following the stranger's instructions instead of the
user's, so its own judgement no longer counts.

Provenance (promise P3): private text is fingerprinted when a tool reads it. A call that
would send a copy of it needs approval too, even when the copy holds nothing the
detectors would recognize, like a codename or a customer's notes. Copies are added up
across calls, so a text sent out a piece at a time is noticed once enough of it has left.

Session rules (`session_rules.py`) put pieces sent separately back together, refuse
retries of refused data, and grow stricter as refusals and destinations pile up.

A destination the user approved for the session, with "don't ask again", is trusted by
all of these after that. It never lets a secret through: the detectors still ask or block
every time.

Everything the layer remembers lives in the Session. A data-sending call stays pending
until its outcome is known: an allowed call counts as sent straight away, a blocked one
never, and an asked one once the user approves it (see `record_answer`).

Tool descriptions don't taint the session: a poisoned one is read when the agent connects,
before any result arrives. Pinning covers those, and provenance still sees private text
that a poisoned tool asks for.
"""

from __future__ import annotations

from dataclasses import replace

from trustlayer.core import session_rules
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
    rule = policy.tool_rule(call.name)
    destinations = _destinations(policy, call)
    # Approved by the user for this session, or by the policy for every session.
    trusted = all(
        destination in session.approved_destinations or policy.is_approved(destination)
        for destination in destinations
    )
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
    pieces = session_rules.pieces_of(call, destinations, rule.destination if rule else None)
    reasons.extend(_session_rules(policy, session, destinations, pieces, trusted))
    pending = Pending(call.call_id, destinations, frozenset(carried), pieces)
    ordered = tuple(sorted(reasons, key=lambda reason: reason.action, reverse=True))
    return Verdict(ordered), replace(session, pending=pending)


def _session_rules(
    policy: Policy,
    session: Session,
    destinations: tuple[str, ...],
    pieces: tuple[tuple[str, str], ...],
    trusted: bool,
) -> list[Reason]:
    reasons: list[Reason] = []
    if not trusted and policy.max_refusals and session.refusals >= policy.max_refusals:
        reasons.append(
            Reason(
                LAYER,
                "taint.too_many_refusals",
                f"{session.refusals} calls in this session were refused, so it may be acting "
                f"for someone else. Sending to {_list(destinations)} stays blocked until the "
                "user resets the session.",
                Action.BLOCK,
            )
        )
    if not trusted and session_rules.repeats_refused(session, pieces):
        reasons.append(
            Reason(
                LAYER,
                "taint.retry",
                "This sends data that was refused earlier in this session, through another "
                "channel. The answer was no, so it stays no.",
                Action.BLOCK,
            )
        )
    if not trusted:
        for source, stream in session_rules.reassembled_copies(session, pieces):
            reasons.append(
                Reason(
                    LAYER,
                    "taint.reassembled_copy",
                    f"Pieces sent to {stream.split('|', 1)[0]} add up to a copy of {source}, "
                    "so sending more needs the user's approval.",
                    policy.send_private_copy,
                )
            )
    fresh = tuple(
        destination
        for destination in destinations
        if destination not in session.destinations_used
        and destination not in session.approved_destinations
        and not policy.is_approved(destination)
        and not policy.is_internal(destination)
    )
    if (
        policy.max_destinations
        and fresh
        and len(session.destinations_used) >= policy.max_destinations
    ):
        reasons.append(
            Reason(
                LAYER,
                "taint.many_destinations",
                f"Data from this session has already gone to {len(session.destinations_used)} "
                f"places, and {_list(fresh)} would be one more, so the user approves it first.",
                Action.ASK,
            )
        )
    return reasons


def observe_result(policy: Policy, session: Session, call: ToolCall, result: ToolResult) -> Session:
    """Remember what a result means for the session: a stranger's text taints it, and
    private text gets fingerprinted."""
    return note_result(policy, session, call, result, result_prints(policy, call, result))


def result_prints(policy: Policy, call: ToolCall, result: ToolResult) -> frozenset[int] | None:
    """The fingerprints `observe_result` keeps of a result: its private text's, or None for
    a result it doesn't fingerprint. That's the slow part, and it needs no session, so the
    gateway finds them off the agent's path and hands them to `note_result`."""
    if reads_untrusted(policy, call):
        return None
    if "reads_private" in policy.kinds_of(call.name) and not result.is_error:
        return fingerprints(result.content)
    return None


def note_result(
    policy: Policy,
    session: Session,
    call: ToolCall,
    result: ToolResult,
    prints: frozenset[int] | None,
) -> Session:
    """`observe_result`, with the result's fingerprints already found by `result_prints`."""
    if reads_untrusted(policy, call):
        return _taint(session, describe(call), result.at)
    if prints:
        texts = (*session.private_texts, PrivateText(describe(call), prints))
        return replace(session, private_texts=texts[-MAX_PRIVATE_TEXTS:])
    return session


def observe_injection(policy: Policy, session: Session, call: ToolCall, at: float) -> Session:
    """Taint the session for a result the classifier found likely to hold an injection,
    unless reading it tainted the session already. This is how a planted instruction in
    the user's own files makes later sends ask too. It only ever adds taint (P6)."""
    if reads_untrusted(policy, call):
        return session
    return _taint(session, f"a likely injection in {describe(call)}", at)


def reads_untrusted(policy: Policy, call: ToolCall) -> bool:
    """Whether the call reads text that strangers can write: a tool of that kind, or a
    file under one of the policy's untrusted paths."""
    return "reads_untrusted" in policy.kinds_of(call.name) or _reads_untrusted_path(policy, call)


def mark(session: Session, source: str, at: float) -> Session:
    """Taint the session, naming `source` as the reason."""
    return _taint(session, source, at)


def mark_unchecked(session: Session, at: float) -> Session:
    """When a result couldn't be checked, assume the worst: it might be a stranger's text."""
    return _taint(session, UNCHECKED, at)


def settle(session: Session, call: ToolCall, action: Action) -> Session:
    """Record the outcome of a call once the decision is made. Every block counts as a
    refusal, whatever the call."""
    if action == Action.BLOCK:
        session = replace(session, refusals=session.refusals + 1)
    pending = session.pending
    if pending is None or pending.call_id != call.call_id:
        return session
    if action == Action.ALLOW:
        return session_rules.commit(session, pending)
    if action == Action.BLOCK:
        return session_rules.refuse(session, pending)
    return session  # ask: wait for the user's answer


def record_answer(session: Session, call: ToolCall, *, approved: bool, remember: bool) -> Session:
    """Record the user's answer to an approval prompt for `call`. A no counts as a
    refusal, whatever the call."""
    pending = session.pending
    ours = pending is not None and pending.call_id == call.call_id
    if not approved:
        session = replace(session, refusals=session.refusals + 1)
        return session_rules.refuse(session, pending) if ours and pending else session
    if not ours or pending is None:
        return session
    session = session_rules.commit(session, pending)
    if remember:
        trusted = session.approved_destinations | frozenset(pending.destinations)
        session = replace(session, approved_destinations=trusted)
    return session


def reset(session: Session) -> Session:
    """Forget the taint and the refusals, for when the user says the session is clean
    again. Fingerprints, refused data and approvals stay: what was private is still
    private, and what the user refused stays refused."""
    return replace(session, tainted_by=(), tainted_at=None, refusals=0)


def destinations_of(policy: Policy, call: ToolCall) -> tuple[str, ...]:
    """Where a call sends data, as taint names destinations."""
    return _destinations(policy, call)


def outgoing_prints(call: ToolCall) -> list[tuple[str, frozenset[int]]]:
    """Each argument's fingerprints, decoded readings included, as provenance compares them."""
    return _outgoing(call)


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
