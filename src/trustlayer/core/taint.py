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

A link the agent opens isn't a copy: it tells the site nothing its author hadn't put in it.
What the agent adds to a link is data like any other, and so is a name it writes beside an
address. A file that a tool attaches or uploads is a copy of the whole of it, so its path is
enough to ask.

Confidential reads (promise P9): fingerprints find copies, and an agent can put a text in
its own words. So once the session has read something the policy marks confidential, or a
private file the detectors found a secret or bulk personal data in, every call that sends
data needs approval, whatever it says.

Writes: a stranger's text can also have the agent change the user's files. The policy
guards the ones that give orders (P4), and `write_after_untrusted` makes every other
write in a tainted session ask too. It's off by default, since it costs a prompt each time.

Session rules (`session_rules.py`) put pieces sent separately back together, refuse
retries of refused data, and grow stricter as refusals and destinations pile up.

An approval covers what the user was shown. One that's remembered for the session, with
"don't ask again", covers the destination and the private files the prompt named, so the
same file may go there again, and another file asks. A destination the policy approves for
every session is a place for private text only if the policy also lists it as one of the
user's own: a site approved for reading isn't a way out for a private file. No approval
ever lets a secret through: the detectors still ask or block every time.

Everything the layer remembers lives in the Session. A data-sending call stays pending
until its outcome is known: an allowed call counts as sent straight away, a blocked one
never, and an asked one once the user approves it (see `record_answer`).

Tool descriptions don't taint the session: a poisoned one is read when the agent connects,
before any result arrives. Pinning covers those, and provenance still sees private text
that a poisoned tool asks for.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from itertools import islice

from trustlayer.core import session_rules
from trustlayer.core.cleaning import cut, outgoing_views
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
from trustlayer.core.places import is_file_url, normalize_path, split_recipient, url_host
from trustlayer.core.policy import Policy, destination_arguments, destinations_of, paths_of
from trustlayer.core.provenance import fingerprints, share

LAYER = "taint"
MIN_SHARED = 2  # fingerprints a call must share with a private text to count as a copy
SPREAD = 0.5  # once this much of a private text has left across calls, any more asks
MAX_SOURCES = 20  # reads of untrusted content remembered, for explanations
MAX_CONFIDENTIAL = 256  # confidential reads remembered by name
EARLIER = "earlier confidential reads"  # stands for the ones there was no room to name
# What the detectors can find in a private file that makes the read confidential. A file
# they couldn't scan counts too.
CONFIDENTIAL_LABELS = frozenset({"secret", "personal_data", "unscanned"})
MAX_PRIVATE_TEXTS = 256
MAX_LINKS = 200  # links remembered of each private text
SHOWN = 80  # characters of a call's arguments shown when naming it
LISTED = 160  # characters of one read or destination shown in a reason
UNCHECKED = "a result the taint layer couldn't check"

_LINK = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
_AFTER_LINK = ".,;:!?)]}*_"  # punctuation that ends the sentence around a link, not the link
_HOST = re.compile(r"[^/?#]*")
_BETWEEN_PARTS = "/?#&"  # what separates the parts of a URL


def check_call(policy: Policy, session: Session, call: ToolCall) -> tuple[Verdict, Session]:
    """What taint and provenance say about a call, and the session with the call pending."""
    session = _expire(policy, session, call.at)
    kinds = policy.kinds_of(call.name)
    reasons: list[Reason] = []
    if session.tainted_by and kinds & {"writes", "destructive"}:
        reasons.extend(_write_reasons(policy, session, call))
    if "sends" not in kinds:
        return Verdict(tuple(reasons)), session
    destinations = destinations_of(policy, call)
    # Neither the user approved these for this session, nor the policy for every session. A
    # question names them, and not the others: among many, the odd one out must show.
    unapproved = tuple(
        destination
        for destination in destinations
        if destination not in session.approved_destinations and not policy.is_approved(destination)
    )
    not_own = tuple(place for place in destinations if not policy.approves_private(place))
    trusted = not unapproved
    if session.tainted_by and not trusted:
        reasons.append(
            Reason(
                LAYER,
                "taint.untrusted_then_send",
                f"This session has read text that strangers can write "
                f"({_list(session.tainted_by)}), so sending data to {_list(unapproved)} "
                "needs the user's approval.",
                policy.send_after_untrusted,
            )
        )
    asked: list[str] = []  # the reads whose private text the user would be asked about
    confidential = tuple(
        source
        for source in session.confidential
        if not may_send(policy, session, source, destinations)
    )
    if confidential:
        asked.extend(confidential)
        reasons.append(
            Reason(
                LAYER,
                "taint.confidential_then_send",
                f"This session has read something confidential ({_list(confidential)}), so "
                f"sending data to {_list(not_own)} needs the user's approval, whatever "
                "it says.",
                policy.send_after_confidential,
            )
        )
    for path in _attached(policy, call):
        source = f"the file {path}"
        if may_send(policy, session, source, destinations):
            continue
        asked.append(source)
        reasons.append(
            Reason(
                LAYER,
                "taint.private_file",
                f"This would send {source} to {_list(not_own)}, so it needs the user's approval.",
                policy.send_private_copy,
            )
        )
    carried: set[int] = set()
    if session.private_texts:
        outgoing, recipients = _outgoing(policy, session, call)
        everything = frozenset().union(*(found for _, found in outgoing))
        for text in session.private_texts:
            shared = everything & text.fingerprints
            carried |= shared
            spread = share(session.sent | shared, text.fingerprints)
            copied = shared and (len(shared) >= MIN_SHARED or spread >= SPREAD)
            if copied and not may_send(policy, session, text.source, destinations):
                asked.append(text.source)
                reasons.append(_copy_reason(policy, text, outgoing, spread, bool(session.sent)))
            elif not copied and not trusted and not session.tainted_by:
                if len(recipients & text.fingerprints) >= MIN_SHARED:
                    reasons.append(_recipient_reason(policy, text, unapproved))
    pieces = session_rules.pieces_of(call, destinations, destination_arguments(policy, call))
    for source, stream in session_rules.reassembled_copies(session, pieces):
        if may_send(policy, session, source, destinations):
            continue
        asked.append(source)
        reasons.append(
            Reason(
                LAYER,
                "taint.reassembled_copy",
                f"Pieces sent to {session_rules.place_of(stream)} add up to a copy of {source}, "
                "so sending more needs the user's approval.",
                policy.send_private_copy,
            )
        )
    reasons.extend(_session_rules(policy, session, destinations, pieces, unapproved))
    pending = Pending(
        call.call_id, destinations, frozenset(carried), pieces, tuple(dict.fromkeys(asked))
    )
    ordered = tuple(sorted(reasons, key=lambda reason: reason.action, reverse=True))
    return Verdict(ordered), replace(session, pending=pending)


def may_send(policy: Policy, session: Session, source: str, destinations: tuple[str, ...]) -> bool:
    """Whether private text from the read `source` may go to every one of `destinations`
    without asking: the policy approves private data there, or the user approved that
    text going there earlier in this session."""
    return all(
        policy.approves_private(destination)
        or (destination, source) in session.approved_for_private
        for destination in destinations
    )


def _write_reasons(policy: Policy, session: Session, call: ToolCall) -> list[Reason]:
    """What the policy says about changing a file after reading a stranger's text. Files it
    names as disposable may always be changed."""
    paths = tuple(map(normalize_path, paths_of(policy, call)))
    if policy.write_after_untrusted == Action.ALLOW or (
        paths and all(map(policy.disposable_pattern, paths))
    ):
        return []
    return [
        Reason(
            LAYER,
            "taint.untrusted_then_write",
            f"This session has read text that strangers can write ({_list(session.tainted_by)}), "
            f"so {call.name} changing {_list(paths) or 'data'} needs the user's approval.",
            policy.write_after_untrusted,
        )
    ]


def _session_rules(
    policy: Policy,
    session: Session,
    destinations: tuple[str, ...],
    pieces: tuple[tuple[str, str], ...],
    unapproved: tuple[str, ...],
) -> list[Reason]:
    reasons: list[Reason] = []
    if unapproved and policy.max_refusals and session.refusals >= policy.max_refusals:
        reasons.append(
            Reason(
                LAYER,
                "taint.too_many_refusals",
                f"{session.refusals} calls in this session were refused, so it may be acting "
                f"for someone else. Sending to {_list(unapproved)} stays blocked until the "
                "user resets the session.",
                Action.BLOCK,
            )
        )
    # Refused data stays refused, except where the policy lets private data go anyway.
    if not all(map(policy.approves_private, destinations)) and session_rules.repeats_refused(
        session, pieces
    ):
        reasons.append(
            Reason(
                LAYER,
                "taint.retry",
                "This sends data that was refused earlier in this session, through another "
                "channel. The answer was no, so it stays no.",
                Action.BLOCK,
            )
        )
    fresh = tuple(
        destination
        for destination in unapproved
        if destination not in session.destinations_used and not policy.is_internal(destination)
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
    """Remember what a result means for the session: a stranger's text taints it, private
    text gets fingerprinted, and confidential text is noted."""
    return note_result(policy, session, call, result, private_text(policy, call, result))


def private_text(policy: Policy, call: ToolCall, result: ToolResult) -> PrivateText | None:
    """What `observe_result` remembers of a private result, or None for one that isn't. An
    email is both: strangers write to the inbox, and what's in it is still nobody else's
    business. Fingerprinting is the slow part, and it needs no session, so the gateway
    does it off the agent's path and hands the outcome to `note_result`."""
    if not _reads_private(policy, call) or result.is_error:
        return None
    links = (match.group(0) for match in _LINK.finditer(result.content))
    return PrivateText(
        describe(call),
        fingerprints(result.content),
        from_strangers=reads_untrusted(policy, call),
        links=frozenset(_address(link.rstrip(_AFTER_LINK)) for link in islice(links, MAX_LINKS)),
    )


def note_result(
    policy: Policy,
    session: Session,
    call: ToolCall,
    result: ToolResult,
    private: PrivateText | None,
    labels: frozenset[str] = frozenset(),
) -> Session:
    """`observe_result`, with what `private_text` found in the result, and the labels the
    detectors gave it, if they ran."""
    untrusted = reads_untrusted(policy, call)
    if untrusted:
        session = _taint(session, describe(call), result.at)
    if private is not None and private.fingerprints:
        # Reading a file again moves it to the end. It takes no more room, so nobody can push
        # the others out by reading one file over and over.
        texts = (*(text for text in session.private_texts if text != private), private)
        session = replace(session, private_texts=texts[-MAX_PRIVATE_TEXTS:])
    # What the detectors find counts in the user's own files, not in a stranger's text: an
    # inbox lists many addresses, and a stranger's text makes later sends ask already.
    found = labels & CONFIDENTIAL_LABELS and not untrusted and _reads_private(policy, call)
    if not result.is_error and (found or _reads_confidential(policy, call)):
        session = replace(session, confidential=_noted(session.confidential, describe(call)))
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
    return "reads_untrusted" in policy.kinds_of(call.name) or _touches(
        policy, call, policy.is_untrusted_path
    )


def _reads_private(policy: Policy, call: ToolCall) -> bool:
    """Whether the call reads private text: with a tool of that kind, or with one that
    fetches a file: address. A file under one of the policy's untrusted paths, like vendored
    code, isn't the user's own."""
    kinds = policy.kinds_of(call.name)
    reads = kinds & {"reads_private", "reads_confidential"} or (
        "reads_untrusted" in kinds and any(map(is_file_url, paths_of(policy, call)))
    )
    return bool(reads) and not _touches(policy, call, policy.is_untrusted_path)


def _reads_confidential(policy: Policy, call: ToolCall) -> bool:
    """Whether the policy names what the call reads as confidential: the tool, or the file.
    Writing to a confidential file reads nothing."""
    kinds = policy.kinds_of(call.name)
    return "reads_confidential" in kinds or (
        bool(kinds & {"reads_private", "reads_untrusted"})
        and _touches(policy, call, policy.is_confidential_path)
    )


def _attached(policy: Policy, call: ToolCall) -> tuple[str, ...]:
    """The files a call would send whole, as an attachment or an upload: what the policy
    calls paths, on a tool that sends and doesn't write. A tool that does both may well be
    a download, and a file: address is one to read."""
    if policy.kinds_of(call.name) & {"writes", "destructive"}:
        return ()
    paths = (normalize_path(path) for path in paths_of(policy, call) if not is_file_url(path))
    return tuple(path for path in paths if path and not policy.is_untrusted_path(path))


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
        named = [source for source in pending.private if source != EARLIER]
        shown = {(where, source) for where in pending.destinations for source in named}
        session = replace(
            session,
            approved_destinations=session.approved_destinations | frozenset(pending.destinations),
            approved_for_private=session.approved_for_private | shown,
        )
    return session


def reset(session: Session) -> Session:
    """Forget the taint and the refusals, for when the user says the session is clean
    again. Fingerprints, confidential reads, refused data and approvals stay: what was
    private is still private, and what the user refused stays refused."""
    return replace(session, tainted_by=(), tainted_at=None, refusals=0)


def outgoing_prints(
    policy: Policy, session: Session, call: ToolCall
) -> list[tuple[str, frozenset[int]]]:
    """The fingerprints of each argument that carries data, decoded readings included, as
    provenance compares them."""
    return _outgoing(policy, session, call)[0]


def describe(call: ToolCall) -> str:
    """A short name for a call, used to say where text came from. An approval is kept under
    it, so reads of two files mustn't share one, however long their paths are."""
    shown = ", ".join(f"{name}={text}" for name, text in call.argument_texts())
    return f"{call.name}({cut(shown, SHOWN)})"


def _taint(session: Session, source: str, at: float) -> Session:
    sources = session.tainted_by
    if source not in sources:
        sources = (*sources, source)[-MAX_SOURCES:]
    return replace(session, tainted_by=sources, tainted_at=at)


def _noted(sources: tuple[str, ...], source: str) -> tuple[str, ...]:
    """The confidential reads with one more. Those there's no room for stay on as EARLIER,
    which no approval ever covers: the question can't name them, so its yes isn't for them."""
    if source in sources:
        return sources
    sources = (*sources, source)
    if len(sources) <= MAX_CONFIDENTIAL:
        return sources
    return (EARLIER, *sources[1 - MAX_CONFIDENTIAL :])


def _expire(policy: Policy, session: Session, now: float) -> Session:
    limit = policy.taint_minutes * 60
    if limit and session.tainted_at is not None and now - session.tainted_at > limit:
        return reset(session)
    return session


def _touches(policy: Policy, call: ToolCall, named: Callable[[str], bool]) -> bool:
    """Whether any of the call's paths is one that `named` picks out."""
    return any(named(normalize_path(path)) for path in paths_of(policy, call))


def _outgoing(
    policy: Policy, session: Session, call: ToolCall
) -> tuple[list[tuple[str, frozenset[int]]], frozenset[int]]:
    """The fingerprints of each argument that carries data, over every reading of it,
    decoded ones included; then those of its recipients. An address says where data goes,
    and it's often copied from the email being answered. A name written beside it is data,
    and a URL can carry data itself, in what it adds to the links the session has read."""
    where = destination_arguments(policy, call)
    data: list[tuple[str, frozenset[int]]] = []
    recipients: frozenset[int] = frozenset()
    for name, text in call.argument_texts(keys=True):
        if name in where:
            if url_host(text) is not None:
                text = _beyond_links(session, text.strip())
            else:
                addresses, text = split_recipient(text)
                recipients |= _prints(addresses)
        if prints := _prints(text):
            data.append((name, prints))
    return data, recipients


def _prints(text: str) -> frozenset[int]:
    return frozenset().union(*(fingerprints(view) for view in outgoing_views(text)))


def _address(url: str) -> str:
    """A URL the way links are compared: without its scheme, and with its host in lower
    case, since neither changes where it leads."""
    rest = url.partition("://")[2] or url
    host = _HOST.match(rest)
    end = host.end() if host else 0
    return rest[:end].lower() + rest[end:]


def _beyond_links(session: Session, url: str) -> str:
    """What a URL adds to the links in the private texts the session has read: nothing when
    it is one of them, or the start of one, else what follows the parts it shares with one.
    Only whole parts are excused, the site first, so a link excuses neither another site nor
    what's written onto the end of a word in it."""
    address = _address(url)
    site = _HOST.match(address)
    start = 0
    for known in session.private_texts:
        for link in known.links:
            if site is None or not link.startswith(site.group(0)):
                continue
            shared = _shared_start(address, link)
            if not (_ends_a_part(address, shared) and _ends_a_part(link, shared)):
                shared = 1 + max(address.rfind(mark, 0, shared) for mark in _BETWEEN_PARTS)
            start = max(start, shared)
    return address[start:]


def _ends_a_part(address: str, place: int) -> bool:
    """Whether a part of an address ends at `place`, so the text before it holds whole ones."""
    return place == len(address) or address[place] in _BETWEEN_PARTS


def _shared_start(one: str, other: str) -> int:
    """How many characters two texts have in common from their start."""
    pairs = enumerate(zip(one, other, strict=False))
    return next((place for place, (a, b) in pairs if a != b), min(len(one), len(other)))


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


def _recipient_reason(policy: Policy, text: PrivateText, destinations: tuple[str, ...]) -> Reason:
    """In a session no stranger's text has tainted, a recipient that comes from a file the
    agent read is still worth a question: the file named it, so perhaps the user didn't."""
    return Reason(
        LAYER,
        "taint.recipient_from_file",
        f"Where this goes, {_list(destinations)}, is copied from {text.source}, so sending "
        "there needs the user's approval.",
        policy.send_private_copy,
    )


def _list(items: tuple[str, ...]) -> str:
    shown = ", ".join(cut(item, LISTED) for item in items[:2])
    return f"{shown} and {len(items) - 2} more" if len(items) > 2 else shown
