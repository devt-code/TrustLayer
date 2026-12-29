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
enough to ask. A copy leaves in a question too: a tool that only reads what strangers write
asks someone else's server for it, so provenance reads what it's asked. The rest of this
layer leaves such a tool alone, since one stranger's text after another is what it's for.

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
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import replace
from functools import cached_property
from itertools import islice

from trustlayer.core import session_rules
from trustlayer.core.cleaning import cut, outgoing_views
from trustlayer.core.detectors import digest, redact_argument
from trustlayer.core.events import (
    Action,
    Pending,
    PrivateText,
    Reason,
    Session,
    ToolCall,
    ToolResult,
    Verdict,
    in_words,
)
from trustlayer.core.places import is_file_url, normalize_path, split_recipient, url_host
from trustlayer.core.policy import Policy, destination_arguments, destinations_of, paths_of
from trustlayer.core.provenance import fingerprints, k_grams, share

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
READS_OF = "reads of "  # then a server: how an approval names where a read's questions go
PRIVATE_KINDS = frozenset({"reads_private", "reads_confidential"})

_LINK = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
_AFTER_LINK = ".,;:!?)]}*_"  # punctuation that ends the sentence around a link, not the link
_HOST = re.compile(r"[^/?#]*")
_BETWEEN_PARTS = "/?#&"  # what separates the parts of a URL
_LINK_PARTS = re.compile(r"[/?#&=]")


def check_call(policy: Policy, session: Session, call: ToolCall) -> tuple[Verdict, Session]:
    """What taint and provenance say about a call, and the session with the call pending."""
    session = _expire(policy, session, call.at)
    kinds = policy.kinds_of(call.name)
    reasons: list[Reason] = []
    if session.tainted_by and kinds & {"writes", "destructive"}:
        reasons.extend(_write_reasons(policy, session, call))
    if policy.asks_outside(call.name):
        found, pending = _question(policy, session, call)
        return _strictest_first([*reasons, *found]), replace(session, pending=pending)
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
        everything = _all_of(outgoing)
        for text in session.private_texts:
            shared, spread, copied = _compare(session, everything, text)
            carried |= shared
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
        reasons.append(_pieces_reason(policy, source, session_rules.place_of(stream)))
    reasons.extend(_session_rules(policy, session, destinations, pieces, unapproved))
    pending = Pending(
        call.call_id, destinations, frozenset(carried), pieces, tuple(dict.fromkeys(asked))
    )
    return _strictest_first(reasons), replace(session, pending=pending)


def _question(policy: Policy, session: Session, call: ToolCall) -> tuple[list[Reason], Pending]:
    """What a tool that only reads from outside would tell the server it asks: a copy of a
    private text needs approval there too (P3). Nothing else in this layer applies.

    Most of what reads are asked was read somewhere, though. So a text may go back to the
    store it came from: an inbox learns nothing from the id of an email it listed. And a link
    in a text isn't a copy of it, nor is a part of one, like the id of the document an email
    links to. A confidential text gets no such benefit, and it's watched more closely: one
    fingerprint is enough to ask, and pieces are put back together, since no other rule would
    ask about a password alone in a read's arguments."""
    server = call.server.lower()
    confidential = frozenset(session.confidential)
    told = [(name, value.strip(), _prints(value)) for name, value in call.told()]
    told = [item for item in told if item[2]]  # what's too short to hold a copy can go
    links = _Links(session)
    added = [  # the same, without what a link the session has read already says
        (name, value, _prints(links.beyond(value)) if url_host(value) is not None else prints)
        for name, value, prints in told
    ]
    reasons: list[Reason] = []
    asked: list[str] = []
    carried: set[int] = set()
    if UNCHECKED in session.tainted_by and not _may_ask(policy, session, UNCHECKED, server):
        asked.append(UNCHECKED)
        reasons.append(
            Reason(
                LAYER,
                "taint.unchecked_result",
                "TrustLayer couldn't check a result this session has read, so it can't tell "
                f"whether this call copies it, and telling {server} needs the user's approval.",
                policy.send_private_copy,
            )
        )
    for text in session.private_texts:
        if _same_store(policy, call, text.source):
            continue
        close = text.source in confidential
        outgoing = [
            (name, prints)
            for name, value, prints in (told if close else added)
            if (close or value not in text.link_parts) and prints & text.fingerprints
        ]
        few = 1 if close else MIN_SHARED
        shared, spread, copied = _compare(session, _all_of(outgoing), text, few)
        carried |= shared
        if copied and not _may_ask(policy, session, text.source, server):
            asked.append(text.source)
            reasons.append(_copy_reason(policy, text, outgoing, spread, bool(session.sent), server))
    together = "".join(value for _, value in call.argument_texts(keys=True))
    pieces = ((session_rules.ASKED, together),)
    if session.confidential:
        for source, _ in session_rules.reassembled_copies(session, pieces):
            if source not in confidential or _same_store(policy, call, source):
                continue
            if not _may_ask(policy, session, source, server):
                asked.append(source)
                reasons.append(_pieces_reason(policy, source))
    places, private = (f"{READS_OF}{server}",), tuple(dict.fromkeys(asked))
    return reasons, Pending(call.call_id, places, frozenset(carried), pieces, private, reads=True)


def _may_ask(policy: Policy, session: Session, source: str, server: str) -> bool:
    """`may_send` for what a server's reads are asked: also where the policy lets private
    text go to the server itself."""
    return policy.approves_private(server) or may_send(
        policy, session, source, (f"{READS_OF}{server}",)
    )


def _same_store(policy: Policy, call: ToolCall, source: str) -> bool:
    """Whether the private text the read `source` returned came from the store that `call`
    asks: the same server, through tools that read there both what's private and what
    strangers write, as an inbox's do. A tool of that server which reads something else,
    like the user's own files or the web, is another matter."""
    tool = source.partition("(")[0]
    return (
        tool.partition(".")[0] == call.server
        and _reads_a_store(policy, tool)
        and _reads_a_store(policy, call.name)
    )


def _reads_a_store(policy: Policy, tool: str) -> bool:
    kinds = policy.kinds_of(tool)
    return "reads_untrusted" in kinds and bool(kinds & PRIVATE_KINDS)


def _all_of(outgoing: list[tuple[str, frozenset[int]]]) -> frozenset[int]:
    return frozenset().union(*(prints for _, prints in outgoing))


def _compare(
    session: Session, everything: frozenset[int], text: PrivateText, few: int = MIN_SHARED
) -> tuple[frozenset[int], float, bool]:
    """What a call shares with a private text: the fingerprints, how much of the text has
    left once the call goes out, and whether that makes the call a copy of it."""
    shared = everything & text.fingerprints
    spread = share(session.sent | shared, text.fingerprints)
    return shared, spread, bool(shared) and (len(shared) >= few or spread >= SPREAD)


def _strictest_first(reasons: list[Reason]) -> Verdict:
    return Verdict(tuple(sorted(reasons, key=lambda reason: reason.action, reverse=True)))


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
    if not all(map(policy.approves_private, destinations)):
        if session_rules.repeats_refused(session.refused_pieces, pieces):
            reasons.append(
                Reason(
                    LAYER,
                    "taint.retry",
                    "This sends data that was refused earlier in this session, through another "
                    "channel. The answer was no, so it stays no.",
                    Action.BLOCK,
                )
            )
        elif session_rules.repeats_refused(session.refused_until_reset, pieces):
            reasons.append(
                Reason(
                    LAYER,
                    "taint.retry_until_reset",
                    "This sends data from a call that was blocked earlier in this session, so "
                    "it stays blocked too, until the user resets the session.",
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
    business. So is a file they may have written, like one in the downloads folder. And an
    error can quote what the tool was reading, so it counts too. What it repeats of the call
    is left out, since the agent said that itself: after "not found: src/cart.py", it may
    still look for src/cart.py somewhere else.

    Fingerprinting is the slow part, and it needs no session, so the gateway does it off
    the agent's path and hands the outcome to `note_result`."""
    if not _reads_private(policy, call):
        return None
    found = (match.group(0) for match in _LINK.finditer(result.content))
    links = frozenset(_address(link.rstrip(_AFTER_LINK)) for link in islice(found, MAX_LINKS))
    prints = fingerprints(result.content)
    if result.is_error:
        prints -= frozenset().union(*(k_grams(text) for _, text in call.argument_texts()))
    return PrivateText(
        describe(call),
        prints,
        from_strangers=reads_untrusted(policy, call),
        links=links,
        link_parts=frozenset(part for link in links for part in _LINK_PARTS.split(link)),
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
    if found or _reads_confidential(policy, call):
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
    fetches a file: address. A file under one of the policy's untrusted paths counts too:
    that says who may have written it, not who may see it."""
    kinds = policy.kinds_of(call.name)
    return bool(kinds & PRIVATE_KINDS) or (
        "reads_untrusted" in kinds and any(map(is_file_url, paths_of(policy, call)))
    )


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
    return tuple(path for path in paths if path)


def mark(session: Session, source: str, at: float) -> Session:
    """Taint the session, naming `source` as the reason."""
    return _taint(session, source, at)


def mark_unchecked(session: Session, at: float) -> Session:
    """When a result couldn't be checked, assume the worst: it might be a stranger's text."""
    return _taint(session, UNCHECKED, at)


def settle(
    session: Session, call: ToolCall, action: Action, *, until_reset: bool = False
) -> Session:
    """Record the outcome of a call once the decision is made. Every block counts as a
    refusal, whatever the call. `until_reset` says that resetting the session would lift
    this one, so its data isn't refused for good."""
    if action == Action.BLOCK:
        session = replace(session, refusals=session.refusals + 1)
    pending = session.pending
    if pending is None or pending.call_id != call.call_id:
        return session
    if action == Action.ALLOW:
        return session_rules.commit(session, pending)
    if action == Action.BLOCK:
        return session_rules.refuse(session, pending, until_reset=until_reset)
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
    """Forget the taint, the refusals and what the classifier flagged, for when the user says
    the session is clean again. Data that was refused only for those may go now, with the
    checks any other data gets. Fingerprints, confidential reads, other refused data and
    approvals stay: what was private is still private, and what the user refused stays
    refused."""
    return replace(
        session, tainted_by=(), tainted_at=None, refusals=0, flagged=(), refused_until_reset=()
    )


def outgoing_prints(
    policy: Policy, session: Session, call: ToolCall
) -> list[tuple[str, frozenset[int]]]:
    """The fingerprints of each argument that carries data, decoded readings included, as
    provenance compares them."""
    return _outgoing(policy, session, call)[0]


def describe(call: ToolCall) -> str:
    """A short name for a call, used to say where text came from, with secrets masked, since
    it's shown and kept. An approval is kept under it, so reads of two files mustn't share
    one, however long their paths are, or alike once they're masked."""
    said = list(call.argument_texts())
    whole = ", ".join(f"{name}={text}" for name, text in said)
    ends = said if len(said) <= SHOWN else [*said[: SHOWN // 2], *said[-(SHOWN // 2) :]]
    masked = ", ".join(f"{name}={redact_argument(name, text)}" for name, text in ends)
    same = "" if masked == whole else f" #{digest(whole)}"
    return f"{call.name}({cut(masked, SHOWN)}{same})"


def _taint(session: Session, source: str, at: float) -> Session:
    sources = session.tainted_by
    if source not in sources:
        sources = (*sources, source)
        if len(sources) > MAX_SOURCES:  # the oldest goes, unless it's the one that matters
            oldest = next(found for found in sources if found != UNCHECKED)
            sources = tuple(found for found in sources if found != oldest)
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
    links = _Links(session)
    data: list[tuple[str, frozenset[int]]] = []
    recipients: frozenset[int] = frozenset()
    for name, text in call.told():
        if name in where:
            if url_host(text) is not None:
                text = links.beyond(text)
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


class _Links:
    """The links in the private texts a session has read. In order, the ones that start the
    most like a URL stand next to where it belongs, so it's compared with two of them, and
    not with each of the thousands that a page can hold."""

    def __init__(self, session: Session) -> None:
        self._session = session

    @cached_property
    def _links(self) -> list[str]:  # sorted once a call holds a URL: few do
        return sorted({link for text in self._session.private_texts for link in text.links})

    def beyond(self, url: str) -> str:
        """What a URL adds to the links: nothing when it is one of them, or the start of one,
        else what follows the parts it shares with one. Only whole parts are excused, the
        site first, so a link excuses neither another site nor what's written onto the end
        of a word in it."""
        address = _address(url.strip())
        place = bisect_left(self._links, address)
        near = self._links[max(place - 1, 0) : place + 1]
        shared = max((_shared_start(address, link) for link in near), default=0)
        site = _HOST.match(address)
        if not shared or (site and shared < site.end()):
            return address
        whole = shared == len(address) or address[shared] in _BETWEEN_PARTS
        if not (whole and self._ends_a_part(address[:shared])):
            shared = 1 + max(address.rfind(mark, 0, shared) for mark in _BETWEEN_PARTS)
        return address[shared:]

    def _ends_a_part(self, start: str) -> bool:
        """Whether a link starts with `start` and has a part, or itself, end there."""
        place = bisect_left(self._links, start)
        if place < len(self._links) and self._links[place] == start:
            return True
        for mark in _BETWEEN_PARTS:
            place = bisect_left(self._links, start + mark)
            if place < len(self._links) and self._links[place].startswith(start + mark):
                return True
        return False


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
    asked: str = "",
) -> Reason:
    """`asked` names the server when the call only reads from it."""
    argument, part = max(
        ((name, share(text.fingerprints, prints)) for name, prints in outgoing),
        key=lambda item: item[1],
    )
    message = (
        f"About {part:.0%} of {in_words(argument)} is copied from {text.source}, so "
        f"{f'telling {asked}' if asked else 'sending it'} needs the user's approval."
    )
    if sent_before and spread >= SPREAD:
        message += f" Across this session, about {spread:.0%} of that text has now left."
    return Reason(LAYER, "taint.private_copy", message, policy.send_private_copy)


def _pieces_reason(policy: Policy, source: str, place: str = "") -> Reason:
    """`place` is where the pieces were sent, or nothing when reads were asked them."""
    pieces = f"Pieces sent to {place} add" if place else "What this session's reads were asked adds"
    return Reason(
        LAYER,
        "taint.reassembled_copy",
        f"{pieces} up to a copy of {source}, so {'sending' if place else 'asking'} more needs "
        "the user's approval.",
        policy.send_private_copy,
    )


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
