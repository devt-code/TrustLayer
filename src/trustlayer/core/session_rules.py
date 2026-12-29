"""Session rules: checks that only make sense across a whole session.

They run in layer 4 with taint and provenance, and use only what the session remembers:

- Slow leaks: data sent in small pieces is put back together. Pieces are grouped by
  destination and by the part of the call they travel in: an argument, or one query
  parameter or one folder of a URL. The reassembled text is compared with private texts,
  just like a copy in a single call, so a secret sent a few characters per request is
  caught once enough of it has gone out. What reads ask of someone else's servers is one
  group, compared with the confidential texts alone.
- Retries: data from a refused send is remembered, and sending it again through another
  channel is blocked. The user already said no. When only something that a reset forgets
  stood in the way, like too many refusals, that lasts until the user resets the session.
- Refusals: after `max_refusals` refused calls, the session may be acting for someone
  else, so sends to destinations the user hasn't approved are blocked.
- Many destinations: once data has gone to `max_destinations` different places, each new
  one needs the user's approval.

These are plain counters and memories. The plan rules out session-level ML until real
usage data exists.
"""

from __future__ import annotations

import re
from dataclasses import replace

from trustlayer.core.cleaning import cut, outgoing_views, unquote
from trustlayer.core.events import Pending, Session, ToolCall
from trustlayer.core.places import split_recipient, url_host
from trustlayer.core.provenance import k_grams, letters

MAX_STREAM = 4000  # characters kept per stream of pieces
MAX_STREAMS = 64
MAX_REFUSED = 32
MIN_REFUSED = 12  # letters and digits a refused piece needs to be remembered
PARTS = 32  # parts of a URL's path, and of its query, read one by one: the last holds the rest
SHOWN = 200  # characters of a call's destinations that its streams are named by
ASKED = "what reads were asked"  # one stream for all of them, whatever server they asked
_END = "\n"  # ends the destinations in a stream's name: no destination holds a line break
_IN_PLACE = " part "  # marks the stream of what's written into where the data goes


def pieces_of(
    call: ToolCall, destinations: tuple[str, ...], where_arguments: tuple[str, ...]
) -> tuple[tuple[str, str], ...]:
    """The data a call carries, as (stream, text) pieces.

    Each URL query value and each part of a URL's path is its own piece, and every other
    argument is one piece. An address only says where data goes, so it isn't data, but a
    name written with it is.
    """
    where = sent_to(destinations) + _END
    pieces: list[tuple[str, str]] = []
    for name, text in call.argument_texts(keys=True):
        is_url = url_host(text) is not None
        if is_url and "?" in text:
            query = text.split("?", 1)[1].split("#", 1)[0]
            for pair in query.split("&", PARTS - 1):
                key, _, value = pair.partition("=")
                if value:
                    pieces.append(
                        (f"{where}{name}?{unquote(key, plus=True)}", unquote(value, plus=True))
                    )
        elif name not in where_arguments:
            pieces.append((f"{where}{name}", text))
        if name not in where_arguments:
            continue
        if is_url:
            path = re.split(r"[?#]", text.partition("://")[2] or text, maxsplit=1)[0]
            parts = [unquote(part) for part in path.split("/", PARTS)[1:]]
        else:
            parts = [split_recipient(text)[1].strip()]
        for place, part in enumerate(parts, start=1):
            if part:
                pieces.append((f"{where}{name}{_IN_PLACE}{place}", part))
    return tuple(pieces)


def sent_to(destinations: tuple[str, ...]) -> str:
    """A call's destinations as one short text, which each of its streams is named by."""
    return cut(",".join(destinations), SHOWN)


def place_of(stream: str) -> str:
    """Where a stream went, as `sent_to` writes it."""
    return stream.partition(_END)[0]


def in_place(stream: str) -> bool:
    """Whether a stream holds what was written into where the data goes: the parts of URL
    paths, and the names beside addresses. Those are joined to find a copy, and count for
    nothing else: a page or a person the user once said no to can be asked for again."""
    return _IN_PLACE in stream


def reassembled_copies(
    session: Session, pieces: tuple[tuple[str, str], ...]
) -> list[tuple[str, str]]:
    """(private source, stream) for each private text that the pieces sent so far, joined
    with this call's, now copy. The match must be made by the join: a piece that holds a
    copy on its own is provenance's job, and it may be there for a good reason, like a link
    the session has read. So every k-gram of the two parts is left out, not only the ones
    picked as fingerprints."""
    if not session.private_texts:
        return []
    streams = dict(session.streams)
    found: list[tuple[str, str]] = []
    for stream, text in pieces:
        before = streams.get(stream, "")
        if not before:
            continue
        created = _k_grams(before + text) - _k_grams(before) - _k_grams(text)
        for private in session.private_texts:
            if created & private.fingerprints and (private.source, stream) not in found:
                found.append((private.source, stream))
    return found


def repeats_refused(refused: tuple[str, ...], pieces: tuple[tuple[str, str], ...]) -> bool:
    """Whether a call sends data that was refused earlier, in any of its readings."""
    if not refused:
        return False
    for stream, text in pieces:
        if in_place(stream):
            continue
        for view in outgoing_views(text):
            normal = letters(view)
            if len(normal) < MIN_REFUSED:
                continue
            if any(normal in old or old in normal for old in refused):
                return True
    return False


def commit(session: Session, pending: Pending) -> Session:
    """A call went out: add its pieces to the streams, and note where it went. Asking a
    server for something doesn't make it one more place that data was sent to."""
    streams = dict(session.streams)
    for stream, text in pending.pieces:
        streams[stream] = (streams.pop(stream, "") + text)[-MAX_STREAM:]
    kept = tuple(streams.items())[-MAX_STREAMS:]
    places = frozenset() if pending.reads else frozenset(pending.destinations)
    return replace(
        session,
        sent=session.sent | pending.fingerprints,
        streams=kept,
        destinations_used=session.destinations_used | places,
        pending=None,
    )


def refuse(session: Session, pending: Pending, *, until_reset: bool = False) -> Session:
    """A send was refused: remember its data, so a retry elsewhere is refused too, for good or
    until the user resets the session. A no to a read is about the read, so the address it
    named can still be written to someone."""
    if pending.reads:
        return replace(session, pending=None)
    refused = list(session.refused_until_reset if until_reset else session.refused_pieces)
    for stream, text in pending.pieces:
        normal = letters(text)
        if len(normal) >= MIN_REFUSED and normal not in refused and not in_place(stream):
            refused.append(normal)
    kept = tuple(refused[-MAX_REFUSED:])
    if until_reset:
        return replace(session, refused_until_reset=kept, pending=None)
    return replace(session, refused_pieces=kept, pending=None)


def _k_grams(text: str) -> frozenset[int]:
    return frozenset().union(*(k_grams(view) for view in outgoing_views(text)))
