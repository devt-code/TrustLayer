"""Session rules: checks that only make sense across a whole session.

They run in layer 4 with taint and provenance, and use only what the session remembers:

- Slow leaks: data sent in small pieces is put back together. Pieces are grouped by
  destination and by the part of the call they travel in: an argument, or one query
  parameter of a URL. The reassembled text is compared with private texts, just like a
  copy in a single call, so a secret sent a few characters per request is caught once
  enough of it has gone out.
- Retries: data from a refused send is remembered, and sending it again through another
  channel is blocked. The user already said no.
- Refusals: after `max_refusals` refused calls, the session may be acting for someone
  else, so sends to destinations the user hasn't approved are blocked.
- Many destinations: once data has gone to `max_destinations` different places, each new
  one needs the user's approval.

These are plain counters and memories. The plan rules out session-level ML until real
usage data exists.
"""

from __future__ import annotations

from dataclasses import replace

from trustlayer.core.cleaning import scan_views, unquote
from trustlayer.core.events import Pending, Session, ToolCall
from trustlayer.core.policy import url_host
from trustlayer.core.provenance import fingerprints, normalize

MAX_STREAM = 4000  # characters kept per stream of pieces
MAX_STREAMS = 64
MAX_REFUSED = 32
MIN_REFUSED = 12  # normalized characters a refused piece needs to be remembered


def pieces_of(
    call: ToolCall, destinations: tuple[str, ...], destination_argument: str | None
) -> tuple[tuple[str, str], ...]:
    """The data a call carries, as (stream, text) pieces.

    Each URL query value is its own piece, and every other argument is one piece. The
    argument that only says where data goes isn't data, unless it's a URL carrying a
    query string.
    """
    where = ",".join(destinations)
    pieces: list[tuple[str, str]] = []
    for name, text in call.argument_texts():
        if url_host(text) is not None and "?" in text:
            query = text.split("?", 1)[1].split("#", 1)[0]
            for pair in query.split("&"):
                key, _, value = pair.partition("=")
                if value:
                    pieces.append(
                        (f"{where}|{name}?{unquote(key, plus=True)}", unquote(value, plus=True))
                    )
        elif name != destination_argument:
            pieces.append((f"{where}|{name}", text))
    return tuple(pieces)


def reassembled_copies(
    session: Session, pieces: tuple[tuple[str, str], ...]
) -> list[tuple[str, str]]:
    """(private source, stream) for each private text that the pieces sent so far, joined
    with this call's, now copy. A match must be new: present in neither part on its own."""
    if not session.private_texts:
        return []
    streams = dict(session.streams)
    found: list[tuple[str, str]] = []
    for stream, text in pieces:
        before = streams.get(stream, "")
        if not before:
            continue  # a single piece is provenance's job
        joined = _prints(before + text) | _prints(f"{before} {text}")
        created = joined - _prints(before) - _prints(text)
        for private in session.private_texts:
            if created & private.fingerprints and (private.source, stream) not in found:
                found.append((private.source, stream))
    return found


def repeats_refused(session: Session, pieces: tuple[tuple[str, str], ...]) -> bool:
    """Whether a call sends data that was refused earlier, in any of its readings."""
    if not session.refused_pieces:
        return False
    for _, text in pieces:
        for view in scan_views(text):
            normal = normalize(view)
            if len(normal) < MIN_REFUSED:
                continue
            if any(normal in old or old in normal for old in session.refused_pieces):
                return True
    return False


def commit(session: Session, pending: Pending) -> Session:
    """A send went out: add its pieces to the streams, and note where it went."""
    streams = dict(session.streams)
    for stream, text in pending.pieces:
        streams[stream] = (streams.pop(stream, "") + text)[-MAX_STREAM:]
    kept = tuple(streams.items())[-MAX_STREAMS:]
    return replace(
        session,
        sent=session.sent | pending.fingerprints,
        streams=kept,
        destinations_used=session.destinations_used | frozenset(pending.destinations),
        pending=None,
    )


def refuse(session: Session, pending: Pending) -> Session:
    """A send was refused: remember its data, so a retry elsewhere is refused too."""
    refused = list(session.refused_pieces)
    for _, text in pending.pieces:
        normal = normalize(text)
        if len(normal) >= MIN_REFUSED and normal not in refused:
            refused.append(normal)
    return replace(session, refused_pieces=tuple(refused[-MAX_REFUSED:]), pending=None)


def _prints(text: str) -> frozenset[int]:
    return frozenset().union(*(fingerprints(view) for view in scan_views(text)))
