"""Decision records: the audit log's entries, chained so that tampering shows (promise P8).

Every decision gets a record: the call, what was decided and why, and the call's arguments
with every secret masked (a short preview and a hash, never the value). So does every
answer the user gives to a prompt, every call held until the user answers, every check of
a tool list, every answer the Gemma judge gives, or doesn't give in time, and every time
the judge is turned on or off for a session. When the gateway closes a session, an end
record closes its chain.

Each record holds the digest of the record before it, and its own digest covers everything
in it, that link included. Change any field of any record and its digest stops matching.
Delete or reorder records and the links break. `find_break` finds the first record that
doesn't fit, and says how.

What a chain like this can't catch on its own: records cut off the end, or a whole log
rewritten from scratch by someone who can also recompute every digest. A missing end
record hints at the first, unless whoever cut the records wrote a fresh one; keeping the
latest digest somewhere else closes both gaps. The gateway stores records in SQLite
(`trustlayer.gateway.auditlog`), and `trustlayer verify` checks them; this module stays
pure.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from trustlayer.core.detectors import redact, redact_argument
from trustlayer.core.events import Decision, Reason, ToolCall, ToolsDecision

GENESIS = "0" * 64  # the link before the first record
MAX_TEXT = 4096  # characters kept per argument or reason
MAX_ITEMS = 20  # values kept of one argument that holds a list
MAX_LINES = 200  # and of a whole call


@dataclass(frozen=True, slots=True)
class Record:
    seq: int  # 0 for the first record of a log, then 1, 2, ...
    kind: str  # decision, answer, held, verdict, judge, tools, reset or end
    session_id: str
    call_id: str
    tool: str
    at: float
    # allow, ask or block; approved or declined; the judge's verdict, or what became of
    # the question; how many tools were held back
    outcome: str
    reasons: tuple[str, ...]  # "layer code action: message", masked
    arguments: tuple[str, ...]  # "name=value", masked
    previous: str  # the digest of the record before, or GENESIS
    digest: str  # SHA-256 of every field above


def masked_arguments(call: ToolCall, canaries: Sequence[str] = ()) -> tuple[str, ...]:
    """A call's arguments as "name=value" lines, every secret masked: what a record keeps
    and what an approval prompt shows. A long list gives its first items, so it can't crowd
    out the arguments after it, and a last line says how many values were left out."""
    lines: list[str] = []
    seen: Counter[str] = Counter()
    for name, text in call.argument_texts():
        seen[name] += 1
        if seen[name] <= MAX_ITEMS and len(lines) < MAX_LINES:
            masked = redact_argument(name, text, canaries)
            lines.append(_clip(f"{redact(name, canaries)}={masked}"))
    if left := seen.total() - len(lines):
        lines.append(f"… ({left:,} more value{'s' if left > 1 else ''})")
    return tuple(lines)


def log_decision(
    previous: Record | None, call: ToolCall, decision: Decision, canaries: Sequence[str] = ()
) -> Record:
    """The record of a decision on a call."""
    arguments = masked_arguments(call, canaries)
    return _seal(
        previous,
        kind="decision",
        session_id=call.session_id,
        call_id=call.call_id,
        tool=redact(call.name, canaries),
        at=call.at,
        outcome=decision.action.label,
        reasons=_reasons(decision.reasons, canaries),
        arguments=arguments,
    )


def log_answer(
    previous: Record | None, call: ToolCall, *, approved: bool, canaries: Sequence[str] = ()
) -> Record:
    """The record of the user's answer to an approval prompt."""
    return _seal(
        previous,
        kind="answer",
        session_id=call.session_id,
        call_id=call.call_id,
        tool=redact(call.name, canaries),
        at=call.at,
        outcome="approved" if approved else "declined",
        reasons=(),
        arguments=(),
    )


def log_held(
    previous: Record | None, call: ToolCall, outcome: str, canaries: Sequence[str] = ()
) -> Record:
    """The record of a call that waits for the user's answer instead of running: the
    client was asked to bring it back, or the user was given a code to approve it with."""
    return _seal(
        previous,
        kind="held",
        session_id=call.session_id,
        call_id=call.call_id,
        tool=redact(call.name, canaries),
        at=call.at,
        outcome=outcome,
        reasons=(),
        arguments=(),
    )


def log_verdict(
    previous: Record | None,
    call: ToolCall,
    *,
    about: str,
    outcome: str,
    note: str,
    details: Sequence[str] = (),
    at: float,
    canaries: Sequence[str] = (),
) -> Record:
    """The record of the judge's answer about `call`, or of an answer that didn't come.
    `about` is "result" or "call"; `outcome` the verdict, or what became of the question;
    `note` the model's sentence, or why there's no verdict; `details` lines like
    "seconds=1.2", kept with the arguments."""
    reason = Reason("judge", f"judge.{about}", note) if note else None
    return _seal(
        previous,
        kind="verdict",
        session_id=call.session_id,
        call_id=call.call_id,
        tool=redact(call.name, canaries),
        at=at,
        outcome=outcome,
        reasons=_reasons((reason,), canaries) if reason else (),
        arguments=tuple(_clip(redact(detail, canaries)) for detail in details),
    )


def log_judge(
    previous: Record | None, session_id: str, *, on: bool, note: str, at: float
) -> Record:
    """The record of the Gemma judge being turned on or off for a session, from its next
    call on, as a visitor does for their link in the demo. `note` says who turned it."""
    reason = Reason("judge", "judge.switch", note) if note else None
    return _seal(
        previous,
        kind="judge",
        session_id=session_id,
        call_id="",
        tool="",
        at=at,
        outcome="on" if on else "off",
        reasons=_reasons((reason,), ()) if reason else (),
        arguments=(),
    )


def log_tools(
    previous: Record | None,
    session_id: str,
    at: float,
    listing: ToolsDecision,
    canaries: Sequence[str] = (),
) -> Record:
    """The record of a tool list check: which tools were held back, and why."""
    return _seal(
        previous,
        kind="tools",
        session_id=session_id,
        call_id="",
        tool="",
        at=at,
        outcome=f"{len(listing.withheld)} held back",
        reasons=_reasons(listing.reasons, canaries),
        arguments=tuple(_clip(redact(name, canaries)) for name in listing.withheld),
    )


def log_end(previous: Record | None, session_id: str, at: float) -> Record:
    """The record that closes a session's chain, when the gateway closes the session."""
    return _seal(
        previous,
        kind="end",
        session_id=session_id,
        call_id="",
        tool="",
        at=at,
        outcome="closed",
        reasons=(),
        arguments=(),
    )


def log_reset(previous: Record | None, session_id: str, at: float) -> Record:
    """The record of the user saying the session is clean again: its taint is forgotten."""
    return _seal(
        previous,
        kind="reset",
        session_id=session_id,
        call_id="",
        tool="",
        at=at,
        outcome="taint forgotten",
        reasons=(),
        arguments=(),
    )


@dataclass(frozen=True, slots=True)
class Break:
    """Where a chain stops fitting, and how."""

    index: int  # of the first record that doesn't fit
    why: str  # "digest": its contents changed; "link": a record before it is missing,
    # was replaced, or is out of order; "seq": its number is wrong


def find_break(records: Sequence[Record]) -> Break | None:
    """The first record that doesn't fit the chain, or None if all of them do."""
    link = GENESIS
    for index, record in enumerate(records):
        if record.digest != _digest(_fields(record)):
            return Break(index, "digest")
        if record.previous != link:
            return Break(index, "link")
        if record.seq != index:
            return Break(index, "seq")
        link = record.digest
    return None


def verify_chain(records: Sequence[Record]) -> int | None:
    """The index of the first record that doesn't fit the chain, or None if all of them do."""
    found = find_break(records)
    return None if found is None else found.index


def to_dict(record: Record) -> dict[str, Any]:
    """A record as plain data, ready to store or print."""
    return asdict(record)


def _reasons(reasons: Sequence[Reason], canaries: Sequence[str]) -> tuple[str, ...]:
    # The layer, the code and the action come from the core itself. Only the message can
    # quote data from the call, so only the message needs masking.
    return tuple(
        _clip(f"{r.layer} {r.code} {r.action.label}: {redact(r.message, canaries)}")
        for r in reasons
    )


def _seal(previous: Record | None, **fields: Any) -> Record:
    fields["seq"] = 0 if previous is None else previous.seq + 1
    fields["previous"] = GENESIS if previous is None else previous.digest
    return Record(**fields, digest=_digest(fields))


def _fields(record: Record) -> dict[str, Any]:
    fields = asdict(record)
    del fields["digest"]
    return fields


def _digest(fields: dict[str, Any]) -> str:
    canonical = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def shorten(text: str, most: int) -> str:
    """A text cut to `most` characters for a person to read, and how long the whole of it is.
    A record's texts can be cut already: then they say by how much, and that counts too."""
    if len(text) <= most:
        return text
    more = _MORE.fullmatch(text, MAX_TEXT)
    length = MAX_TEXT + int(more.group(1)) if more else len(text)
    return f"{text[:most].rstrip()}… ({length:,} characters in all)"


_MORE = re.compile(r"… \((\d+) more characters\)")  # how _clip ends a text it has cut


def _clip(text: str) -> str:
    # Masking comes first, so clipping can never cut a secret in half and leave the rest
    # too short to recognize.
    if len(text) <= MAX_TEXT:
        return text
    return f"{text[:MAX_TEXT]}… ({len(text) - MAX_TEXT} more characters)"
