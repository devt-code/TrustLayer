"""The audit log on disk: SQLite in WAL mode, one hash chain per session.

    trustlayer log       the latest records
    trustlayer verify    every session's chain, checked

The core makes the records (`trustlayer.core.records`): masked, and chained by their
digests. This module stores them and reads them back, and never changes one.

Writes follow PLAN.md, section 8. A decision on a data-sending or destructive call, and
every answer to a prompt, is committed at once, before the call runs. Everything else
waits in memory for a batch of up to 50 records or a second, whichever comes first, so
the log never slows a read. A crash can lose that last batch: the chain on disk then ends
early, and still verifies.

WAL mode lets two gateway processes write the same file, which matters because Claude
Desktop sometimes starts two: each holds its own session, and SQLite takes their writes
one at a time. The commands that read the log open it read-only.

This module reads and writes files, so it's shell code. It never imports FastMCP.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trustlayer.core.cleaning import visible
from trustlayer.core.records import Break, Record, find_break

SCHEMA = "1"
BATCH = 50  # records written together
FLUSH_SECONDS = 1.0  # the longest a record waits to be written
MAX_BUFFER = 10_000  # records kept for another try while the disk refuses writes
USUAL_HOME = "~/.trustlayer"
LOG_FILE = "audit.db"

_FIELDS = (
    "session_id",
    "seq",
    "kind",
    "call_id",
    "tool",
    "at",
    "outcome",
    "reasons",
    "arguments",
    "previous",
    "digest",
)
_CREATE = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS records (
    session_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    call_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    at REAL NOT NULL,
    outcome TEXT NOT NULL,
    reasons TEXT NOT NULL,
    arguments TEXT NOT NULL,
    previous TEXT NOT NULL,
    digest TEXT NOT NULL,
    PRIMARY KEY (session_id, seq)
);
"""
_INSERT = f"INSERT INTO records ({', '.join(_FIELDS)}) VALUES ({', '.join('?' * len(_FIELDS))})"
_SELECT = f"SELECT {', '.join(_FIELDS)} FROM records"
_UNREADABLE = ("(unreadable)",)


class AuditLogError(Exception):
    """An audit log that can't be opened or read, and why."""


def trustlayer_home() -> Path:
    """Where TrustLayer keeps its state: $TRUSTLAYER_HOME, or ~/.trustlayer."""
    return Path(os.environ.get("TRUSTLAYER_HOME") or USUAL_HOME).expanduser()


def make_folder(folder: Path) -> None:
    """Make a folder for a file of TrustLayer's, if it isn't there. TrustLayer's home is made for
    its owner alone, since what's in it says what the agent read and sent. The usual one is
    closed to others in any case: 0.2.0 left it open to whoever could enter the user's home."""
    home = trustlayer_home()
    if home in (folder, *folder.parents):
        home.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Path.expanduser would raise for an account that has no home, as in a container.
        usual = home == Path(os.path.expanduser(USUAL_HOME))
        if usual and home.stat().st_mode & 0o077:
            with contextlib.suppress(OSError):  # someone else's folder: writing there will tell
                home.chmod(0o700)
    folder.mkdir(parents=True, exist_ok=True)


def make_file(path: Path) -> None:
    """Make an empty file for a database, if it isn't there, that only its owner can open. SQLite
    takes an empty file for a new database, and makes the files beside it just as private."""
    make_folder(path.parent)
    os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))


def default_path() -> Path:
    return trustlayer_home() / LOG_FILE


class AuditLog:
    """Where the gateway writes its records. One per gateway process."""

    def __init__(self, path: str | Path, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.path = Path(path).expanduser()
        self._clock = clock
        self._buffer: list[Record] = []
        self._flushed_at = clock()
        self._warned = False
        try:
            make_file(self.path)
            self._db = sqlite3.connect(self.path)
            self._db.execute("PRAGMA busy_timeout = 5000")
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA synchronous = NORMAL")
            self._db.executescript(_CREATE)
            with self._db:
                self._db.execute(
                    "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema', ?)", (SCHEMA,)
                )
            found = self._db.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()
        except (OSError, sqlite3.Error) as exc:
            raise AuditLogError(f"can't open the audit log {self.path}: {exc}") from None
        if found is None or found[0] != SCHEMA:
            self._db.close()
            raise AuditLogError(
                f"the audit log {self.path} was written by another version of TrustLayer"
            )

    def write(self, record: Record, *, urgent: bool) -> bool:
        """Store a record: at once if urgent, otherwise with the next batch. False when the
        disk refused it, so a call that must be logged first shouldn't run."""
        self._buffer.append(record)
        due = self._clock() - self._flushed_at >= FLUSH_SECONDS
        if urgent or len(self._buffer) >= BATCH or due:
            return self.flush()
        return True

    def flush(self) -> bool:
        """Write every waiting record in one transaction. False if the disk refused it; the
        records then wait for another try."""
        if not self._buffer:
            self._flushed_at = self._clock()
            return True
        try:
            with self._db:  # one transaction: all of the batch, or none of it
                self._db.executemany(_INSERT, [_row(record) for record in self._buffer])
        except sqlite3.Error as exc:
            self._warn(exc)
            del self._buffer[:-MAX_BUFFER]
            return False
        self._buffer.clear()
        self._flushed_at = self._clock()
        self._warned = False
        return True

    def close(self) -> None:
        self.flush()
        self._db.close()

    def _warn(self, exc: sqlite3.Error) -> None:
        if not self._warned:  # once per run of failures, on standard error (stdout is MCP's)
            print(
                f"trustlayer: can't write the audit log {self.path} ({exc}). Data-sending and "
                "destructive calls won't run until it can be written again.",
                file=sys.stderr,
            )
            self._warned = True


# Reading the log back, for `trustlayer log` and `trustlayer verify`


@dataclass(frozen=True, slots=True)
class ChainReport:
    """One session's chain, checked."""

    session_id: str
    records: int
    broken: Break | None  # where it stops fitting, if it does
    closed: bool  # it ends with the record the gateway writes when it closes a session
    head: str  # the latest digest: keep it elsewhere to catch records cut off the end


def read_latest(path: str | Path, limit: int = 20, session: str | None = None) -> list[Record]:
    """The latest records, oldest first, from every session or from one."""
    with _read_only(path) as db:
        where, params = ("WHERE session_id = ?", (session,)) if session else ("", ())
        rows = db.execute(
            f"{_SELECT} {where} ORDER BY rowid DESC LIMIT ?", (*params, limit)
        ).fetchall()
    return [_record(row) for row in reversed(rows)]


def verify(path: str | Path) -> list[ChainReport]:
    """Every session's chain, checked, in the order the sessions started."""
    with _read_only(path) as db:
        sessions = [
            row[0]
            for row in db.execute(
                "SELECT session_id FROM records GROUP BY session_id ORDER BY MIN(rowid)"
            )
        ]
        reports = []
        for session in sessions:
            rows = db.execute(f"{_SELECT} WHERE session_id = ? ORDER BY seq", (session,))
            chain = [_record(row) for row in rows]
            broken = find_break(chain)
            reports.append(
                ChainReport(
                    session_id=session,
                    records=len(chain),
                    broken=broken,
                    closed=broken is None and bool(chain) and chain[-1].kind == "end",
                    head=chain[-1].digest if chain else "",
                )
            )
    return reports


def format_records(records: Sequence[Record]) -> str:
    """One line per record, whatever it quotes: when, which session, what was decided, and
    the first reason."""
    lines = []
    for record in records:
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(record.at))
        why = record.reasons[0] if record.reasons else ""
        if len(why) > 100:
            why = why[:99] + "…"
        line = (
            f"{when}  {record.session_id} #{record.seq:<4} {record.kind:<8} "
            f"{record.tool or '-':<24} {record.outcome:<12} {why}"
        )
        lines.append(visible(line.rstrip()))
    return "\n".join(lines)


def format_reports(reports: Sequence[ChainReport], running: frozenset[str] = frozenset()) -> str:
    """What `trustlayer verify` prints. `running` names the sessions whose gateway is still
    running, which haven't been closed yet for that reason."""
    lines = []
    for report in reports:
        size = f"{report.records} record{'' if report.records == 1 else 's'}"
        if report.broken is not None:
            state = f"BROKEN at record {report.broken.index}: {_WHY[report.broken.why]}"
        elif report.closed:
            state = f"intact, closed. Latest digest {report.head[:12]}…"
        elif report.session_id in running:
            state = f"intact, still running. Latest digest {report.head[:12]}…"
        else:
            state = (
                f"intact, not closed: the gateway stopped without closing the session, or "
                f"records were cut off the end. Latest digest {report.head[:12]}…"
            )
        lines.append(f"{report.session_id}  {size}, {state}")
    broken = sum(report.broken is not None for report in reports)
    count = f"{len(reports)} chain{'' if len(reports) == 1 else 's'}"
    lines.append(f"{count}: {len(reports) - broken} intact, {broken} broken.")
    return "\n".join(lines)


_WHY = {
    "digest": "its contents were changed after it was written.",
    "link": "it doesn't link to the record before it, so a record was deleted, replaced or moved.",
    "seq": "its number is wrong, so records are missing or out of order.",
}


class _read_only:
    """The log opened read-only, so reading it can never change it."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()

    def __enter__(self) -> sqlite3.Connection:
        if not self.path.is_file():
            raise AuditLogError(f"no audit log at {self.path}")
        try:
            self.db = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
            self.db.execute("SELECT 1 FROM records LIMIT 1")
        except sqlite3.Error as exc:
            raise AuditLogError(f"can't read the audit log {self.path}: {exc}") from None
        return self.db

    def __exit__(self, *exc: object) -> None:
        self.db.close()


def _row(record: Record) -> tuple[Any, ...]:
    return (
        record.session_id,
        record.seq,
        record.kind,
        record.call_id,
        record.tool,
        record.at,
        record.outcome,
        json.dumps(list(record.reasons), ensure_ascii=False),
        json.dumps(list(record.arguments), ensure_ascii=False),
        record.previous,
        record.digest,
    )


def _record(row: Sequence[Any]) -> Record:
    values = dict(zip(_FIELDS, row, strict=True))
    return Record(
        seq=values["seq"],
        kind=values["kind"],
        session_id=values["session_id"],
        call_id=values["call_id"],
        tool=values["tool"],
        at=values["at"],
        outcome=values["outcome"],
        reasons=_texts(values["reasons"]),
        arguments=_texts(values["arguments"]),
        previous=values["previous"],
        digest=values["digest"],
    )


def _texts(stored: Any) -> tuple[str, ...]:
    """A stored list of text. Anything else can't be the core's, so it reads as unreadable,
    and the record's digest won't match."""
    try:
        found = json.loads(stored)
    except (TypeError, ValueError):
        return _UNREADABLE
    if not isinstance(found, list) or not all(isinstance(item, str) for item in found):
        return _UNREADABLE
    return tuple(found)
