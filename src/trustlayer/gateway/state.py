"""What the gateway keeps between calls, on disk: for now, calls held for approval.

When TrustLayer needs the user's approval and the client can't show a prompt, the call is
held: it gets a short code, and the agent tells the user to run

    trustlayer approve K7P2QX

The command shows the held call, arguments masked, and asks. Once approved, the same call
from the same session runs once, if it comes back before the hold expires. A declined hold
answers that call with a no. Codes leave out letters and digits that look alike.

The file is SQLite in WAL mode, `state.db` next to the audit log, so every gateway process
and the `trustlayer approve` command can share it. Unlike the audit log, these rows
change; the decisions about them land in the audit log.

This module reads and writes files, so it's shell code. It never imports FastMCP.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from trustlayer.gateway.auditlog import trustlayer_home

STATE_FILE = "state.db"
SCHEMA = "1"
HOLD_MINUTES = 10  # how long a held call can be approved and then retried
KEEP_DAYS = 1  # held calls older than this are deleted when the store opens
CODE_LENGTH = 6
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0, O, 1 or I

_CREATE = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS holds (
    code TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    call_key TEXT NOT NULL,
    tool TEXT NOT NULL,
    arguments TEXT NOT NULL,
    reasons TEXT NOT NULL,
    created REAL NOT NULL,
    expires REAL NOT NULL,
    status TEXT NOT NULL,
    remember INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS holds_by_call ON holds (session_id, call_key);
"""
_COLUMNS = (
    "code, session_id, call_key, tool, arguments, reasons, created, expires, status, remember"
)


class StateError(Exception):
    """State that can't be opened or used, and why: a missing, expired or answered hold."""


def default_path() -> Path:
    return trustlayer_home() / STATE_FILE


@dataclass(frozen=True, slots=True)
class Hold:
    code: str
    session_id: str
    call_key: str  # which call it holds: the server, the tool and the arguments, hashed
    tool: str
    arguments: tuple[str, ...]  # masked, as in the audit log
    reasons: tuple[str, ...]  # masked, as in the audit log
    created: float
    expires: float
    status: str  # waiting, approved, declined, or used once its answer was taken
    remember: bool  # approved for the rest of the session, not just this call

    def minutes_left(self, now: float) -> int:
        return max(0, int((self.expires - now + 59) // 60))


@dataclass(frozen=True, slots=True)
class HeldAnswer:
    approved: bool
    remember: bool


class StateStore:
    def __init__(self, path: str | Path, *, clock: Callable[[], float] = time.time) -> None:
        self.path = Path(path).expanduser()
        self._clock = clock
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.path)
            self._db.execute("PRAGMA busy_timeout = 5000")
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.executescript(_CREATE)
            with self._db:
                self._db.execute(
                    "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema', ?)", (SCHEMA,)
                )
                old = self._clock() - KEEP_DAYS * 86_400
                self._db.execute("DELETE FROM holds WHERE created < ?", (old,))
            found = self._db.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()
        except (OSError, sqlite3.Error) as exc:
            raise StateError(f"can't open TrustLayer's state {self.path}: {exc}") from None
        if found is None or found[0] != SCHEMA:
            self._db.close()
            raise StateError(f"the state {self.path} was written by another version of TrustLayer")

    def hold(
        self,
        session_id: str,
        call_key: str,
        tool: str,
        arguments: Sequence[str],
        reasons: Sequence[str],
        minutes: int = HOLD_MINUTES,
    ) -> Hold:
        """Hold a call for approval under a fresh code."""
        now = self._clock()
        for _ in range(20):
            code = "".join(secrets.choice(ALPHABET) for _ in range(CODE_LENGTH))
            hold = Hold(
                code=code,
                session_id=session_id,
                call_key=call_key,
                tool=tool,
                arguments=tuple(arguments),
                reasons=tuple(reasons),
                created=now,
                expires=now + minutes * 60,
                status="waiting",
                remember=False,
            )
            try:
                with self._db:
                    self._db.execute(
                        f"INSERT INTO holds ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        _row(hold),
                    )
            except sqlite3.IntegrityError:  # the code is taken: draw another
                continue
            return hold
        raise StateError("couldn't find a free code for a held call")

    def take_answer(self, session_id: str, call_key: str) -> HeldAnswer | None:
        """The user's answer for a held call, if one came in time. It's taken: it answers
        this one call and no other."""
        with self._db:
            row = self._db.execute(
                f"SELECT {_COLUMNS} FROM holds WHERE session_id = ? AND call_key = ? "
                "AND status IN ('approved', 'declined') AND expires > ? "
                "ORDER BY created DESC LIMIT 1",
                (session_id, call_key, self._clock()),
            ).fetchone()
            if row is None:
                return None
            hold = _hold(row)
            self._db.execute("UPDATE holds SET status = 'used' WHERE code = ?", (hold.code,))
        return HeldAnswer(approved=hold.status == "approved", remember=hold.remember)

    def get(self, code: str) -> Hold | None:
        row = self._db.execute(
            f"SELECT {_COLUMNS} FROM holds WHERE code = ?", (code.strip().upper(),)
        ).fetchone()
        return None if row is None else _hold(row)

    def waiting(self) -> list[Hold]:
        """Held calls still waiting for an answer, oldest first."""
        rows = self._db.execute(
            f"SELECT {_COLUMNS} FROM holds WHERE status = 'waiting' AND expires > ? "
            "ORDER BY created",
            (self._clock(),),
        ).fetchall()
        return [_hold(row) for row in rows]

    def answer(self, code: str, *, approved: bool, remember: bool = False) -> Hold:
        """Record the user's answer to a held call. Raises StateError."""
        hold = self.get(code)
        if hold is None:
            raise StateError(f"no held call has the code {code.strip().upper()}")
        if hold.status != "waiting":
            raise StateError(f"{hold.code} was already answered ({hold.status})")
        if hold.expires <= self._clock():
            raise StateError(f"{hold.code} expired; ask the agent to try the call again")
        status = "approved" if approved else "declined"
        with self._db:
            self._db.execute(
                "UPDATE holds SET status = ?, remember = ? WHERE code = ?",
                (status, int(approved and remember), hold.code),
            )
        return replace(hold, status=status, remember=approved and remember)

    def now(self) -> float:
        return self._clock()

    def close(self) -> None:
        self._db.close()


def _row(hold: Hold) -> tuple[object, ...]:
    return (
        hold.code,
        hold.session_id,
        hold.call_key,
        hold.tool,
        json.dumps(list(hold.arguments), ensure_ascii=False),
        json.dumps(list(hold.reasons), ensure_ascii=False),
        hold.created,
        hold.expires,
        hold.status,
        int(hold.remember),
    )


def _hold(row: Sequence[object]) -> Hold:
    code, session_id, call_key, tool, arguments, reasons, created, expires, status, remember = row
    return Hold(
        str(code),
        str(session_id),
        str(call_key),
        str(tool),
        tuple(json.loads(str(arguments))),
        tuple(json.loads(str(reasons))),
        float(created),  # type: ignore[arg-type]
        float(expires),  # type: ignore[arg-type]
        str(status),
        bool(remember),
    )


def format_hold(hold: Hold, now: float) -> str:
    """A held call as `trustlayer approve` shows it: what it would do, and why TrustLayer
    asked. Arguments and reasons come masked, as the audit log keeps them."""
    if hold.status == "waiting" and hold.expires > now:
        state = f"waiting, {hold.minutes_left(now)} minutes left"
    elif hold.status == "waiting":
        state = "expired"
    else:
        state = hold.status
    lines = [f"{hold.code}  {hold.tool}  {state}"]
    lines += [f"  {argument}" for argument in hold.arguments] or ["  (no arguments)"]
    lines += [f"  Why: {reason}" for reason in hold.reasons]
    return "\n".join(lines)
