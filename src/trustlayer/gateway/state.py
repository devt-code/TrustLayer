"""What the gateway keeps between calls, on disk, and shares with the `trustlayer` command.

- Held calls. When TrustLayer needs the user's approval and the client can't show a
  prompt, the call is held under a short code (below).
- Sessions. Every gateway process registers its session: when it started, which client
  started it, how many calls it decided, what tainted it, what the user approved for it,
  and, with the Gemma judge on, what the judge did. `trustlayer sessions` lists them.
  Claude Desktop can start the gateway twice; each start is its own session, and both
  show up.
- Resets. `trustlayer reset` asks every running session, or one, to forget its taint. A
  gateway applies the request before its next decision and logs it. The reset never goes
  through MCP, so no agent can ask for one.
- Tools seen. Every tool list a gateway checks is kept here, each tool with its standing
  against the pins, so `trustlayer pins` can show what's new or changed and
  `trustlayer pin` can approve it.

A held call works like this. The agent tells the user to run

    trustlayer approve K7P2QX

The command shows the held call, arguments masked, and asks. Once approved, the same call
from the same session runs once, if it comes back before the hold expires. A declined hold
answers that call with a no. Codes leave out letters and digits that look alike. A session
holds at most MAX_WAITING calls at once: past that, nobody could tell which one to approve,
so the next is declined until some are answered or expire.

The file is SQLite in WAL mode, `state.db` next to the audit log, so every gateway process
and every `trustlayer` command can share it. Unlike the audit log, these rows change; the
decisions about them land in the audit log.

This module reads and writes files, so it's shell code. It never imports FastMCP.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from trustlayer.gateway.auditlog import trustlayer_home

STATE_FILE = "state.db"
SCHEMA = "1"
HOLD_MINUTES = 10  # how long a held call can be approved and then retried
KEEP_DAYS = 1  # held calls, ended sessions and resets older than this are deleted on opening
TOOLS_KEEP_DAYS = 30  # tools no session has listed for this long are forgotten
TOUCH_SECONDS = 5.0  # how often a session's "last seen" time is written, at most
CODE_LENGTH = 6
MAX_WAITING = 20  # held calls one session can have waiting for an answer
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
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    pid INTEGER NOT NULL,
    client TEXT NOT NULL DEFAULT '',
    started REAL NOT NULL,
    seen REAL NOT NULL,
    ended REAL,
    calls INTEGER NOT NULL DEFAULT 0,
    tainted_by TEXT NOT NULL DEFAULT '[]',
    approved TEXT NOT NULL DEFAULT '[]',
    judge TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS resets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tools (
    name TEXT PRIMARY KEY,
    server TEXT NOT NULL,
    tool TEXT NOT NULL,
    description TEXT NOT NULL,
    input_schema TEXT NOT NULL,
    standing TEXT NOT NULL,
    pinned_description TEXT,
    seen REAL NOT NULL,
    session_id TEXT NOT NULL
);
"""
EVERY_SESSION = "*"  # a reset for every running session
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


@dataclass(frozen=True, slots=True)
class SessionInfo:
    session_id: str
    pid: int
    client: str  # the client's own name and version, when it gave them
    started: float
    seen: float
    ended: float | None
    calls: int
    tainted_by: tuple[str, ...]  # the reads that tainted it; empty when it's clean
    approved: tuple[str, ...]  # destinations and tools approved for the rest of it
    running: bool
    judge: dict[str, Any] | None = None  # what the Gemma judge did, when it's on


@dataclass(frozen=True, slots=True)
class SeenTool:
    """A tool as a gateway last listed it, and how it stands against the pins."""

    name: str  # like files.read_file
    server: str
    tool: str
    description: str
    input_schema: dict[str, Any]
    standing: str  # pinned, new, changed or held back
    pinned_description: str | None  # for a changed tool: the description that was approved
    seen: float
    session_id: str


class StateStore:
    def __init__(self, path: str | Path, *, clock: Callable[[], float] = time.time) -> None:
        self.path = Path(path).expanduser()
        self._clock = clock
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.path)
            self._db.execute("PRAGMA busy_timeout = 5000")
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA synchronous = NORMAL")
            self._db.executescript(_CREATE)
            columns = {row[1] for row in self._db.execute("PRAGMA table_info(sessions)")}
            if "judge" not in columns:  # a state file from before the judge
                self._db.execute("ALTER TABLE sessions ADD COLUMN judge TEXT NOT NULL DEFAULT ''")
            with self._db:
                self._db.execute(
                    "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema', ?)", (SCHEMA,)
                )
                old = self._clock() - KEEP_DAYS * 86_400
                self._db.execute("DELETE FROM holds WHERE created < ?", (old,))
                self._db.execute("DELETE FROM sessions WHERE seen < ?", (old,))
                self._db.execute("DELETE FROM resets WHERE at < ?", (old,))
                stale = self._clock() - TOOLS_KEEP_DAYS * 86_400
                self._db.execute("DELETE FROM tools WHERE seen < ?", (stale,))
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
        """Hold a call for approval under a fresh code. Raises StateError when the session has
        MAX_WAITING calls waiting already."""
        now = self._clock()
        if len(self.waiting(session_id)) >= MAX_WAITING:
            raise StateError(f"{MAX_WAITING} calls are waiting for an answer already")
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

    def waiting(self, session_id: str | None = None) -> list[Hold]:
        """Held calls still waiting for an answer, oldest first: one session's, or all."""
        rows = self._db.execute(
            f"SELECT {_COLUMNS} FROM holds WHERE status = 'waiting' AND expires > ? "
            "AND (session_id = ? OR ? IS NULL) ORDER BY created",
            (self._clock(), session_id, session_id),
        ).fetchall()
        return [_hold(row) for row in rows]

    def forget(self, session_id: str) -> None:
        """Delete every call the session holds, answered or not: the session is over."""
        with self._db:
            self._db.execute("DELETE FROM holds WHERE session_id = ?", (session_id,))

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

    # Sessions

    def start_session(self, session_id: str, pid: int) -> None:
        now = self._clock()
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO sessions (session_id, pid, started, seen) VALUES (?, ?, ?, ?)",
                (session_id, pid, now, now),
            )

    def update_session(
        self,
        session_id: str,
        *,
        calls: int,
        tainted_by: Sequence[str],
        approved: Sequence[str],
        client: str = "",
        judge: Mapping[str, Any] | None = None,
    ) -> None:
        with self._db:
            self._db.execute(
                "UPDATE sessions SET seen = ?, calls = ?, tainted_by = ?, approved = ?, "
                "client = CASE WHEN ? = '' THEN client ELSE ? END, judge = ? "
                "WHERE session_id = ?",
                (
                    self._clock(),
                    calls,
                    json.dumps(list(tainted_by), ensure_ascii=False),
                    json.dumps(list(approved), ensure_ascii=False),
                    client,
                    client,
                    "" if judge is None else json.dumps(dict(judge), sort_keys=True),
                    session_id,
                ),
            )

    def end_session(self, session_id: str) -> None:
        now = self._clock()
        with self._db:
            self._db.execute(
                "UPDATE sessions SET seen = ?, ended = ? WHERE session_id = ?",
                (now, now, session_id),
            )

    def sessions(self) -> list[SessionInfo]:
        """Every session seen lately, newest first. One counts as running while its process
        is alive and it hasn't closed."""
        rows = self._db.execute(
            "SELECT session_id, pid, client, started, seen, ended, calls, tainted_by, approved, "
            "judge FROM sessions ORDER BY started DESC"
        ).fetchall()
        return [_session(row) for row in rows]

    # Resets

    def request_reset(self, session_id: str = EVERY_SESSION) -> float:
        """Ask a running session, or every one, to forget its taint at its next decision."""
        now = self._clock()
        with self._db:
            self._db.execute("INSERT INTO resets (session_id, at) VALUES (?, ?)", (session_id, now))
        return now

    def reset_since(self, session_id: str, since: float) -> float | None:
        """The newest reset for this session asked for after `since`, if any."""
        row = self._db.execute(
            "SELECT MAX(at) FROM resets WHERE (session_id = ? OR session_id = ?) AND at > ?",
            (session_id, EVERY_SESSION, since),
        ).fetchone()
        return None if row is None or row[0] is None else float(row[0])

    # Tools seen

    def record_tools(self, session_id: str, tools: Sequence[SeenTool]) -> None:
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO tools (name, server, tool, description, input_schema, "
                "standing, pinned_description, seen, session_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        tool.name,
                        tool.server,
                        tool.tool,
                        tool.description,
                        json.dumps(tool.input_schema, sort_keys=True, ensure_ascii=False),
                        tool.standing,
                        tool.pinned_description,
                        self._clock(),
                        session_id,
                    )
                    for tool in tools
                ],
            )

    def seen_tools(self) -> list[SeenTool]:
        rows = self._db.execute(
            "SELECT name, server, tool, description, input_schema, standing, "
            "pinned_description, seen, session_id FROM tools ORDER BY name"
        ).fetchall()
        return [
            SeenTool(
                name=str(name),
                server=str(server),
                tool=str(tool),
                description=str(description),
                input_schema=json.loads(str(schema)),
                standing=str(standing),
                pinned_description=None if pinned is None else str(pinned),
                seen=float(seen),
                session_id=str(session),
            )
            for name, server, tool, description, schema, standing, pinned, seen, session in rows
        ]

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


def _session(row: Sequence[Any]) -> SessionInfo:
    session_id, pid, client, started, seen, ended, calls, tainted_by, approved, judge = row
    try:
        judged = json.loads(judge) if judge else None
    except ValueError:
        judged = None
    return SessionInfo(
        session_id=str(session_id),
        pid=int(pid),
        client=str(client),
        started=float(started),
        seen=float(seen),
        ended=None if ended is None else float(ended),
        calls=int(calls),
        tainted_by=tuple(json.loads(tainted_by)),
        approved=tuple(json.loads(approved)),
        running=ended is None and _alive(int(pid)),
        judge=judged if isinstance(judged, dict) else None,
    )


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)  # signal 0 checks that the process exists, and sends nothing
    except ProcessLookupError:
        return False
    except PermissionError:  # it exists, under someone else
        return True
    except OSError:
        return False
    return True


def format_sessions(sessions: Sequence[SessionInfo], now: float) -> str:
    """What `trustlayer sessions` prints."""
    if not sessions:
        return "No sessions yet."
    lines = []
    for info in sessions:
        if info.running:
            state = "running"
        elif info.ended is not None:
            state = "closed"
        else:
            state = "stopped without closing"
        started = time.strftime("%Y-%m-%d %H:%M", time.localtime(info.started))
        client = f", {info.client}" if info.client else ""
        lines.append(
            f"{info.session_id}  {state}{client}, since {started}, {info.calls} "
            f"call{'' if info.calls == 1 else 's'}"
        )
        if info.tainted_by:
            lines.append(f"  tainted by {', '.join(info.tainted_by)}")
        else:
            lines.append("  clean")
        if info.approved:
            lines.append(f"  approved for the rest of the session: {', '.join(info.approved)}")
        if info.judge is not None:
            lines.append(f"  judge: {format_judge(info.judge)}")
    return "\n".join(lines)


def format_judge(totals: Mapping[str, Any]) -> str:
    """One line on what the Gemma judge did in a session."""
    asked = int(totals.get("questions", 0))
    if not asked:
        return "no questions yet"
    calls = int(totals.get("about_calls", 0))
    parts = [
        f"{asked} question{'' if asked == 1 else 's'} ({calls} about a call)",
        f"{int(totals.get('injection', 0))} injection",
        f"{int(totals.get('no_verdict', 0))} without a verdict in time",
    ]
    off = int(totals.get("off", 0))
    if off:
        parts.append(f"{off} while the judge was off")
    sends, waited = int(totals.get("sends", 0)), int(totals.get("sends_waited", 0))
    line = f"{', '.join(parts)}; {waited} of {sends} send{'' if sends == 1 else 's'} waited"
    if waited:
        line += f", {float(totals.get('wait_max', 0.0)):.1f} s at most"
    hidden = totals.get("hidden_share")
    if hidden is not None:
        busy = float(totals.get("busy", 0.0))
        line += f"; {float(hidden):.0%} of the judge's {busy:.1f} s was hidden"
    return line


def format_tools(tools: Sequence[SeenTool]) -> str:
    """What `trustlayer pins` prints: every tool seen lately, and where it stands."""
    if not tools:
        return "No tools seen yet. Start a client through the gateway first."
    lines = []
    for tool in tools:
        lines.append(f"{tool.name:<32} {tool.standing}")
        if tool.standing == "changed" and tool.pinned_description is not None:
            lines.append(f"  approved: {_short(tool.pinned_description)}")
            lines.append(f"  now:      {_short(tool.description)}")
        elif tool.standing in {"new", "held back"}:
            lines.append(f"  {_short(tool.description)}")
    return "\n".join(lines)


def _short(text: str, limit: int = 110) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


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
