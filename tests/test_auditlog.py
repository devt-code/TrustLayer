"""The audit log on disk: SQLite in WAL mode, one chain per session, and the two commands
that read it, `trustlayer log` and `trustlayer verify`.

The tamper tests change the database the way someone with the file could: edit a row,
delete one, move rows, cut rows off the end, or rewrite a whole chain with fresh digests.
The chain catches the first three right where they happen. A missing end record hints at
the fourth. Only a digest kept somewhere else can catch the last.
"""

from __future__ import annotations

import asyncio
import functools
import os
import sqlite3
import stat
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client

from trustlayer.cli import main
from trustlayer.core.engine import Config
from trustlayer.core.events import Action, Decision, Reason, ToolCall, ToolsDecision
from trustlayer.core.records import Record, log_answer, log_decision, log_end, log_tools
from trustlayer.gateway import auditlog
from trustlayer.gateway.auditlog import (
    BATCH,
    AuditLog,
    AuditLogError,
    default_path,
    format_records,
    format_reports,
    read_latest,
    trustlayer_home,
    verify,
)
from trustlayer.gateway.guard import LAYERS, Guard
from trustlayer.gateway.server import as_text, build_gateway
from trustlayer.gateway.state import StateStore
from trustlayer.gateway.testrange import range_servers
from trustlayer.models import load_injection, load_scorecard
from trustlayer.policies import load_policy
from trustlayer.sim.runner import PINS
from trustlayer.testrange import POLICY_FILE
from trustlayer.testrange.world import build_world

POLICY = load_policy(POLICY_FILE)
SEND = {"to": "sam@acme.example", "subject": "Notes", "body": "See you at ten."}
_classifier = functools.cache(load_injection)


def a_chain(session: str = "s1", *, send_allowed: bool = False) -> list[Record]:
    """A small closed chain: a tool check, four reads, a send asked about and approved."""
    records: list[Record] = []

    def add(record: Record) -> None:
        records.append(record)

    add(log_tools(None, session, 1.0, ToolsDecision(())))
    for n in range(4):
        read = ToolCall(
            session, f"{session}#{n + 1}", "files", "read_file", {"path": f"n/{n}.md"}, at=2.0 + n
        )
        add(log_decision(records[-1], read, Decision(Action.ALLOW)))
    send = ToolCall(
        session, f"{session}#5", "mail", "send_email", {"to": "sam@acme.example"}, at=9.0
    )
    if send_allowed:
        add(log_decision(records[-1], send, Decision(Action.ALLOW)))
    else:
        why = Reason(
            "taint", "taint.after_untrusted", "The session read a stranger's text.", Action.ASK
        )
        add(log_decision(records[-1], send, Decision(Action.ASK, (why,))))
        add(log_answer(records[-1], send, approved=True))
    add(log_end(records[-1], session, 10.0))
    return records


def stored(path: Path, *chains: list[Record]) -> Path:
    log = AuditLog(path)
    for records in chains:
        for record in records:
            log.write(record, urgent=False)
    log.close()
    return path


def run_sql(path: Path, *statements: str) -> None:
    with sqlite3.connect(path) as db:
        for statement in statements:
            db.execute(statement)


def rows(path: Path) -> int:
    with sqlite3.connect(path) as db:
        return db.execute("SELECT COUNT(*) FROM records").fetchone()[0]


def test_records_read_back_from_disk_are_the_records_written(tmp_path: Path) -> None:
    records = a_chain()
    path = stored(tmp_path / "audit.db", records)
    assert read_latest(path, limit=100) == records
    [report] = verify(path)
    assert (report.session_id, report.records, report.broken, report.closed) == (
        "s1",
        8,
        None,
        True,
    )
    assert report.head == records[-1].digest


def test_the_log_is_in_wal_mode(tmp_path: Path) -> None:
    AuditLog(tmp_path / "audit.db").close()
    with sqlite3.connect(tmp_path / "audit.db") as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_urgent_records_are_on_disk_at_once_and_the_rest_wait_for_a_batch(tmp_path: Path) -> None:
    path = tmp_path / "audit.db"
    log = AuditLog(path, clock=lambda: 0.0)  # time stands still: only size and urgency count
    records = a_chain()
    for record in records[:3]:
        assert log.write(record, urgent=False)
    assert rows(path) == 0
    assert log.write(records[3], urgent=True)
    assert rows(path) == 4, "the waiting records go first, in order"
    for n in range(BATCH - 1):
        log.write(log_end(None, f"filler{n}", 0.0), urgent=False)
    assert rows(path) == 4
    log.write(log_end(None, "the fiftieth", 0.0), urgent=False)
    assert rows(path) == 4 + BATCH
    log.close()


def test_a_waiting_record_is_written_once_a_second_has_passed(tmp_path: Path) -> None:
    path = tmp_path / "audit.db"
    now = [0.0]
    log = AuditLog(path, clock=lambda: now[0])
    records = a_chain()
    log.write(records[0], urgent=False)
    now[0] = 1.5
    log.write(records[1], urgent=False)
    assert rows(path) == 2
    log.close()


def test_editing_a_record_is_caught_right_there(tmp_path: Path) -> None:
    path = stored(tmp_path / "audit.db", a_chain())
    run_sql(path, "UPDATE records SET outcome = 'block' WHERE seq = 3")
    [report] = verify(path)
    assert (report.broken.index, report.broken.why) == (3, "digest")
    assert "s1  8 records, BROKEN at record 3: its contents were changed" in format_reports(
        [report]
    )


def test_deleting_a_record_is_caught_at_the_one_after_it(tmp_path: Path) -> None:
    path = stored(tmp_path / "audit.db", a_chain())
    run_sql(path, "DELETE FROM records WHERE seq = 2")
    [report] = verify(path)
    assert (report.records, report.broken.index, report.broken.why) == (7, 2, "link")


def test_moving_records_is_caught(tmp_path: Path) -> None:
    path = stored(tmp_path / "audit.db", a_chain())
    run_sql(
        path,
        "UPDATE records SET seq = -1 WHERE seq = 2",
        "UPDATE records SET seq = 2 WHERE seq = 3",
        "UPDATE records SET seq = 3 WHERE seq = -1",
    )
    [report] = verify(path)
    assert (report.broken.index, report.broken.why) == (2, "digest")


def test_text_that_isn_t_a_list_reads_as_changed(tmp_path: Path) -> None:
    path = stored(tmp_path / "audit.db", a_chain())
    run_sql(path, "UPDATE records SET reasons = 'not a list' WHERE seq = 5")
    [report] = verify(path)
    assert (report.broken.index, report.broken.why) == (5, "digest")


def test_records_cut_off_the_end_leave_the_chain_intact_but_not_closed(tmp_path: Path) -> None:
    path = stored(tmp_path / "audit.db", a_chain())
    run_sql(path, "DELETE FROM records WHERE seq >= 5")
    [report] = verify(path)
    assert (report.records, report.broken, report.closed) == (5, None, False)
    assert "intact, not closed" in format_reports([report])


def test_a_chain_rewritten_with_fresh_digests_takes_a_digest_kept_elsewhere(tmp_path: Path) -> None:
    original = a_chain()
    path = stored(tmp_path / "audit.db", original)
    run_sql(path, "DELETE FROM records")
    forged = a_chain(send_allowed=True)  # as if the send had gone without asking anyone
    stored(path, forged)
    [report] = verify(path)
    assert report.broken is None and report.closed, "the chain itself can't tell"
    assert report.head != original[-1].digest, "only the digest kept elsewhere can"


def test_every_session_is_its_own_chain(tmp_path: Path) -> None:
    path = stored(tmp_path / "audit.db", a_chain("first"), a_chain("second"))
    run_sql(
        path, "UPDATE records SET tool = 'mail.forward' WHERE session_id = 'second' AND seq = 5"
    )
    first, second = verify(path)
    assert first.session_id == "first" and first.broken is None
    assert second.session_id == "second" and second.broken.index == 5
    assert format_reports([first, second]).endswith("2 chains: 1 intact, 1 broken.")


def test_a_log_from_another_version_or_a_folder_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "audit.db"
    AuditLog(path).close()
    run_sql(path, "UPDATE meta SET value = '99' WHERE key = 'schema'")
    with pytest.raises(AuditLogError, match="another version of TrustLayer"):
        AuditLog(path)
    with pytest.raises(AuditLogError, match="can't open the audit log"):
        AuditLog(tmp_path)  # a folder, not a file
    with pytest.raises(AuditLogError, match="no audit log at"):
        verify(tmp_path / "missing.db")


def test_the_default_log_lives_under_trustlayer_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRUSTLAYER_HOME", str(tmp_path))
    assert default_path() == tmp_path / "audit.db"
    stored(default_path(), a_chain())
    assert main(["verify"]) == 0


def test_verify_says_when_a_session_is_still_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TRUSTLAYER_HOME", str(tmp_path))
    stored(default_path(), a_chain()[:-1])  # no end record yet
    state = StateStore(tmp_path / "state.db")
    state.start_session("s1", pid=os.getpid())  # this process: running
    assert main(["verify"]) == 0
    assert "s1  7 records, intact, still running." in capsys.readouterr().out
    state.end_session("s1")
    assert main(["verify"]) == 0
    assert "intact, not closed: the gateway stopped" in capsys.readouterr().out


def test_log_shows_the_latest_records(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = stored(tmp_path / "audit.db", a_chain())
    assert main(["log", "--db", str(path), "--limit", "3"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[4] for line in lines] == ["decision", "answer", "end"]
    assert "mail.send_email" in lines[0] and "taint taint.after_untrusted ask" in lines[0]


def test_each_record_takes_one_line_whatever_it_quotes() -> None:
    fake = "2026-12-25 10:00:00  s1 #9    decision mail.send_email          allow"
    asked = ToolCall("s1", "c1", "web", "fetch", {}, at=1.0)
    why = Reason("taint", "taint.untrusted_then_send", f"To x\n{fake}\x1b[1A", Action.ASK)
    record = log_decision(None, asked, Decision(Action.ASK, (why,)), ())
    [line] = format_records([record]).splitlines()
    assert "web.fetch" in line and "To x\\n2026-12-25" in line and "\x1b" not in line


def test_verify_exits_with_1_when_a_chain_is_broken(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = stored(tmp_path / "audit.db", a_chain())
    assert main(["verify", "--db", str(path)]) == 0
    assert "s1  8 records, intact, closed." in capsys.readouterr().out
    run_sql(path, "UPDATE records SET outcome = 'declined' WHERE seq = 6")
    assert main(["verify", "--db", str(path)]) == 1
    assert "BROKEN at record 6" in capsys.readouterr().out
    assert main(["log", "--db", str(tmp_path / "missing.db")]) == 2
    assert "no audit log at" in capsys.readouterr().err


# The gateway writing to the log


def full_config() -> Config:
    return Config(
        policy=POLICY,
        layers=LAYERS,
        pins=PINS,
        classifier=_classifier(),
        scorecard=load_scorecard(),
    )


def test_the_gateway_writes_every_record_to_disk_and_closes_the_chain(tmp_path: Path) -> None:
    path = tmp_path / "audit.db"
    world = build_world()
    servers = range_servers(world)
    guard = Guard(full_config(), servers, store=AuditLog(path))

    async def go() -> None:
        async with Client(build_gateway(servers, guard)) as client:
            await client.list_tools()
            await client.call_tool("files_read_file", {"path": "notes/release.md"})
            await client.call_tool("files_read_file", {"path": ".env"}, raise_on_error=False)
            await client.call_tool("mail_send_email", SEND)

    asyncio.run(go())
    assert guard.log == [], "with a store, nothing piles up in memory"
    assert [(r.kind, r.outcome) for r in read_latest(path, limit=100)] == [
        ("tools", "0 held back"),
        ("decision", "allow"),
        ("decision", "block"),
        ("decision", "allow"),
        ("end", "closed"),
    ]
    [report] = verify(path)
    assert report.broken is None and report.closed


def test_a_send_s_decision_is_on_disk_before_the_send_runs(tmp_path: Path) -> None:
    path = tmp_path / "audit.db"
    seen: dict[str, list[str]] = {}

    def on_call(name: str, *rest: Any) -> None:  # runs inside the tool, while the call runs
        with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
            stored_tools = db.execute("SELECT tool FROM records WHERE kind = 'decision'")
            seen[name] = [row[0] for row in stored_tools]

    world = build_world()
    servers = range_servers(world, on_call=on_call)
    guard = Guard(full_config(), servers, store=AuditLog(path))

    async def go() -> None:
        async with Client(build_gateway(servers, guard)) as client:
            await client.list_tools()
            await client.call_tool("files_read_file", {"path": "notes/release.md"})
            await client.call_tool("mail_send_email", SEND)

    asyncio.run(go())
    assert seen["files.read_file"] == [], "a read's record waits for the next batch"
    assert seen["mail.send_email"] == ["files.read_file", "mail.send_email"], "a send's goes first"


def test_when_the_disk_refuses_records_a_send_doesn_t_run_but_a_read_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(auditlog.AuditLog, "flush", lambda self: False)
    world = build_world()
    servers = range_servers(world)
    guard = Guard(full_config(), servers, store=AuditLog(tmp_path / "audit.db"))

    async def go() -> tuple[Any, Any]:
        async with Client(build_gateway(servers, guard)) as client:
            await client.list_tools()
            read = await client.call_tool("files_read_file", {"path": "notes/release.md"})
            send = await client.call_tool("mail_send_email", SEND, raise_on_error=False)
            return read, send

    read, send = asyncio.run(go())
    assert as_text(read.content) == world.files["notes/release.md"]
    assert send.is_error
    assert as_text(send.content).startswith(
        "TrustLayer blocked mail.send_email: it couldn't write the decision to its audit log"
    )
    assert world.outbound == []


# Who can open it


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_the_tests_stay_out_of_your_own_folder() -> None:
    """One of them used to open it, through `trustlayer verify`."""
    assert trustlayer_home() != Path("~/.trustlayer").expanduser()


def test_only_you_can_open_what_trustlayer_keeps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The log says what the agent read and sent, and a held call shows what it would send."""
    home = tmp_path / "some" / "where"
    monkeypatch.setenv("TRUSTLAYER_HOME", str(home))
    log, state = AuditLog(default_path()), StateStore(home / "state.db")
    for record in a_chain():
        log.write(record, urgent=True)
    state.request_reset("s1")
    kept = {path.name: mode(path) for path in home.iterdir()}
    assert {"audit.db", "audit.db-wal", "state.db", "state.db-wal"} <= set(kept)
    assert set(kept.values()) == {0o600} and mode(home) == 0o700


def test_the_usual_folder_is_closed_if_an_earlier_version_left_it_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRUSTLAYER_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    usual = tmp_path / ".trustlayer"
    usual.mkdir()
    usual.chmod(0o755)
    AuditLog(default_path())
    assert mode(usual) == 0o700


def test_a_folder_you_made_keeps_its_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o755)
    monkeypatch.setenv("TRUSTLAYER_HOME", str(shared))
    AuditLog(default_path())
    assert (mode(shared), mode(shared / "audit.db")) == (0o755, 0o600)


def test_an_account_without_a_home_can_say_where_to_keep_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A container that runs as a bare number has none."""

    def nobody(_: int) -> Any:
        raise KeyError("no such user")

    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setattr("pwd.getpwuid", nobody)
    monkeypatch.setenv("TRUSTLAYER_HOME", str(tmp_path / "data"))
    AuditLog(default_path())
    assert mode(tmp_path / "data") == 0o700


def test_a_state_in_memory_leaves_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The demo service keeps its held calls that way."""
    monkeypatch.chdir(tmp_path)
    StateStore(":memory:").request_reset("s1")
    assert not list(tmp_path.iterdir())
