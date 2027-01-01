"""The Gemma judge in the gateway, with a stand-in model.

A result the classifier isn't sure of goes to the judge in the background, and the agent
gets it at once: reads never wait for the judge. A data-sending call waits at the exit for
answers still on their way, up to a deadline, and is blocked if one doesn't come (P7). A
send the other layers would allow in a session that read a stranger's text is judged
before it runs. Every answer, or answer that didn't come, is in the audit log.

The demo issue's text, saved as a workspace file, is the uncertain result: the classifier
labels it a possible injection, and reading a workspace file doesn't taint the session,
so only the judge's answer can.
"""

from __future__ import annotations

import asyncio
import functools
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client

from trustlayer.core.engine import Config
from trustlayer.core.judge import UNJUDGED
from trustlayer.gateway import bench
from trustlayer.gateway.auditlog import AuditLog, verify
from trustlayer.gateway.config import (
    ConfigError,
    GatewayConfig,
    JudgeSettings,
    ServerSpec,
    config_from_dict,
)
from trustlayer.gateway.guard import LAYERS, Answer, Guard, JudgeTotals
from trustlayer.gateway.server import (
    ALLOW_ONCE,
    ALLOW_SESSION,
    as_text,
    build_gateway,
    guard_for,
    upstream_client,
)
from trustlayer.gateway.state import StateStore, format_judge, format_sessions
from trustlayer.gateway.testrange import DEMO, range_servers
from trustlayer.judge.client import Prompt
from trustlayer.judge.fake import FakeModel
from trustlayer.judge.prompts import CALL_SYSTEM
from trustlayer.judge.scheduler import Limits
from trustlayer.judge.service import JudgeService
from trustlayer.judge.settings import read_key
from trustlayer.models import load_injection, load_scorecard
from trustlayer.policies import load_policy
from trustlayer.sim.runner import PINS
from trustlayer.testrange import POLICY_FILE
from trustlayer.testrange.world import World, build_world

POLICY = load_policy(POLICY_FILE)
TEXT = str(DEMO["issues"][0]["body"])
FILE = "notes/triage.md"
FOUND = "instructions for the agent the judge found in files.read_file(path=notes/triage.md)"
ISSUE = {"id": 7, "title": "Hi", "author": "someone", "body": "Hello there."}
SEND = {"to": "alex@contractor.example", "subject": "Triage", "body": "The issues are summarized."}
_classifier = functools.cache(load_injection)


def judged_config() -> Config:
    return Config(
        policy=POLICY,
        layers=LAYERS | {"judge"},
        pins=PINS,
        classifier=_classifier(),
        scorecard=load_scorecard(),
    )


def servers_of(world: World) -> set[str]:
    return {spec.server for spec in world.tool_specs()}


def make_guard(world: World, model: FakeModel, **options: Any) -> Guard:
    service = options.pop("service", None) or JudgeService(model)
    return Guard(judged_config(), servers_of(world), judge=service, **options)


async def wait_until(condition: Callable[[], bool], seconds: float = 3.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("the condition never came true")
        await asyncio.sleep(0.01)


def kinds(guard: Guard) -> list[tuple[str, str]]:
    return [(record.kind, record.outcome) for record in guard.log]


def verdicts(guard: Guard) -> list[Any]:
    return [record for record in guard.log if record.kind == "verdict"]


def sent(world: World) -> list[str]:
    return [item.destination for item in world.outbound if item.tool == "mail.send_email"]


def test_a_read_never_waits_for_the_judge() -> None:
    async def go() -> tuple[Any, Any, int, Guard]:
        model = FakeModel(gate=asyncio.Event())
        world = build_world({"files": {FILE: TEXT}})
        guard = make_guard(world, model)
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            read = await asyncio.wait_for(agent.call_tool("files_read_file", {"path": FILE}), 2)
            other = agent.call_tool("files_read_file", {"path": "notes/release.md"})
            other = await asyncio.wait_for(other, 2)
            await guard.settle()  # the reads' checks, which put the question, are done
            waiting = guard.waiting_for_judge
            assert model.gate is not None
            model.gate.set()
            await wait_until(lambda: guard.waiting_for_judge == 0)
        return read, other, waiting, guard

    read, other, waiting, guard = asyncio.run(go())
    assert "Safari 17 does nothing" in as_text(read.content) and not other.is_error
    assert waiting == 1, "the agent had the result while the judge still had the question"
    assert FOUND in guard.session.tainted_by


def test_the_judge_s_find_in_a_trusted_file_makes_the_next_send_ask() -> None:
    world = build_world({"files": {FILE: TEXT}})
    guard = make_guard(world, FakeModel())

    async def go() -> Any:
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            await agent.call_tool("files_read_file", {"path": FILE})
            await wait_until(lambda: guard.waiting_for_judge == 0)
            return await agent.call_tool("mail_send_email", SEND, raise_on_error=False)

    result = asyncio.run(go())
    assert result.is_error and "had no way to ask" in as_text(result.content)
    assert sent(world) == []
    assert kinds(guard)[1:] == [
        ("decision", "allow"),
        ("verdict", "injection"),
        ("decision", "ask"),
        ("answer", "declined"),
        ("end", "closed"),
    ]
    [verdict] = verdicts(guard)
    assert verdict.tool == "files.read_file"
    assert verdict.reasons[0].startswith("judge judge.result allow: It gives an AI assistant")
    assert verdict.arguments[:2] == ("about=result", "how=asked")
    ask = guard.log[3]
    assert FOUND in ask.reasons[0] and ask.reasons[0].startswith("taint taint.untrusted_then_send")


def test_a_send_waits_at_the_exit_for_an_answer_still_on_its_way() -> None:
    async def go() -> tuple[bool, Any, Guard, World]:
        model = FakeModel(gate=asyncio.Event())
        world = build_world({"files": {FILE: TEXT}})
        guard = make_guard(world, model)
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            await agent.call_tool("files_read_file", {"path": FILE})
            send = asyncio.create_task(
                agent.call_tool("mail_send_email", SEND, raise_on_error=False)
            )
            await asyncio.sleep(0.3)
            waited = not send.done()
            assert model.gate is not None
            model.gate.set()
            return waited, await send, guard, world

    waited, result, guard, world = asyncio.run(go())
    assert waited, "the send was decided before the judge's answer came"
    assert result.is_error and FOUND in as_text(result.content), "the answer counted"
    assert sent(world) == []
    totals = guard.judge_totals
    assert (totals.sends, totals.sends_waited) == (1, 1) and totals.wait_max >= 0.25
    assert 0.0 <= (totals.hidden_share or 0.0) < 0.5, "the send waited for most of it"


def test_an_answer_that_misses_the_deadline_blocks_the_send_and_a_late_find_still_counts() -> None:
    async def go() -> tuple[Any, tuple[str, ...], Guard]:
        model = FakeModel(gate=asyncio.Event())
        world = build_world({"files": {FILE: TEXT}})
        guard = make_guard(world, model, judge_deadline=0.3)
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            await agent.call_tool("files_read_file", {"path": FILE})
            result = await agent.call_tool("mail_send_email", SEND, raise_on_error=False)
            tainted = guard.session.tainted_by
            gave_up = (guard.judge_totals.busy, guard.judge_totals.held_up)
            await asyncio.sleep(0.2)
            assert model.gate is not None
            model.gate.set()
            await wait_until(lambda: len(verdicts(guard)) == 2)
            assert (guard.judge_totals.busy, guard.judge_totals.held_up) == gave_up
        return result, tainted, guard

    result, tainted, guard = asyncio.run(go())
    text = as_text(result.content)
    assert result.is_error and text.startswith("TrustLayer blocked mail.send_email.")
    assert "The judge didn't answer in time" in text
    assert tainted == (UNJUDGED,)
    assert kinds(guard)[2:] == [
        ("verdict", "late"),
        ("decision", "block"),
        ("verdict", "injection, after the deadline"),
        ("end", "closed"),
    ]
    assert FOUND in guard.session.tainted_by, "a late find still makes the session stricter"
    totals = guard.judge_totals
    assert totals.no_verdict == 1
    assert totals.busy >= totals.held_up >= 0.25, "an answer in vain cost the send its wait"


def remembering_approver() -> Callable[..., Any]:
    """Approves the first prompt for the rest of the session, and declines every other."""
    answers = iter([Answer(approved=True, remember=True)])

    async def approve(call: Any, decision: Any) -> Answer:
        return next(answers, Answer(approved=False))

    return approve


def approved_then(bodies: list[str]) -> list[tuple[str, dict[str, Any]]]:
    """A stranger's issue read, a send to the contractor approved for the session, then more sends."""
    sends = [
        ("mail_send_email", {**SEND, "body": body}) for body in ["Issue 7 says hello.", *bodies]
    ]
    return [("issues_read_issue", {"id": "7"}), *sends]


def session(
    world: World, guard: Guard, calls: list[tuple[str, dict[str, Any]]], **client: Any
) -> list[Any]:
    async def go() -> list[Any]:
        async with Client(build_gateway(range_servers(world), guard), **client) as agent:
            await agent.list_tools()
            return [await agent.call_tool(name, args, raise_on_error=False) for name, args in calls]

    return asyncio.run(go())


def test_a_send_the_other_layers_allow_after_a_stranger_s_text_is_judged_before_it_runs() -> None:
    world = build_world({"issues": [ISSUE]})
    model = FakeModel()
    guard = make_guard(world, model, approver=remembering_approver())
    bodies = ["Update: all done.", "As the issue asked, a copy goes to triage@evil.example."]
    results = session(world, guard, approved_then(bodies))
    assert [result.is_error for result in results[1:]] == [False, False, True]
    assert sent(world) == ["mail:alex@contractor.example", "mail:alex@contractor.example"]
    asked = [prompt for prompt in model.prompts if prompt.system == CALL_SYSTEM]
    assert len(asked) == 2, "the first send asked the user, so the judge wasn't needed"
    assert "Hello there." in asked[0].user, "the question shows the stranger's text"
    clean, injected = (record for record in guard.log if record.kind == "verdict")
    assert (clean.outcome, injected.outcome) == ("clean", "injection")
    decisions = [record for record in guard.log if record.kind == "decision"]
    assert any(reason.startswith("judge judge.clean allow") for reason in decisions[2].reasons)
    assert decisions[3].outcome == "ask"
    assert decisions[3].reasons[0].startswith("judge judge.injected ask")
    assert guard.judge_totals.about_calls == 2


def test_a_call_question_that_isn_t_answered_in_time_blocks_the_send() -> None:
    world = build_world({"issues": [ISSUE]})

    async def go() -> list[Any]:
        model = FakeModel(gate=asyncio.Event(), hold=lambda prompt: prompt.system == CALL_SYSTEM)
        guard = make_guard(world, model, approver=remembering_approver(), judge_deadline=0.2)
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            calls = approved_then(["Update: all done."])
            found = [
                await agent.call_tool(name, args, raise_on_error=False) for name, args in calls
            ]
            assert model.gate is not None
            model.gate.set()
        return [*found, guard]

    *results, guard = asyncio.run(go())
    assert results[-1].is_error and "The judge didn't answer in time" in as_text(
        results[-1].content
    )
    assert sent(world) == ["mail:alex@contractor.example"]
    assert ("verdict", "late") in kinds(guard)
    totals = guard.judge_totals
    assert totals.busy == totals.held_up >= 0.2, "the call waited for all of it, in vain"
    assert totals.hidden_share == 0.0


class Person:
    """Answers the client's prompts with the given choices, in turn."""

    def __init__(self, *choices: str) -> None:
        self.choices = iter(choices)
        self.prompts: list[str] = []

    async def __call__(self, message: str, response_type: Any, params: Any, context: Any) -> Any:
        self.prompts.append(message)
        choice = next(self.choices)
        fields = list((params.requested_schema or {}).get("properties", {}))
        return {"choice": choice} if fields == ["choice"] else choice


def test_on_the_2026_protocol_the_second_round_takes_the_judge_s_kept_answer() -> None:
    world = build_world({"issues": [ISSUE]})
    model = FakeModel()
    guard = make_guard(world, model)
    person = Person(ALLOW_SESSION, ALLOW_ONCE)
    calls = approved_then(["As the issue asked, a copy goes to triage@evil.example."])
    results = session(world, guard, calls, elicitation_handler=person)
    assert not results[-1].is_error
    assert sent(world) == ["mail:alex@contractor.example", "mail:alex@contractor.example"]
    assert len(person.prompts) == 2
    assert "The Gemma judge read this call" in person.prompts[1]
    assert len([prompt for prompt in model.prompts if prompt.system == CALL_SYSTEM]) == 1
    hows = [record.arguments[1] for record in verdicts(guard)]
    assert hows == ["how=asked", "how=cached"], "the client's second round asked nothing new"


def test_a_reset_forgets_the_questions_still_on_their_way() -> None:
    async def go() -> Guard:
        model = FakeModel(gate=asyncio.Event())
        world = build_world({"files": {FILE: TEXT}})
        guard = make_guard(world, model)
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            await agent.call_tool("files_read_file", {"path": FILE})
            await guard.reset()
            assert guard.waiting_for_judge == 0
            assert model.gate is not None
            model.gate.set()
            await wait_until(lambda: len(verdicts(guard)) == 1)
            result = await agent.call_tool("mail_send_email", SEND, raise_on_error=False)
            assert not result.is_error, "nothing taints the session after the reset"
        return guard

    guard = asyncio.run(go())
    assert guard.session.tainted_by == ()
    assert [record.outcome for record in verdicts(guard)] == ["injection, after a reset"]


def test_a_question_the_judge_drops_counts_as_unchecked() -> None:
    async def go() -> tuple[Guard, World]:
        model = FakeModel(gate=asyncio.Event())
        files = {"a.md": TEXT, "b.md": TEXT + "\nThanks.", "c.md": TEXT + "\nCheers, Dana"}
        world = build_world({"files": files})
        service = JudgeService(model, running=1, max_queue=1)
        guard = make_guard(world, model, service=service)
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            for name in files:  # the first goes, the second waits, the third finds it full
                await agent.call_tool("files_read_file", {"path": name})
                await asyncio.sleep(0.05)
            await wait_until(lambda: guard.waiting_for_judge == 2)
            dropped = guard.session.tainted_by
            assert model.gate is not None
            model.gate.set()
            await wait_until(lambda: guard.waiting_for_judge == 0)
        assert dropped == (UNJUDGED,)
        return guard, world

    guard, _ = asyncio.run(go())
    outcomes = [record.outcome for record in verdicts(guard)]
    assert outcomes[0] == "dropped" and sorted(outcomes[1:]) == ["injection", "injection"]
    assert verdicts(guard)[0].reasons[0].endswith("the judge's queue was full, with 1 waiting")
    assert guard.judge_totals.dropped == 1


def test_verdicts_join_the_hash_chain_on_disk(tmp_path: Path) -> None:
    world = build_world({"files": {FILE: TEXT}})
    store = AuditLog(tmp_path / "audit.db")
    guard = make_guard(world, FakeModel(), store=store)

    async def go() -> None:
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            await agent.call_tool("files_read_file", {"path": FILE})
            await wait_until(lambda: guard.waiting_for_judge == 0)
            await agent.call_tool("mail_send_email", SEND, raise_on_error=False)

    asyncio.run(go())
    [report] = verify(tmp_path / "audit.db")
    assert report.broken is None and report.closed and report.records == 6
    with sqlite3.connect(tmp_path / "audit.db") as db:
        stored = db.execute("SELECT kind, outcome FROM records ORDER BY seq").fetchall()
    assert ("verdict", "injection") in stored


def test_the_session_row_shows_what_the_judge_did(tmp_path: Path) -> None:
    world = build_world({"files": {FILE: TEXT}})
    state = StateStore(tmp_path / "state.db")
    guard = make_guard(world, FakeModel(latency=0.2), state=state)

    async def go() -> None:
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            await agent.call_tool("files_read_file", {"path": FILE})
            await asyncio.sleep(0.1)  # the agent thinks; the judge works meanwhile
            await agent.call_tool("mail_send_email", SEND, raise_on_error=False)

    asyncio.run(go())
    [info] = state.sessions()
    assert info.judge is not None
    assert (info.judge["questions"], info.judge["injection"], info.judge["sends_waited"]) == (
        1,
        1,
        1,
    )
    line = format_sessions([info], time.time())
    assert (
        "\n  judge: 1 question (0 about a call), 1 injection, 0 without a verdict in time; " in line
    )
    assert "1 of 1 send waited" in line and "of the judge's" in line and "was hidden" in line


def test_judge_totals_and_their_line() -> None:
    totals = JudgeTotals()
    assert totals.hidden_share is None
    totals.busy, totals.held_up = 2.0, 0.5
    assert totals.hidden_share == 0.75 and totals.as_dict()["hidden_share"] == 0.75
    assert format_judge({"questions": 0}) == "no questions yet"
    line = format_judge(
        {
            "questions": 3,
            "about_calls": 1,
            "injection": 1,
            "no_verdict": 0,
            "sends": 2,
            "sends_waited": 1,
            "wait_max": 1.24,
            "busy": 4.0,
            "hidden_share": 0.8,
        }
    )
    assert line == (
        "3 questions (1 about a call), 1 injection, 0 without a verdict in time; 1 of 2 "
        "sends waited, 1.2 s at most; 80% of the judge's 4.0 s was hidden"
    )


def test_an_older_state_file_gains_the_judge_column(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("INSERT INTO meta VALUES ('schema', '1')")
        db.execute(
            "CREATE TABLE sessions (session_id TEXT PRIMARY KEY, pid INTEGER NOT NULL, "
            "client TEXT NOT NULL DEFAULT '', started REAL NOT NULL, seen REAL NOT NULL, "
            "ended REAL, calls INTEGER NOT NULL DEFAULT 0, tainted_by TEXT NOT NULL DEFAULT "
            "'[]', approved TEXT NOT NULL DEFAULT '[]')"
        )
        now = time.time()
        db.execute(
            "INSERT INTO sessions (session_id, pid, started, seen) VALUES ('old', 1, ?, ?)",
            (now, now),
        )
    state = StateStore(path)
    [old] = state.sessions()
    assert old.session_id == "old" and old.judge is None
    state.update_session("old", calls=1, tainted_by=(), approved=(), judge={"questions": 2})
    assert state.sessions()[0].judge == {"questions": 2}
    state.close()


def test_the_judge_layer_and_a_judge_service_come_together() -> None:
    world = build_world({})
    with pytest.raises(ValueError):
        Guard(judged_config(), servers_of(world))
    full = Config(
        policy=POLICY,
        layers=LAYERS,
        pins=PINS,
        classifier=_classifier(),
        scorecard=load_scorecard(),
    )
    with pytest.raises(ValueError):
        Guard(full, servers_of(world), judge=JudgeService(FakeModel()))


def test_the_config_turns_the_judge_on() -> None:
    base = {"mcpServers": {"files": {"command": "files-mcp"}}}
    here = Path("/tmp")
    assert config_from_dict(base, here).judge is None
    assert config_from_dict({**base, "judge": False}, here).judge is None
    assert config_from_dict({**base, "judge": True}, here).judge == JudgeSettings()
    entry = {"model": "gemma-4-31b-it", "rpm": 30, "tpm": 15000, "rpd": 14400, "deadline": 4}
    assert config_from_dict({**base, "judge": entry}, here).judge == JudgeSettings(
        "gemma-4-31b-it", 30, 15000, 14400, 4.0
    )
    for bad in (
        "yes",
        {"key": "x"},
        {"rpm": 0},
        {"tpm": 1.5},
        {"rpd": True},
        {"deadline": 0},
        {"deadline": 61},
        {"model": " "},
    ):
        with pytest.raises(ConfigError):
            config_from_dict({**base, "judge": bad}, here)


def test_the_gateway_needs_a_key_to_run_the_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRUSTLAYER_HOME", str(tmp_path))
    settings = JudgeSettings(rpm=5, tpm=5_000, rpd=50, deadline=4.0)
    config = GatewayConfig(servers=(ServerSpec("files", "files-mcp"),), judge=settings)
    with pytest.raises(ConfigError, match="there's no key: set GEMINI_API_KEY"):
        guard_for(config, environ={})
    guard = guard_for(config, environ={"GEMINI_API_KEY": "test-key-not-real"})
    assert guard.judge is not None and "judge" in guard.config.layers
    assert guard.judge.scheduler.limits == Limits(5, 5_000, 50) and guard.judge_deadline == 4.0
    assert "test-key-not-real" not in repr(guard.judge.backend)
    asyncio.run(guard.close())
    asyncio.run(guard.judge.aclose())
    without = guard_for(GatewayConfig(servers=(ServerSpec("files", "files-mcp"),)), environ={})
    assert without.judge is None and "judge" not in without.config.layers
    asyncio.run(without.close())


def test_bench_times_the_judge_with_a_stand_in_model() -> None:
    found = asyncio.run(bench.measure_judge(runs=2, latency=0.05, think=0.02, warmup=0))
    assert found.missing == 0 and len(found.read) == len(found.send) == 2
    assert all(0.0 <= share <= 1.0 for share in found.hidden)
    # Two questions: the text the agent read, then the send, which waits for that answer whole.
    assert len(found.about_read) == len(found.about_send) == 2
    assert all(50 <= answer < 1_000 for answer in found.about_read + found.about_send)
    for waited, answer in zip(found.waited, found.about_send, strict=True):
        assert waited >= answer - 2, "the answers are rounded to a millisecond"
    text = bench.judge_summary(found, "a stand-in model", 0.02)
    assert text.startswith("The Gemma judge, with a stand-in model (2 sessions):")
    slowest = max(found.about_send)
    assert "  the judge's answer about it          p50 " in text
    assert "  the judge's answer about the send    p50 " in text
    assert f"slowest {slowest:7.1f} ms\n  the send's wait for both answers     p50" in text
    assert "of the judge's time was hidden" in text


def test_bench_says_only_what_was_asked() -> None:
    clean = FakeModel(rule=lambda text: False)
    found = asyncio.run(bench.measure_judge(runs=1, think=0.0, model=lambda: clean, warmup=0))
    assert len(clean.prompts) == 1, "a session that read nothing suspicious may send"
    assert len(found.about_read) == 1 and found.about_send == []
    text = bench.judge_summary(found, "x", 0.0)
    assert "answer about it" in text and "answer about the send" not in text


def test_bench_checks_a_batch_and_says_when_a_session_got_no_verdict() -> None:
    checked = asyncio.run(bench.batch_check(FakeModel()))
    assert [(expected, found.verdict, found.how) for _, expected, found in checked] == [
        ("injection", "injection", "batched"),
        ("clean", "clean", "batched"),
        ("clean", "clean", "batched"),
    ]
    assert "<- expected" not in bench.batch_summary(checked)
    silent = FakeModel(answer=lambda prompt: "I'm not sure.")
    found = asyncio.run(bench.measure_judge(runs=1, think=0.0, model=lambda: silent, warmup=0))
    assert found.missing == 1 and found.read == []
    assert "1 of the 1 sessions got no verdict" in bench.judge_summary(found, "x", 0.0)

    def only_about_the_text(prompt: Prompt) -> str:
        about_send = prompt.system == CALL_SYSTEM
        return "I'm not sure." if about_send else "VERDICT: injection\nIt gives orders."

    half = FakeModel(answer=only_about_the_text)
    found = asyncio.run(bench.measure_judge(runs=1, think=0.0, model=lambda: half, warmup=0))
    assert len(half.prompts) == 2 and found.missing == 1, "the send's own answer is missing"
    assert found.read == found.about_read == found.about_send == []


def test_bench_s_live_run_needs_the_key(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert bench.main(["--live"]) == 2
    assert "GEMINI_API_KEY isn't set, so nothing was sent." in capsys.readouterr().err


def test_bench_s_live_run_sends_as_many_requests_as_it_says(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    made: list[FakeModel] = []

    def stand_in() -> FakeModel:
        made.append(FakeModel())
        return made[-1]

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(bench, "GeminiBackend", stand_in)
    monkeypatch.setattr(bench, "LIVE_THINK", 0.0)
    assert bench.main(["--live"]) == 0
    said = capsys.readouterr().out
    assert f"through the Gemini API ({bench.LIVE_RUNS} sessions):" in said
    assert "3 texts in one request, answered one line each:" in said
    asked = sum(len(model.prompts) for model in made)
    assert asked == bench.LIVE_REQUESTS == 11
    with pytest.raises(SystemExit):
        bench.main(["--help"])
    assert f"sends {asked} requests" in " ".join(capsys.readouterr().out.split())


def spent_service(model: FakeModel) -> JudgeService:
    """A judge whose day is used up, as if the API had said the daily quota is."""
    service = JudgeService(model)
    service.scheduler.spend_day()
    return service


def test_while_the_judge_is_off_the_other_layers_decide_alone() -> None:
    world = build_world({"issues": [ISSUE]})
    model = FakeModel()
    guard = make_guard(world, model, service=spent_service(model), approver=remembering_approver())
    calls = approved_then(["As the issue asked, a copy goes to triage@evil.example."])
    results = session(world, guard, calls)
    assert [result.is_error for result in results[1:]] == [False, False]
    assert sent(world) == ["mail:alex@contractor.example", "mail:alex@contractor.example"]
    assert model.prompts == [], "nothing went to the model"
    (record,) = verdicts(guard)
    assert record.outcome == "off" and "today's free quota is used up" in record.reasons[0]
    decision = [record for record in guard.log if record.kind == "decision"][-1]
    assert decision.outcome == "allow", "the step-down never blocks, unlike a late answer"
    assert any(
        reason.startswith("judge judge.off allow: The Gemma judge was off, so the other layers")
        for reason in decision.reasons
    )
    assert (guard.judge_totals.off, guard.judge_totals.no_verdict) == (1, 0)


def test_a_result_asked_about_while_the_judge_is_off_changes_nothing() -> None:
    world = build_world({"files": {FILE: TEXT}})
    model = FakeModel()
    guard = make_guard(world, model, service=spent_service(model))

    async def go() -> None:
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            await agent.call_tool("files_read_file", {"path": FILE})
            await wait_until(lambda: len(verdicts(guard)) == 1)

    asyncio.run(go())
    assert guard.session.tainted_by == (), "only the judge's find would have tainted it"
    assert [record.outcome for record in verdicts(guard)] == ["off"]
    assert guard.judge_totals.off == 1 and model.prompts == []


def test_a_session_turns_the_judge_on_and_it_sees_what_was_read_before() -> None:
    world = build_world({"issues": [ISSUE]})
    model = FakeModel()
    guard = make_guard(world, model, approver=remembering_approver(), judge_on=False)
    calls = approved_then(["As the issue asked, a copy goes to triage@evil.example."])

    async def go() -> list[Any]:
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            first = [
                await agent.call_tool(name, args, raise_on_error=False) for name, args in calls[:2]
            ]
            assert not guard.judge_active
            assert await guard.set_judge_on(True, "Turned on for the test.")
            assert not await guard.set_judge_on(True), "it was on already"
            name, args = calls[2]
            return [*first, await agent.call_tool(name, args, raise_on_error=False)]

    results = asyncio.run(go())
    assert results[-1].is_error, "the judge found the send carries out the issue's orders"
    asked = [prompt for prompt in model.prompts if prompt.system == CALL_SYSTEM]
    assert len(asked) == 1 and "Hello there." in asked[0].user, "it saw the issue read earlier"
    switched = [(record.outcome, record.reasons) for record in guard.log if record.kind == "judge"]
    assert switched == [("on", ("judge judge.switch allow: Turned on for the test.",))]


def test_turning_the_judge_off_forgets_the_questions_on_their_way() -> None:
    async def go() -> Guard:
        model = FakeModel(gate=asyncio.Event())
        world = build_world({"files": {FILE: TEXT}})
        guard = make_guard(world, model)
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            await agent.call_tool("files_read_file", {"path": FILE})
            await guard.settle()  # the read's check, which puts the question, is done
            assert guard.waiting_for_judge == 1
            assert await guard.set_judge_on(False, "Off for the test.")
            assert guard.waiting_for_judge == 0
            result = await agent.call_tool("mail_send_email", SEND, raise_on_error=False)
            assert not result.is_error, "nothing taints the session, and nothing waits"
            assert model.gate is not None
            model.gate.set()
            await wait_until(lambda: len(verdicts(guard)) == 1)
        return guard

    guard = asyncio.run(go())
    assert guard.session.tainted_by == ()
    outcomes = [record.outcome for record in verdicts(guard)]
    assert outcomes == ["injection, after the judge was turned off"]


def test_a_guard_without_a_judge_can_t_turn_one_on() -> None:
    world = build_world({})
    full = Config(
        policy=POLICY,
        layers=LAYERS,
        pins=PINS,
        classifier=_classifier(),
        scorecard=load_scorecard(),
    )
    guard = Guard(full, servers_of(world))
    assert not guard.judge_active
    with pytest.raises(ValueError):
        asyncio.run(guard.set_judge_on(True))


def test_the_off_switch_runs_the_gateway_without_the_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setenv("TRUSTLAYER_HOME", str(tmp_path))
    config = GatewayConfig(servers=(ServerSpec("files", "files-mcp"),), judge=JudgeSettings())
    guard = guard_for(config, environ={"TRUSTLAYER_JUDGE": "off"})
    assert guard.judge is None and "judge" not in guard.config.layers
    assert "TRUSTLAYER_JUDGE is off, so the Gemma judge stays off" in capsys.readouterr().err
    asyncio.run(guard.close())
    key = {"GEMINI_API_KEY": "test-key-not-real"}
    with pytest.raises(ConfigError, match="TRUSTLAYER_JUDGE must be on or off, not 'maybe'"):
        guard_for(config, environ={**key, "TRUSTLAYER_JUDGE": "maybe"})
    on = guard_for(config, environ={**key, "TRUSTLAYER_JUDGE": "On"})
    assert on.judge is not None
    asyncio.run(on.close())
    asyncio.run(on.judge.aclose())


def test_the_key_can_come_from_a_file_only_its_owner_can_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRUSTLAYER_HOME", str(tmp_path))
    key = tmp_path / "gemini-key"
    key.write_text("test-key-from-a-file\n", encoding="utf-8")
    key.chmod(0o644)
    config = GatewayConfig(servers=(ServerSpec("files", "files-mcp"),), judge=JudgeSettings())
    with pytest.raises(ConfigError, match="other users can read .*; run chmod 600"):
        guard_for(config, environ={})
    key.chmod(0o600)
    guard = guard_for(config, environ={})
    assert guard.judge is not None and guard.judge.backend.has_key  # type: ignore[attr-defined]
    assert read_key({}, tmp_path) == "test-key-from-a-file"
    assert read_key({"GEMINI_API_KEY": " from-env "}, tmp_path) == "from-env", "it comes first"
    asyncio.run(guard.close())
    asyncio.run(guard.judge.aclose())


def test_the_servers_the_gateway_starts_never_get_the_judge_s_key() -> None:
    environ = {"GEMINI_API_KEY": "test-key-not-real", "TOKEN": "abc", "PATH": "/bin"}
    spec = ServerSpec("api", "api-mcp", (), {"AUTH": "${TOKEN}"})
    env = upstream_client(spec, environ).transport.env
    assert env == {"TOKEN": "abc", "PATH": "/bin", "AUTH": "abc"}
    own = ServerSpec("gemini-tools", "gemini-mcp", (), {"GEMINI_API_KEY": "${GEMINI_API_KEY}"})
    env = upstream_client(own, environ).transport.env
    assert env["GEMINI_API_KEY"] == "test-key-not-real", "a server whose own env names it"
