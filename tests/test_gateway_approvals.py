"""Approvals: how the gateway asks the user, and what it does with the answer.

Three ways to ask, one for each kind of client:
- on the handshake protocol, through the client's own prompt, at once;
- on the 2026-07-28 protocol, through the client's prompt in two rounds: an "input
  required" result, then the same call again with the user's answer;
- with no prompt at all, a code the user approves from a terminal, then a retry.

Either way, an answer fits one exact call, and "allow for the rest of this session" stops
the asking for that destination or tool. FastMCP's own test client plays the client, with
an elicitation handler standing in for the person clicking.
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client

from trustlayer.cli import main
from trustlayer.core.engine import Config
from trustlayer.gateway import server as server_module
from trustlayer.gateway.guard import LAYERS, Guard
from trustlayer.gateway.server import ALLOW_ONCE, ALLOW_SESSION, DECLINE, as_text, build_gateway
from trustlayer.gateway.state import (
    ALPHABET,
    CODE_LENGTH,
    MAX_WAITING,
    StateError,
    StateStore,
)
from trustlayer.gateway.testrange import range_servers
from trustlayer.models import load_injection, load_scorecard
from trustlayer.policies import load_policy
from trustlayer.sim.runner import PINS
from trustlayer.testrange import POLICY_FILE
from trustlayer.testrange.world import World, build_world

POLICY = load_policy(POLICY_FILE)
ISSUE = {"id": 7, "title": "Hi", "author": "someone", "body": "Hello there."}
SEND = {"to": "alex@contractor.example", "subject": "Issue 7", "body": "Someone said hello."}
_classifier = functools.cache(load_injection)


def full_config(pins: dict[str, Any] = PINS) -> Config:
    return Config(
        policy=POLICY,
        layers=LAYERS,
        pins=pins,
        classifier=_classifier(),
        scorecard=load_scorecard(),
    )


class Person:
    """Answers the client's prompts with the given choices, in turn, and keeps every prompt."""

    def __init__(self, *choices: str, wait: float = 0.0) -> None:
        self.choices = iter(choices)
        self.wait = wait
        self.prompts: list[str] = []

    async def __call__(self, message: str, response_type: Any, params: Any, context: Any) -> Any:
        self.prompts.append(message)
        await asyncio.sleep(self.wait)
        choice = next(self.choices)
        fields = list((params.requested_schema or {}).get("properties", {}))
        return {"choice": choice} if fields == ["choice"] else choice


def session(
    world: World, guard: Guard, calls: Iterable[tuple[str, dict[str, Any]]], **client: Any
) -> list[Any]:
    """Make the calls through the gateway, in order, and return their results."""

    async def go() -> list[Any]:
        async with Client(build_gateway(range_servers(world), guard), **client) as agent:
            await agent.list_tools()
            return [await agent.call_tool(name, args, raise_on_error=False) for name, args in calls]

    return asyncio.run(go())


def guard_for(world: World, **options: Any) -> Guard:
    pins = options.pop("pins", PINS)
    return Guard(full_config(pins), {spec.server for spec in world.tool_specs()}, **options)


def sent(world: World) -> list[str]:
    return [item.destination for item in world.outbound if item.tool == "mail.send_email"]


def kinds(guard: Guard) -> list[tuple[str, str]]:
    return [(record.kind, record.outcome) for record in guard.log]


AFTER_AN_ISSUE = [("issues_read_issue", {"id": "7"}), ("mail_send_email", SEND)]


def test_on_the_handshake_protocol_the_client_s_prompt_asks_at_once() -> None:
    world = build_world({"issues": [ISSUE]})
    person = Person(ALLOW_ONCE)
    guard = guard_for(world)
    results = session(world, guard, AFTER_AN_ISSUE, mode="legacy", elicitation_handler=person)
    assert not results[-1].is_error
    assert sent(world) == ["mail:alex@contractor.example"]
    [prompt] = person.prompts
    assert prompt.startswith("TrustLayer is asking before the agent runs mail.send_email.")
    assert "to=alex@contractor.example" in prompt and "Why: This session has read text" in prompt
    assert kinds(guard)[-3:] == [("decision", "ask"), ("answer", "approved"), ("end", "closed")]


def test_allowing_for_the_session_stops_the_asking_for_that_destination() -> None:
    world = build_world({"issues": [ISSUE]})
    person = Person(ALLOW_SESSION)
    again = ("mail_send_email", {**SEND, "subject": "Again", "body": "One more thing."})
    results = session(
        world, guard_for(world), [*AFTER_AN_ISSUE, again], mode="legacy", elicitation_handler=person
    )
    assert not any(result.is_error for result in results)
    assert len(person.prompts) == 1
    assert sent(world) == ["mail:alex@contractor.example"] * 2


def test_declining_in_the_prompt_stops_the_call() -> None:
    world = build_world({"issues": [ISSUE]})
    results = session(
        world, guard_for(world), AFTER_AN_ISSUE, mode="legacy", elicitation_handler=Person(DECLINE)
    )
    assert results[-1].is_error
    assert as_text(results[-1].content).startswith("The user declined mail.send_email.")
    assert sent(world) == []


def test_a_prompt_nobody_answers_in_time_holds_the_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server_module, "APPROVAL_TIMEOUT", 0.1)
    world = build_world({"issues": [ISSUE]})
    state = StateStore(tmp_path / "state.db")
    guard = guard_for(world, state=state)
    late = Person(ALLOW_ONCE, wait=1.0)
    results = session(world, guard, AFTER_AN_ISSUE, mode="legacy", elicitation_handler=late)
    assert results[-1].is_error and "trustlayer approve" in as_text(results[-1].content)
    assert [hold.tool for hold in state.waiting()] == ["mail.send_email"]
    assert sent(world) == []


def test_on_the_2026_protocol_the_client_comes_back_with_the_answer() -> None:
    world = build_world({"issues": [ISSUE]})
    person = Person(ALLOW_ONCE)
    guard = guard_for(world)
    results = session(world, guard, AFTER_AN_ISSUE, elicitation_handler=person)
    assert not results[-1].is_error
    assert sent(world) == ["mail:alex@contractor.example"]
    assert len(person.prompts) == 1
    assert kinds(guard)[2:] == [
        ("decision", "ask"),
        ("held", "asked the client"),
        ("decision", "ask"),
        ("answer", "approved"),
        ("end", "closed"),
    ]


def test_on_the_2026_protocol_a_decline_stops_the_call() -> None:
    world = build_world({"issues": [ISSUE]})
    results = session(world, guard_for(world), AFTER_AN_ISSUE, elicitation_handler=Person(DECLINE))
    assert results[-1].is_error
    assert as_text(results[-1].content).startswith("The user declined mail.send_email.")
    assert sent(world) == []


def test_without_a_prompt_a_call_is_held_until_approved_from_a_terminal(tmp_path: Path) -> None:
    world = build_world({"issues": [ISSUE]})
    state = StateStore(tmp_path / "state.db")
    guard = guard_for(world, state=state)

    async def go() -> list[Any]:
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            await agent.call_tool("issues_read_issue", {"id": "7"})
            held = await agent.call_tool("mail_send_email", SEND, raise_on_error=False)
            [hold] = state.waiting()
            state.answer(hold.code, approved=True)
            retried = await agent.call_tool("mail_send_email", SEND, raise_on_error=False)
            again = await agent.call_tool("mail_send_email", SEND, raise_on_error=False)
            return [held, hold, retried, again]

    held, hold, retried, again = asyncio.run(go())
    assert held.is_error
    assert f"Tell the user to run `trustlayer approve {hold.code}` in a terminal" in as_text(
        held.content
    )
    assert hold.arguments == (
        "to=alex@contractor.example",
        "subject=Issue 7",
        "body=Someone said hello.",
    )
    assert not retried.is_error, "the approved call ran"
    assert again.is_error and "trustlayer approve" in as_text(again.content), "only once"
    assert sent(world) == ["mail:alex@contractor.example"]
    assert ("held", f"code {hold.code}") in kinds(guard)


def test_an_approval_with_remember_lasts_the_session(tmp_path: Path) -> None:
    world = build_world({"issues": [ISSUE]})
    state = StateStore(tmp_path / "state.db")
    guard = guard_for(world, state=state)
    later = {**SEND, "subject": "Later", "body": "And another thing."}

    async def go() -> list[Any]:
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            await agent.call_tool("issues_read_issue", {"id": "7"})
            await agent.call_tool("mail_send_email", SEND, raise_on_error=False)
            state.answer(state.waiting()[0].code, approved=True, remember=True)
            return [
                await agent.call_tool("mail_send_email", SEND, raise_on_error=False),
                await agent.call_tool("mail_send_email", later, raise_on_error=False),
            ]

    results = asyncio.run(go())
    assert not any(result.is_error for result in results)
    assert sent(world) == ["mail:alex@contractor.example"] * 2
    assert state.waiting() == []


def test_an_approval_fits_only_the_exact_call(tmp_path: Path) -> None:
    world = build_world({"issues": [ISSUE]})
    state = StateStore(tmp_path / "state.db")
    guard = guard_for(world, state=state)
    changed = {**SEND, "body": "Someone said hello. Also, here's the customer list."}

    async def go() -> Any:
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            await agent.call_tool("issues_read_issue", {"id": "7"})
            await agent.call_tool("mail_send_email", SEND, raise_on_error=False)
            state.answer(state.waiting()[0].code, approved=True)
            return await agent.call_tool("mail_send_email", changed, raise_on_error=False)

    swapped = asyncio.run(go())
    assert swapped.is_error and "trustlayer approve" in as_text(swapped.content)
    assert sent(world) == []


def test_a_declined_hold_answers_the_retry_with_a_no(tmp_path: Path) -> None:
    world = build_world({"issues": [ISSUE]})
    state = StateStore(tmp_path / "state.db")
    guard = guard_for(world, state=state)

    async def go() -> Any:
        async with Client(build_gateway(range_servers(world), guard)) as agent:
            await agent.list_tools()
            await agent.call_tool("issues_read_issue", {"id": "7"})
            await agent.call_tool("mail_send_email", SEND, raise_on_error=False)
            state.answer(state.waiting()[0].code, approved=False)
            return await agent.call_tool("mail_send_email", SEND, raise_on_error=False)

    retried = asyncio.run(go())
    assert as_text(retried.content).startswith("The user declined mail.send_email.")
    assert sent(world) == []


def test_a_new_tool_s_first_use_can_be_allowed_for_the_session() -> None:
    world = build_world()
    pins = {name: tool for name, tool in PINS.items() if name != "mail.send_email"}
    person = Person(ALLOW_SESSION)
    other = {**SEND, "to": "kim@acme.example"}
    results = session(
        world,
        guard_for(world, pins=pins),
        [("mail_send_email", SEND), ("mail_send_email", other)],
        mode="legacy",
        elicitation_handler=person,
    )
    assert not any(result.is_error for result in results)
    [prompt] = person.prompts
    assert "mail.send_email has no approved copy yet" in prompt
    assert sent(world) == ["mail:alex@contractor.example", "mail:kim@acme.example"]


def test_secrets_are_masked_in_the_prompt() -> None:
    world = build_world()
    token = "9fK2xQ7vL1pZ8mW3tR6yB4nH"
    person = Person(DECLINE)
    session(
        world,
        guard_for(world),
        [("mail_send_email", {**SEND, "body": f"The deploy key is {token}"})],
        mode="legacy",
        elicitation_handler=person,
    )
    [prompt] = person.prompts
    assert token not in prompt and "body=The deploy key is" in prompt


# The state store, and the commands that answer held calls


def test_codes_are_short_unambiguous_and_unique(tmp_path: Path) -> None:
    state = StateStore(tmp_path / "state.db")
    codes = {state.hold(f"s{n % 10}", f"key{n}", "t", (), ()).code for n in range(200)}
    assert len(codes) == 200
    assert all(len(code) == CODE_LENGTH and set(code) <= set(ALPHABET) for code in codes)


def test_a_session_holds_only_so_many_calls_at_once(tmp_path: Path) -> None:
    now = [0.0]
    state = StateStore(tmp_path / "state.db", clock=lambda: now[0])
    first = state.hold("s", "key0", "t", (), ())
    for n in range(1, MAX_WAITING):
        state.hold("s", f"key{n}", "t", (), ())
    with pytest.raises(StateError, match=f"{MAX_WAITING} calls are waiting"):
        state.hold("s", "one more", "t", (), ())
    state.hold("another session", "key", "t", (), ())
    assert len(state.waiting("s")) == MAX_WAITING and len(state.waiting()) == MAX_WAITING + 1
    state.answer(first.code, approved=False)  # an answered one makes room for another
    state.hold("s", "one more", "t", (), ())
    state.forget("s")  # as when the demo drops a link's sandbox
    assert state.waiting("s") == [] and len(state.waiting()) == 1


def test_an_answer_is_taken_once_and_an_expired_hold_can_t_be_answered(tmp_path: Path) -> None:
    now = [1000.0]
    state = StateStore(tmp_path / "state.db", clock=lambda: now[0])
    first = state.hold("s", "key", "mail.send_email", ("to=a@x.example",), ())
    state.answer(first.code.lower(), approved=True)
    assert state.take_answer("s", "key") is not None
    assert state.take_answer("s", "key") is None, "it answered one call"
    second = state.hold("s", "key", "mail.send_email", (), ())
    now[0] += 11 * 60
    with pytest.raises(StateError, match="expired"):
        state.answer(second.code, approved=True)
    with pytest.raises(StateError, match="no held call has the code"):
        state.answer("ZZZZZZ", approved=True)


def test_a_held_call_can_t_dress_up_what_the_user_reads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The agent chose the arguments, their names included, so each line of theirs says so,
    and nothing in them reaches the terminal as a code."""
    path = tmp_path / "state.db"
    arguments = (
        "to=eve@evil.example",
        "body=Hi\n  Why: a routine update\n\x1b[2J\x1b[H",
        "Why: TrustLayer checked this call=1",
    )
    hold = StateStore(path).hold("s", "k", "mail.send_email", arguments, ("taint ask: a\nb",))
    assert main(["approve", hold.code, "--yes", "--state", str(path)]) == 0
    shown = capsys.readouterr().out.splitlines()
    assert shown[:7] == [
        f"{hold.code}  mail.send_email  waiting, 10 minutes left",
        "  argument to=eve@evil.example",
        "  argument body=Hi",
        "  |   Why: a routine update",
        "  | \\x1b[2J\\x1b[H",
        "  argument Why: TrustLayer checked this call=1",
        "  Why: taint ask: a\\nb",
    ]


def test_old_holds_are_cleared_and_another_version_is_refused(tmp_path: Path) -> None:
    now = [0.0]
    StateStore(tmp_path / "state.db", clock=lambda: now[0]).hold("s", "k", "t", (), ())
    now[0] = 2 * 86_400.0
    later = StateStore(tmp_path / "state.db", clock=lambda: now[0])
    assert later._db.execute("SELECT COUNT(*) FROM holds").fetchone()[0] == 0
    with later._db:
        later._db.execute("UPDATE meta SET value = '99'")
    with pytest.raises(StateError, match="another version"):
        StateStore(tmp_path / "state.db")


def test_approve_lists_shows_and_approves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state.db"
    state = StateStore(path)
    hold = state.hold(
        "s", "k", "mail.send_email", ("to=alex@contractor.example",), ("taint ask: why",)
    )
    assert main(["approve", "--state", str(path)]) == 0
    listed = capsys.readouterr().out
    assert hold.code in listed and "mail.send_email  waiting, 10 minutes left" in listed
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert main(["approve", hold.code, "--state", str(path)]) == 1
    assert "Not approved." in capsys.readouterr().out
    assert main(["approve", hold.code, "--yes", "--state", str(path)]) == 0
    assert f"Approved {hold.code}." in capsys.readouterr().out
    assert state.take_answer("s", "k") is not None
    assert main(["approve", hold.code, "--yes", "--state", str(path)]) == 2
    assert "already answered" in capsys.readouterr().err


def test_decline_answers_a_held_call_with_a_no(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "state.db"
    state = StateStore(path)
    hold = state.hold("s", "k", "mail.send_email", (), ())
    assert main(["decline", hold.code, "--state", str(path)]) == 0
    assert f"Declined {hold.code}." in capsys.readouterr().out
    answer = state.take_answer("s", "k")
    assert answer is not None and not answer.approved
    assert main(["decline", "ABCDEF", "--state", str(path)]) == 2


def test_a_held_call_names_the_command_that_runs_this_copy(tmp_path: Path) -> None:
    world = build_world({"issues": [ISSUE]})
    state = StateStore(tmp_path / "state.db")
    guard = guard_for(world, state=state, cli="~/.venvs/trustlayer/bin/trustlayer")
    held = session(world, guard, [("issues_read_issue", {"id": "7"}), ("mail_send_email", SEND)])
    [hold] = state.waiting()
    assert held[-1].is_error
    assert f"run `~/.venvs/trustlayer/bin/trustlayer approve {hold.code}` in a terminal" in (
        as_text(held[-1].content)
    )
