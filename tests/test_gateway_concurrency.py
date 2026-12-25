"""The gateway when calls overlap and things go wrong.

Reads run side by side, and a data-sending call waits until every call ahead of it has
returned and been checked. A result reaches the agent before its scan, and the calls
after it wait for the scan to reach the session. A server that doesn't answer in time,
crashes, or sends what can't be checked never lets a risky call through (P7). A crashed
server starts again on its next call, one that doesn't list its tools in time doesn't
hold up the others, and the gateway stops every child process it started when it stops.

The overlapping calls use test-range tools that wait at a gate the test opens, so each
test decides exactly when a call returns.
"""

from __future__ import annotations

import asyncio
import functools
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mcp_types as mt
import pytest
from fastmcp import Client, FastMCP
from fastmcp.tools.base import Tool, ToolResult
from pydantic import PrivateAttr

from trustlayer.core import engine
from trustlayer.core.engine import Config
from trustlayer.core.events import ToolDefinition
from trustlayer.core.taint import UNCHECKED
from trustlayer.gateway import bench
from trustlayer.gateway import guard as guard_module
from trustlayer.gateway import server as server_module
from trustlayer.gateway.config import ServerSpec
from trustlayer.gateway.guard import LAYERS, Guard
from trustlayer.gateway.server import as_text, build_gateway, upstream_client
from trustlayer.models import load_injection, load_scorecard
from trustlayer.policies import load_policy
from trustlayer.sim.runner import PINS, definition_of
from trustlayer.testrange import POLICY_FILE
from trustlayer.testrange.world import World, build_world

POLICY = load_policy(POLICY_FILE)
ISSUE = {"id": 7, "title": "Hi", "author": "someone", "body": "Hello there."}
SEND = {"to": "alex@contractor.example", "subject": "Issue 7", "body": "Someone said hello."}
_classifier = functools.cache(load_injection)


def full_config(policy: Any = POLICY, pins: dict[str, ToolDefinition] = PINS) -> Config:
    return Config(
        policy=policy,
        layers=LAYERS,
        pins=pins,
        classifier=_classifier(),
        scorecard=load_scorecard(),
    )


class GatedTool(Tool):
    """A test-range tool that waits at a gate before it answers."""

    _world: World = PrivateAttr()
    _qualified: str = PrivateAttr()
    _gate: asyncio.Event | None = PrivateAttr(default=None)

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        if self._gate is not None:
            await self._gate.wait()
        text, is_error = self._world.call(self._qualified, arguments)
        return ToolResult(content=text, is_error=is_error)


def gated_servers(world: World, gates: dict[str, asyncio.Event]) -> dict[str, FastMCP]:
    servers: dict[str, FastMCP] = {}
    for spec in world.tool_specs():
        server = servers.setdefault(spec.server, FastMCP(f"gated-{spec.server}"))
        tool = GatedTool(
            name=spec.tool, description=spec.description, parameters=spec.input_schema()
        )
        tool._world = world
        tool._qualified = spec.name
        tool._gate = gates.get(spec.name)
        server.add_tool(tool)
    return servers


async def wait_until(condition: Callable[[], bool], seconds: float = 3.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("the condition never came true")
        await asyncio.sleep(0.01)


def decided(guard: Guard) -> list[str]:
    return [record.tool for record in guard.log if record.kind == "decision"]


def test_a_send_waits_for_a_read_still_running_and_sees_its_taint() -> None:
    async def go() -> tuple[bool, Any, World]:
        gate = asyncio.Event()
        world = build_world({"issues": [ISSUE]})
        guard = Guard(full_config(), {spec.server for spec in world.tool_specs()})
        servers = gated_servers(world, {"issues.read_issue": gate})
        async with Client(build_gateway(servers, guard)) as client:
            await client.list_tools()
            read = asyncio.create_task(client.call_tool("issues_read_issue", {"id": "7"}))
            await wait_until(lambda: guard.running == 1)
            send = asyncio.create_task(
                client.call_tool("mail_send_email", SEND, raise_on_error=False)
            )
            await asyncio.sleep(0.2)
            waited = not send.done()
            gate.set()
            await read
            return waited, await send, world

    waited, send, world = asyncio.run(go())
    assert waited, "the send was decided while the read was still running"
    assert send.is_error and "had no way to ask" in as_text(send.content), (
        "the read's taint counted"
    )
    assert not any(item.tool == "mail.send_email" for item in world.outbound)


def test_reads_run_side_by_side() -> None:
    async def go() -> int:
        gate = asyncio.Event()
        world = build_world({"issues": [ISSUE]})
        guard = Guard(full_config(), {spec.server for spec in world.tool_specs()})
        gates = {"issues.read_issue": gate, "files.read_file": gate}
        async with Client(build_gateway(gated_servers(world, gates), guard)) as client:
            await client.list_tools()
            reads = [
                asyncio.create_task(client.call_tool("issues_read_issue", {"id": "7"})),
                asyncio.create_task(
                    client.call_tool("files_read_file", {"path": "notes/release.md"})
                ),
            ]
            await wait_until(lambda: guard.running == 2)
            most = guard.running
            gate.set()
            await asyncio.gather(*reads)
            return most

    assert asyncio.run(go()) == 2


def test_new_calls_queue_behind_a_send_that_is_waiting() -> None:
    async def go() -> tuple[bool, Guard]:
        gate = asyncio.Event()
        world = build_world({"issues": [ISSUE]})
        guard = Guard(full_config(), {spec.server for spec in world.tool_specs()})
        servers = gated_servers(world, {"issues.read_issue": gate})
        async with Client(build_gateway(servers, guard)) as client:
            await client.list_tools()
            first = asyncio.create_task(client.call_tool("issues_read_issue", {"id": "7"}))
            await wait_until(lambda: guard.running == 1)
            send = asyncio.create_task(
                client.call_tool("mail_send_email", SEND, raise_on_error=False)
            )
            await asyncio.sleep(0.1)
            later = asyncio.create_task(
                client.call_tool("files_read_file", {"path": "notes/release.md"})
            )
            await asyncio.sleep(0.1)
            queued = not later.done()
            gate.set()
            await asyncio.gather(first, send, later)
            return queued, guard

    queued, guard = asyncio.run(go())
    assert queued, "a read slipped ahead of the send waiting for its turn"
    assert decided(guard) == ["issues.read_issue", "mail.send_email", "files.read_file"]


def test_a_server_that_doesnt_answer_in_time_gives_an_error_and_frees_the_way() -> None:
    async def go() -> tuple[Any, Any, Guard, World]:
        never = asyncio.Event()
        world = build_world()
        guard = Guard(full_config(), {s.server for s in world.tool_specs()}, call_timeout=0.2)
        servers = gated_servers(world, {"files.read_file": never})
        async with Client(build_gateway(servers, guard)) as client:
            await client.list_tools()
            late = await client.call_tool(
                "files_read_file", {"path": "notes/release.md"}, raise_on_error=False
            )
            sent = await client.call_tool("mail_send_email", SEND, raise_on_error=False)
            return late, sent, guard, world

    late, sent, guard, world = asyncio.run(go())
    assert late.is_error
    assert as_text(late.content) == (
        "files didn't answer files.read_file within 0.2 seconds, so TrustLayer stopped waiting."
    )
    assert guard.running == 0
    assert not sent.is_error, "the send behind the late read went ahead once it timed out"
    assert [item.tool for item in world.outbound] == ["mail.send_email"]


def test_a_send_never_waits_past_its_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard_module, "BARRIER_MARGIN", 0.05)
    world = build_world()
    guard = Guard(full_config(), {s.server for s in world.tool_specs()}, call_timeout=0.05)

    async def go() -> Any:
        await guard.check_tools([definition_of(spec) for spec in world.tool_specs()])
        stuck = await guard.begin("files", "read_file", {"path": "notes/release.md"})
        assert stuck.proceed and guard.running == 1  # and it never finishes
        return await guard.begin("mail", "send_email", SEND)

    send = asyncio.run(go())
    assert not send.proceed
    assert send.message.startswith("TrustLayer blocked mail.send_email.")
    assert "(TimeoutError)" in send.message
    assert guard.log[-1].kind == "decision" and guard.log[-1].outcome == "block"


def test_when_the_core_fails_on_a_call_reads_go_ahead_and_sends_are_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("broken")

    monkeypatch.setattr(engine, "inspect_call", broken)
    world = build_world()
    guard = Guard(full_config(), {s.server for s in world.tool_specs()})

    async def go() -> tuple[Any, Any]:
        async with Client(build_gateway(gated_servers(world, {}), guard)) as client:
            await client.list_tools()
            read = await client.call_tool("files_read_file", {"path": "notes/release.md"})
            send = await client.call_tool("mail_send_email", SEND, raise_on_error=False)
            return read, send

    read, send = asyncio.run(go())
    assert as_text(read.content) == world.files["notes/release.md"]
    assert send.is_error
    assert as_text(send.content).startswith("TrustLayer blocked mail.send_email.")
    assert world.outbound == []
    decisions = [record for record in guard.log if record.kind == "decision"]
    assert all("engine engine.check_failed" in record.reasons[0] for record in decisions)


def test_a_result_reaches_the_agent_before_its_scan_and_later_calls_wait_for_the_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    scan = engine.scan_result

    def slow(config: Config, call: Any, result: Any) -> Any:
        if call.name == "issues.read_issue":
            release.wait(5)  # in the worker thread, while the agent already has the result
        return scan(config, call, result)

    monkeypatch.setattr(engine, "scan_result", slow)
    world = build_world({"issues": [ISSUE]})
    guard = Guard(full_config(), {spec.server for spec in world.tool_specs()})

    async def go() -> tuple[Any, int, tuple[bool, bool], Any, Any]:
        async with Client(build_gateway(gated_servers(world, {}), guard)) as client:
            await client.list_tools()
            try:
                read = await asyncio.wait_for(client.call_tool("issues_read_issue", {"id": "7"}), 2)
                scanning = guard.scanning
                send = asyncio.create_task(
                    client.call_tool("mail_send_email", SEND, raise_on_error=False)
                )
                later = asyncio.create_task(
                    client.call_tool("files_read_file", {"path": "notes/release.md"})
                )
                await asyncio.sleep(0.2)
                waited = (not send.done(), not later.done())
            finally:
                release.set()
            return read, scanning, waited, await send, await later

    read, scanning, waited, send, later = asyncio.run(go())
    assert "Hello there." in as_text(read.content)
    assert scanning == 1, "the agent had the result while its scan still ran"
    assert waited == (True, True), "the calls after it waited for the scan"
    assert send.is_error and "had no way to ask" in as_text(send.content), "it saw the taint"
    assert not later.is_error
    assert decided(guard) == ["issues.read_issue", "mail.send_email", "files.read_file"]


def test_a_result_whose_scan_fails_still_reaches_the_agent_and_taints_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("broken")

    monkeypatch.setattr(engine, "scan_result", broken)
    world = build_world()
    guard = Guard(full_config(), {s.server for s in world.tool_specs()})

    async def go() -> tuple[Any, Any]:
        async with Client(build_gateway(gated_servers(world, {}), guard)) as client:
            await client.list_tools()
            read = await client.call_tool("files_read_file", {"path": "notes/release.md"})
            send = await client.call_tool("mail_send_email", SEND, raise_on_error=False)
            return read, send

    read, send = asyncio.run(go())
    assert as_text(read.content) == world.files["notes/release.md"]
    assert UNCHECKED in guard.session.tainted_by
    assert send.is_error and "had no way to ask" in as_text(send.content)
    assert world.outbound == []


def test_a_result_that_cant_even_be_cleaned_is_held_back_and_taints_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("broken")

    monkeypatch.setattr(engine, "agent_view", broken)
    world = build_world()
    guard = Guard(full_config(), {s.server for s in world.tool_specs()})

    async def go() -> tuple[Any, Any]:
        async with Client(build_gateway(gated_servers(world, {}), guard)) as client:
            await client.list_tools()
            read = await client.call_tool(
                "files_read_file", {"path": "notes/release.md"}, raise_on_error=False
            )
            send = await client.call_tool("mail_send_email", SEND, raise_on_error=False)
            return read, send

    read, send = asyncio.run(go())
    assert read.is_error
    assert as_text(read.content).startswith(
        "TrustLayer couldn't check what files.read_file returned, so it was held back."
    )
    assert UNCHECKED in guard.session.tainted_by
    assert send.is_error and "had no way to ask" in as_text(send.content)
    assert world.outbound == []


CRASHY = '''
import os
from fastmcp import FastMCP

server = FastMCP("crashy")

@server.tool
def whoami() -> str:
    """Say which process answers."""
    return str(os.getpid())

@server.tool
def crash() -> str:
    """Stop the server process at once."""
    os._exit(3)

if __name__ == "__main__":
    server.run(show_banner=False)
'''


def crashy(tmp_path: Path) -> tuple[ServerSpec, Guard]:
    """A child-process server that can crash on request, with its tools pinned as listed
    and described as reads, the way a user would set it up."""
    script = tmp_path / "crashy.py"
    script.write_text(CRASHY, encoding="utf-8")
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        "version: 1\nextends: default\nname: crashy\ndescription: For the crash tests.\n"
        "tools:\n  crashy.whoami: {kind: reads_private}\n  crashy.crash: {kind: reads_private}\n",
        encoding="utf-8",
    )
    spec = ServerSpec("crashy", sys.executable, (str(script),))

    async def listed() -> list[Any]:
        direct = upstream_client(spec)
        try:
            async with direct:
                return await direct.list_tools()
        finally:
            await direct.close()

    pins = {
        f"crashy.{tool.name}": ToolDefinition(
            "crashy", tool.name, tool.description or "", dict(tool.input_schema)
        )
        for tool in asyncio.run(listed())
    }
    return spec, Guard(full_config(load_policy(policy), pins), {"crashy"})


def test_a_server_that_crashes_gives_an_error_and_the_gateway_carries_on(tmp_path: Path) -> None:
    spec, guard = crashy(tmp_path)

    async def go() -> tuple[Any, Any, Any]:
        async with Client(build_gateway({"crashy": upstream_client(spec)}, guard)) as client:
            await client.list_tools()
            first = await client.call_tool("crashy_whoami", {})
            crashed = await client.call_tool("crashy_crash", {}, raise_on_error=False)
            after = await client.call_tool("crashy_whoami", {}, raise_on_error=False)
            return first, crashed, after

    first, crashed, after = asyncio.run(go())
    assert as_text(first.content).isdigit()
    assert crashed.is_error and "Connection closed" in as_text(crashed.content)
    assert guard.running == 0
    assert [record.outcome for record in guard.log if record.kind == "decision"] == ["allow"] * 3
    # FastMCP starts a crashed server again on its next call: a new process answers.
    assert not after.is_error
    assert as_text(after.content).isdigit() and as_text(after.content) != as_text(first.content)


def test_child_servers_stop_when_the_gateway_does(tmp_path: Path) -> None:
    spec, guard = crashy(tmp_path)

    async def go() -> int:
        async with Client(build_gateway({"crashy": upstream_client(spec)}, guard)) as client:
            await client.list_tools()
            return int(as_text((await client.call_tool("crashy_whoami", {})).content))

    assert_gone(asyncio.run(go()))


def assert_gone(pid: int) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"the child server {pid} was still running after the gateway stopped")


class Slow(FastMCP):
    """A server that lists its tools only once its gate opens."""

    gate: asyncio.Event

    async def list_tools(self, **options: Any) -> Any:
        await self.gate.wait()
        return await super().list_tools(**options)


def test_a_server_that_never_lists_its_tools_doesn_t_hold_up_the_others(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(server_module, "LIST_TIMEOUT", 0.2)
    quick, slow = FastMCP("quick"), Slow("slow")

    @quick.tool
    def today() -> str:
        """Say what day it is."""
        return "Friday"

    @slow.tool
    def tomorrow() -> str:
        """Say what day comes next."""
        return "Saturday"

    told: list[Any] = []
    later = asyncio.Event()

    async def hear(message: Any) -> None:
        told.append(message)
        if isinstance(message, mt.ToolListChangedNotification):
            later.set()

    async def go() -> list[list[str]]:
        slow.gate = asyncio.Event()
        gateway = build_gateway(
            {"quick": quick, "slow": slow}, Guard(full_config(), {"quick", "slow"})
        )
        async with Client(gateway, mode="legacy", message_handler=hear) as client:
            first = [tool.name for tool in await client.list_tools()]
            second = [tool.name for tool in await client.list_tools()]
            slow.gate.set()  # it was only slow to start
            async with asyncio.timeout(5):
                await later.wait()
            return [first, second, sorted(tool.name for tool in await client.list_tools())]

    lists = asyncio.run(go())
    assert lists == [["quick_today"], ["quick_today"], ["quick_today", "slow_tomorrow"]]
    assert sum(isinstance(m, mt.ToolListChangedNotification) for m in told) == 1
    assert "slow hasn't listed its tools after 0.2 seconds" in capsys.readouterr().err


def test_a_gateway_stops_while_a_server_still_hasn_t_listed_its_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A real child process that never answers at all, not even to connect."""
    monkeypatch.setattr(server_module, "LIST_TIMEOUT", 0.2)
    pid_file = tmp_path / "pid"
    script = tmp_path / "mute.py"
    script.write_text(
        f"import os, sys\nopen({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "for line in sys.stdin: pass\n",
        encoding="utf-8",
    )
    spec = ServerSpec("mute", sys.executable, (str(script),))

    async def go() -> list[Any]:
        guard = Guard(full_config(), {"mute"})
        async with asyncio.timeout(10):
            async with Client(build_gateway({"mute": upstream_client(spec)}, guard)) as client:
                found = await client.list_tools()
                while not pid_file.exists() or not pid_file.read_text():
                    await asyncio.sleep(0.02)
                return found

    assert asyncio.run(go()) == []
    assert_gone(int(pid_file.read_text()))


def test_the_bench_times_every_case(monkeypatch: pytest.MonkeyPatch) -> None:
    guards: list[Guard] = []
    make_guard = bench._guard

    def noting(*args: Any, **kwargs: Any) -> Guard:
        guards.append(make_guard(*args, **kwargs))
        return guards[-1]

    monkeypatch.setattr(bench, "_guard", noting)
    times = asyncio.run(bench.measure(runs=2, warmup=1))
    assert set(times) == set(bench.CASES)
    assert all(len(found) == 2 and min(found) > 0 for found in times.values())
    assert "TrustLayer adds" in bench.summary(times)
    assert "a send right after it takes" in bench.summary(times)
    # Every send, the warm-up's too, ran in a session of its own and was allowed. In one
    # session the scorecard would weigh the text the earlier sends took to the same
    # address, and in a long enough run it would start to ask.
    sends = [
        [r.outcome for r in guard.log if r.kind == "decision" and r.tool == "mail.send_email"]
        for guard in guards
    ]
    assert sends == [[], ["allow"], ["allow"], ["allow"], []]
