"""The guard: the core's decisions for one session, and the audit log they leave.

FastMCP stays out of this module. The server module turns MCP messages into the core's
events and back; the guard runs the core on them, keeps the session and the log, and asks
for approval when the core says to ask, the same way the eval's runner does.

One guard is one session. Over standard input and output a client starts one gateway
process per connection, so that's one session per process: in Claude Desktop, every chat
until the app restarts; in Claude Code, one `claude` session.

How calls overlap:
- reads run side by side;
- a data-sending call first waits until every call already running has returned and its
  result has been checked, so a read can't slip its taint, or the private text it
  brought in, past a send decided beside it;
- while a data-sending call waits, new calls wait behind it, so a stream of reads can't
  starve it;
- decisions, and the approvals they ask for, happen one at a time, because the core
  tracks one pending send at a time.

When something fails (P7):
- if the core fails on a call as a whole, a data-sending or destructive call is blocked,
  and a read goes ahead;
- if a result can't be checked, the agent doesn't get it, and the session counts as
  tainted;
- a server gets `call_timeout` seconds to answer a call, and a data-sending call waits no
  longer than that, plus a margin, for the calls ahead of it. Past that it's blocked;
- a data-sending or destructive call runs only once its decision, and the user's answer
  if there was a prompt, are written to the audit log on disk. If the disk refuses, the
  call doesn't run. Reads always do; their records follow in the next batch.

How the user is asked, when the core says to ask:
- an answer the user already gave to this exact call, held under a code and approved with
  `trustlayer approve`, is taken first. It answers this one call;
- otherwise the approver the server passes for the call asks through the client's own
  prompt, if the client offers one. On the 2026-07-28 protocol that takes two rounds: the
  first returns an `AskClient`, and the client calls again with the user's answer;
- if the client can't be asked, the guard's own approver gets the question: nobody in the
  gateway, and the eval's simulated user in the tests;
- with no one to ask, the call is held under a fresh code, and the agent is told to have
  the user run `trustlayer approve <code>` and then retry. Without a state store it's
  declined instead.

Without a store, as in the tests, the records stay in `log`, in memory. With one, they go
to disk, and closing the guard writes the record that closes the session's chain.

With a state store, the guard also keeps its session's row up to date for `trustlayer
sessions`, applies any `trustlayer reset` before its next decision (a "reset" record),
and records every tool list it checks, so `trustlayer pins` can show what's new or
changed. Given a pins file, it reloads it whenever the file changes, and checks the last
tool list again, so a tool the user just pinned works at once.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from trustlayer.core import engine, messages
from trustlayer.core.engine import Config
from trustlayer.core.events import (
    Action,
    Decision,
    Reason,
    ResultDecision,
    Session,
    ToolCall,
    ToolDefinition,
    ToolResult,
    ToolsDecision,
)
from trustlayer.core.records import (
    Record,
    log_answer,
    log_decision,
    log_end,
    log_held,
    log_reset,
    log_tools,
    masked_arguments,
)
from trustlayer.gateway.auditlog import AuditLog
from trustlayer.gateway.config import ConfigError, load_pins
from trustlayer.gateway.state import HOLD_MINUTES, TOUCH_SECONDS, SeenTool, StateStore

# Every layer the gateway runs today. The judge comes later.
LAYERS = frozenset({"pinning", "rules", "detectors", "taint", "classifier", "scorecard"})
CALL_TIMEOUT = 60.0  # seconds a server gets to answer one call
BARRIER_MARGIN = 5.0  # extra seconds a send waits, so the calls ahead of it time out first


@dataclass(frozen=True, slots=True)
class Answer:
    """The user's answer to an approval prompt. `remember`: don't ask about this
    destination or tool again in this session."""

    approved: bool
    remember: bool = False
    unanswered: bool = False  # a no because the prompt was closed or timed out, not declined


@dataclass(frozen=True, slots=True)
class AskClient:
    """The approver's way of asking on the 2026-07-28 protocol: send `result` back instead
    of running the call, and the client returns with the user's answer attached."""

    result: Any  # the protocol's InputRequiredResult; the guard never looks inside


# Asks the user about a call: their answer, a request to send the client, or None when
# nobody can be asked.
Approver = Callable[[ToolCall, Decision], Awaitable[Answer | AskClient | None]]


async def no_approver(call: ToolCall, decision: Decision) -> Answer | AskClient | None:
    """Nobody can be asked: a call that needs approval is held, or declined."""
    return None


def call_key(call: ToolCall) -> str:
    """Which call this is, whatever its number: the server, the tool and the arguments,
    hashed. A held call's approval, or the client's answer, fits only this call."""
    canonical = json.dumps(
        {"server": call.server, "tool": call.tool, "arguments": call.arguments},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True, slots=True)
class Outcome:
    """What happens to one call: whether it runs, and if not, what the agent is told. A
    call that runs must be ended with `Guard.finish` or `Guard.abandon`."""

    call: ToolCall
    decision: Decision
    proceed: bool
    message: str = ""  # for the agent, when the call doesn't run
    answer: Answer | None = None
    ask: AskClient | None = None  # sent to the client instead, when it's asked to come back


class Guard:
    def __init__(
        self,
        config: Config,
        servers: Iterable[str],
        *,
        session_id: str | None = None,
        clock: Callable[[], float] = time.time,
        approver: Approver = no_approver,
        call_timeout: float = CALL_TIMEOUT,
        store: AuditLog | None = None,
        state: StateStore | None = None,
        pins_path: Path | None = None,
        cli: str = "trustlayer",
        held_message: Callable[[ToolCall, Sequence[Reason], str, int], str] | None = None,
    ) -> None:
        self.config = config
        self.servers = frozenset(servers)
        self.session = Session(session_id=session_id or f"gw-{uuid.uuid4().hex[:12]}")
        self.clock = clock
        self.approver = approver
        self.call_timeout = call_timeout
        self.store = store
        self.state = state
        self.log: list[Record] = []  # the records, when there's no store to write them to
        self._last: Record | None = None  # the newest record: the next one links to it
        self._turn = asyncio.Condition()  # its lock covers the session and the log
        self._running = 0  # calls running, or whose results aren't checked yet
        self._sends_waiting = 0
        self._calls = 0
        self._closed = False
        self.client = ""  # the client's name and version, once the server learns them
        self.pins_path = pins_path
        self.cli = cli  # how the user runs TrustLayer in a terminal, for held calls
        self.held_message = held_message  # what a held call tells the agent; the CLI's by default
        self._pins_stamp: int | None = None  # when the pins file last changed, as read
        self._listed: tuple[ToolDefinition, ...] | None = None  # the last tool list checked
        self._reset_seen = self.clock()  # resets asked for before this don't apply
        self._touched: tuple[float, tuple[str, ...], tuple[str, ...], str] = (0.0, (), (), "")
        self._reload_pins(refresh=False)

    def split(self, name: str) -> tuple[str, str] | None:
        """The server and the tool behind a name the agent used, or None.

        Server names hold no underscore, so the first one ends the server's name, and the
        server must be one the gateway mounted.
        """
        server, sep, tool = name.partition("_")
        if not sep or not tool or server not in self.servers:
            return None
        return server, tool

    def sends(self, server: str, tool: str) -> bool:
        """Whether a call can send data out, as the policy sees it. Unknown tools can."""
        return "sends" in self._kinds(server, tool)

    def risky(self, server: str, tool: str) -> bool:
        """Whether a call can send data out or destroy it: its decision is logged first."""
        return bool(self._kinds(server, tool) & {"sends", "destructive"})

    def _kinds(self, server: str, tool: str) -> frozenset[str]:
        try:
            return frozenset(self.config.policy.kinds_of(f"{server}.{tool}"))
        except Exception:  # if it can't be told, assume the riskiest
            return frozenset({"reads_untrusted", "sends", "destructive"})

    @property
    def running(self) -> int:
        return self._running

    def start(self) -> None:
        """Register the session, so `trustlayer sessions` and `trustlayer reset` find it."""
        if self.state is not None:
            try:
                self.state.start_session(self.session.session_id, os.getpid())
            except Exception:  # the registry is a convenience; it never stops the gateway
                pass

    async def check_tools(self, tools: Sequence[ToolDefinition]) -> ToolsDecision:
        """Check a tool list against the pins: what the agent gets to see."""
        async with self._turn:
            self._reload_pins(refresh=False)
            listing = self._inspect_listing(tools)
            self._touch()  # the client has said who it is by now: the row shows it at once
            return listing

    def _inspect_listing(self, tools: Sequence[ToolDefinition]) -> ToolsDecision:
        listing, self.session = engine.inspect_tools(self.config, self.session, tools)
        self._listed = tuple(tools)
        record = log_tools(
            self._last, self.session.session_id, self.clock(), listing, self._canaries
        )
        self._write(record, urgent=False)
        self._record_tools(tools)
        return listing

    async def close(self) -> None:
        """Close the session: the end record closes its chain, and the store is closed.
        Closing twice does nothing more."""
        async with self._turn:
            if self._closed:
                return
            self._closed = True
            self._write(log_end(self._last, self.session.session_id, self.clock()), urgent=True)
            if self.store is not None:
                self.store.close()
            if self.state is not None:
                self._touch(force=True)
                try:
                    self.state.end_session(self.session.session_id)
                except Exception:
                    pass

    async def reset(self) -> None:
        """Forget the session's taint and refusals now, as `trustlayer reset` does at the next
        call: a "reset" record, then the core's reset. Fingerprints of private text, refused
        data and approvals stay."""
        async with self._turn:
            self._write(log_reset(self._last, self.session.session_id, self.clock()), urgent=True)
            self.session = engine.reset_taint(self.session)

    def flush(self) -> None:
        """Write the records waiting for the next batch. The gateway calls it every second."""
        if self.store is not None and not self._closed:
            self.store.flush()

    async def begin(
        self,
        server: str,
        tool: str,
        arguments: Mapping[str, Any],
        approver: Approver | None = None,
    ) -> Outcome:
        """Decide a call, after the calls ahead of it if it sends data, and ask the user when
        the core says to: through `approver` if given, the guard's own otherwise."""
        async with self._turn:
            if self.sends(server, tool):
                self._sends_waiting += 1
                try:
                    async with asyncio.timeout(self.call_timeout + BARRIER_MARGIN):
                        await self._turn.wait_for(lambda: self._running == 0)
                except TimeoutError as exc:
                    return await self._decide(server, tool, arguments, approver, failure=exc)
                finally:
                    self._sends_waiting -= 1
                    self._turn.notify_all()
            else:
                await self._turn.wait_for(lambda: self._sends_waiting == 0)
            outcome = await self._decide(server, tool, arguments, approver)
            if outcome.proceed:
                self._running += 1
            return outcome

    async def finish(self, outcome: Outcome, content: str, is_error: bool) -> ResultDecision | None:
        """Check what a call returned: what the agent gets back. None means it couldn't be
        checked, so the agent mustn't get it, and the session now counts as tainted."""
        async with self._turn:
            try:
                result = ToolResult(outcome.call.call_id, content, is_error, at=self.clock())
                checked, self.session = engine.inspect_result(
                    self.config, self.session, outcome.call, result
                )
                return checked
            except Exception:
                self.session = engine.unchecked_result(self.config, self.session, self.clock())
                return None
            finally:
                self._running -= 1
                self._touch()
                self._turn.notify_all()

    async def abandon(self, outcome: Outcome) -> None:
        """End a call whose result will never come, because the agent's request was
        cancelled. Shielded, so a second cancellation can't leave the barrier closed."""
        await asyncio.shield(self._release())

    async def _release(self) -> None:
        async with self._turn:
            self._running -= 1
            self._turn.notify_all()

    async def _decide(
        self,
        server: str,
        tool: str,
        arguments: Mapping[str, Any],
        approver: Approver | None = None,
        *,
        failure: Exception | None = None,
    ) -> Outcome:
        self._apply_resets()
        self._reload_pins(refresh=True)
        outcome = await self._decide_call(server, tool, arguments, approver, failure)
        self._touch()
        return outcome

    async def _decide_call(
        self,
        server: str,
        tool: str,
        arguments: Mapping[str, Any],
        approver: Approver | None,
        failure: Exception | None,
    ) -> Outcome:
        self._calls += 1
        session_id = self.session.session_id
        call = ToolCall(
            session_id=session_id,
            call_id=f"{session_id}#{self._calls}",
            server=server,
            tool=tool,
            arguments=dict(arguments),
            at=self.clock(),
        )
        if failure is None:
            try:
                decision, self.session = engine.inspect_call(self.config, self.session, call)
            except Exception as exc:
                decision = engine.failed_decision(self.config, call, exc)
        else:
            decision = engine.failed_decision(self.config, call, failure)
        risky = self.risky(server, tool)
        logged = self._write(log_decision(self._last, call, decision, self._canaries), urgent=risky)
        if decision.action == Action.BLOCK:
            return Outcome(call, decision, proceed=False, message=decision.message)
        if risky and not logged:  # P8: a risky call never runs without its record on disk
            if decision.action == Action.ASK:  # nobody is asked; it counts as declined
                self.session = engine.record_answer(self.config, self.session, call, approved=False)
            return Outcome(call, decision, proceed=False, message=messages.unlogged(call))
        if decision.action == Action.ALLOW:
            return Outcome(call, decision, proceed=True)

        answer = await self._ask(call, decision, approver)
        if isinstance(answer, AskClient):  # the client asks the user and calls again
            self._write(log_held(self._last, call, "asked the client", self._canaries), urgent=True)
            return Outcome(call, decision, proceed=False, ask=answer)
        if answer is None and self.state is not None:
            return self._hold(call, decision)
        approved = answer is not None and answer.approved
        remember = approved and answer is not None and answer.remember
        self.session = engine.record_answer(
            self.config, self.session, call, approved=approved, remember=remember
        )
        answered = log_answer(self._last, call, approved=approved, canaries=self._canaries)
        logged = self._write(answered, urgent=True)
        if approved and not logged:
            return Outcome(call, decision, proceed=False, message=messages.unlogged(call))
        if approved:
            return Outcome(call, decision, proceed=True, answer=answer)
        if answer is None:
            message = messages.unanswered(call, decision.reasons)
        elif answer.unanswered:
            message = messages.not_answered(call)
        else:
            message = messages.declined(call)
        return Outcome(call, decision, proceed=False, message=message, answer=answer)

    async def _ask(
        self, call: ToolCall, decision: Decision, approver: Approver | None
    ) -> Answer | AskClient | None:
        """The user's answer: one already given to this held call, then one from the
        approver passed for this call, then one from the guard's own approver."""
        if self.state is not None:
            try:
                held = self.state.take_answer(call.session_id, call_key(call))
            except Exception:  # if the state can't be read, ask again rather than guess
                held = None
            if held is not None:
                return Answer(approved=held.approved, remember=held.remember)
        for ask in (approver, self.approver):  # the client's prompt first, then the guard's own
            if ask is None:
                continue
            try:
                found = await ask(call, decision)
            except Exception:  # an approval that couldn't be asked for counts as unanswered
                found = None
            if found is not None:
                return found
        return None

    def _hold(self, call: ToolCall, decision: Decision) -> Outcome:
        """Hold a call for the user to approve from a terminal. Nothing is settled in the
        core: the user hasn't said no, and the same call may come back approved."""
        record = log_decision(None, call, decision, self._canaries)
        try:
            hold = self.state.hold(  # type: ignore[union-attr]
                call.session_id, call_key(call), call.name, record.arguments, record.reasons
            )
        except Exception:  # no way to hold it: declined, as if nobody had been asked
            self.session = engine.record_answer(self.config, self.session, call, approved=False)
            self._write(
                log_answer(self._last, call, approved=False, canaries=self._canaries), urgent=True
            )
            return Outcome(
                call, decision, proceed=False, message=messages.unanswered(call, decision.reasons)
            )
        self._write(log_held(self._last, call, f"code {hold.code}", self._canaries), urgent=True)
        if self.held_message is not None:
            message = self.held_message(call, decision.reasons, hold.code, HOLD_MINUTES)
        else:
            message = messages.held(call, decision.reasons, hold.code, HOLD_MINUTES, self.cli)
        return Outcome(call, decision, proceed=False, message=message)

    def _apply_resets(self) -> None:
        """Forget the taint if the user asked with `trustlayer reset` since the last time."""
        if self.state is None:
            return
        try:
            asked = self.state.reset_since(self.session.session_id, self._reset_seen)
        except Exception:
            return
        if asked is None:
            return
        self._reset_seen = asked
        self.session = engine.reset_taint(self.session)
        self._write(log_reset(self._last, self.session.session_id, self.clock()), urgent=True)
        self._touch(force=True)

    def _reload_pins(self, *, refresh: bool) -> None:
        """Read the pins file again if it changed. With `refresh`, check the last tool list
        against the new pins at once, so the session's view of each tool follows."""
        if self.pins_path is None:
            return
        try:
            stamp: int | None = self.pins_path.stat().st_mtime_ns
        except OSError:
            stamp = None
        if stamp == self._pins_stamp:
            return
        self._pins_stamp = stamp
        try:
            pins = load_pins(self.pins_path) if stamp is not None else {}
        except ConfigError as exc:  # keep the pins it had until the file is fixed
            print(f"trustlayer: kept the old pins: {exc}", file=sys.stderr)
            return
        self.config = replace(self.config, pins=pins)
        if refresh and self._listed is not None:
            self._inspect_listing(self._listed)

    def _record_tools(self, tools: Sequence[ToolDefinition]) -> None:
        """Keep the tool list, each tool with its standing, for `trustlayer pins`."""
        if self.state is None:
            return
        session = self.session
        seen = []
        for tool in tools:
            if tool.name in session.changed_tools:
                standing = "changed"
            elif tool.name in session.suspicious_tools:
                standing = "held back"
            elif tool.name in session.new_tools:
                standing = "new"
            else:
                standing = "pinned"
            pinned = self.config.pins.get(tool.name) if standing == "changed" else None
            seen.append(
                SeenTool(
                    name=tool.name,
                    server=tool.server,
                    tool=tool.tool,
                    description=tool.description,
                    input_schema=dict(tool.input_schema),
                    standing=standing,
                    pinned_description=None if pinned is None else pinned.description,
                    seen=self.clock(),
                    session_id=session.session_id,
                )
            )
        try:
            self.state.record_tools(session.session_id, seen)
        except Exception:
            pass

    def _touch(self, *, force: bool = False) -> None:
        """Update the session's row: at once when its taint, approvals or client changed,
        and otherwise every few seconds at most."""
        if self.state is None:
            return
        session = self.session
        tainted = tuple(session.tainted_by)
        approved = tuple(sorted(session.approved_destinations | session.approved_tools))
        now = self.clock()
        last_at, last_tainted, last_approved, last_client = self._touched
        unchanged = (tainted, approved, self.client) == (last_tainted, last_approved, last_client)
        if not force and unchanged and now - last_at < TOUCH_SECONDS:
            return
        try:
            self.state.update_session(
                session.session_id,
                calls=self._calls,
                tainted_by=tainted,
                approved=approved,
                client=self.client,
            )
        except Exception:
            return
        self._touched = (now, tainted, approved, self.client)

    def masked_arguments(self, call: ToolCall) -> tuple[str, ...]:
        """A call's arguments with every secret masked, for an approval prompt."""
        return masked_arguments(call, self._canaries)

    @property
    def _canaries(self) -> tuple[str, ...]:
        return tuple(self.config.policy.canaries)

    def _write(self, record: Record, *, urgent: bool) -> bool:
        """Add a record to the chain. False when the store couldn't write it to disk."""
        self._last = record
        if self.store is None:
            self.log.append(record)
            return True
        return self.store.write(record, urgent=urgent)
