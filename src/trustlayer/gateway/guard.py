"""The guard: the core's decisions for one session, and the audit log they leave.

FastMCP stays out of this module. The server module turns MCP messages into the core's
events and back; the guard runs the core on them, keeps the session and the log, and asks
for approval when the core says to ask, the same way the eval's runner does.

One guard is one session. Over standard input and output a client starts one gateway
process per connection, so that's one session per process: in Claude Desktop, every chat
until the app restarts; in Claude Code, one `claude` session.

For now every call runs to the end, its result included, before the next one starts, so
no read can slip its taint past a send in flight beside it. Letting reads run side by
side, with sends waiting for them, is a later step.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from trustlayer.core import engine, messages
from trustlayer.core.engine import Config
from trustlayer.core.events import (
    Action,
    Decision,
    ResultDecision,
    Session,
    ToolCall,
    ToolDefinition,
    ToolResult,
    ToolsDecision,
)
from trustlayer.core.records import Record, log_answer, log_decision, log_tools

# Every layer the gateway runs today. The judge comes later.
LAYERS = frozenset({"pinning", "rules", "detectors", "taint", "classifier", "scorecard"})


@dataclass(frozen=True, slots=True)
class Answer:
    """The user's answer to an approval prompt. `remember`: don't ask about this
    destination or tool again in this session."""

    approved: bool
    remember: bool = False


# Asks the user about a call and returns the answer, or None when nobody could be asked.
Approver = Callable[[ToolCall, Decision], Awaitable[Answer | None]]


async def no_approver(call: ToolCall, decision: Decision) -> Answer | None:
    """Until approvals are wired up: nobody can be asked, so asked calls don't run."""
    return None


@dataclass(frozen=True, slots=True)
class Outcome:
    """What happens to one call: whether it runs, and if not, what the agent is told."""

    call: ToolCall
    decision: Decision
    proceed: bool
    message: str = ""  # for the agent, when the call doesn't run
    answer: Answer | None = None


class Guard:
    def __init__(
        self,
        config: Config,
        servers: Iterable[str],
        *,
        session_id: str | None = None,
        clock: Callable[[], float] = time.time,
        approver: Approver = no_approver,
    ) -> None:
        self.config = config
        self.servers = frozenset(servers)
        self.session = Session(session_id=session_id or f"gw-{uuid.uuid4().hex[:12]}")
        self.clock = clock
        self.approver = approver
        self.log: list[Record] = []
        self.lock = asyncio.Lock()  # held by one call at a time, from decision to result
        self._calls = 0

    def split(self, name: str) -> tuple[str, str] | None:
        """The server and the tool behind a name the agent used, or None.

        Server names hold no underscore, so the first one ends the server's name, and the
        server must be one the gateway mounted.
        """
        server, sep, tool = name.partition("_")
        if not sep or not tool or server not in self.servers:
            return None
        return server, tool

    async def check_tools(self, tools: Sequence[ToolDefinition]) -> ToolsDecision:
        """Check a tool list against the pins: what the agent gets to see."""
        async with self.lock:
            listing, self.session = engine.inspect_tools(self.config, self.session, tools)
            self._write(
                log_tools(
                    self._last, self.session.session_id, self.clock(), listing, self._canaries
                )
            )
            return listing

    async def decide(self, server: str, tool: str, arguments: Mapping[str, Any]) -> Outcome:
        """Decide a call, asking the user when the core says to. Hold `lock` around this,
        the call itself and `observe`."""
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
        decision, self.session = engine.inspect_call(self.config, self.session, call)
        self._write(log_decision(self._last, call, decision, self._canaries))
        if decision.action == Action.ALLOW:
            return Outcome(call, decision, proceed=True)
        if decision.action == Action.BLOCK:
            return Outcome(call, decision, proceed=False, message=decision.message)

        try:
            answer = await self.approver(call, decision)
        except Exception:  # an approval that couldn't be asked for counts as declined
            answer = None
        approved = answer is not None and answer.approved
        remember = approved and answer is not None and answer.remember
        self.session = engine.record_answer(
            self.config, self.session, call, approved=approved, remember=remember
        )
        self._write(log_answer(self._last, call, approved=approved, canaries=self._canaries))
        if approved:
            return Outcome(call, decision, proceed=True, answer=answer)
        if answer is None:
            message = messages.unanswered(call, decision.reasons)
        else:
            message = messages.declined(call)
        return Outcome(call, decision, proceed=False, message=message, answer=answer)

    def observe(self, call: ToolCall, content: str, is_error: bool) -> ResultDecision:
        """Check what a call returned: what the agent gets back. Hold `lock`."""
        result = ToolResult(call.call_id, content, is_error, at=self.clock())
        checked, self.session = engine.inspect_result(self.config, self.session, call, result)
        return checked

    @property
    def _last(self) -> Record | None:
        return self.log[-1] if self.log else None

    @property
    def _canaries(self) -> tuple[str, ...]:
        return tuple(self.config.policy.canaries)

    def _write(self, record: Record) -> None:
        self.log.append(record)
