"""The guard: the core's decisions for one session, and the audit log they leave.

FastMCP stays out of this module. The server module turns MCP messages into the core's
events and back; the guard runs the core on them, keeps the session and the log, and asks
for approval when the core says to ask, the same way the eval's runner does.

One guard is one session. Over standard input and output a client starts one gateway
process per connection, so that's one session per process: in Claude Desktop, every chat
until the app restarts; in Claude Code, one `claude` session.

How calls overlap:
- reads run side by side;
- a result goes back to the agent as soon as it's cleaned (engine.agent_view). The rest of
  its check (engine.scan_result: the detectors' labels, fingerprints of private text, the
  classifier) runs in a worker thread, off the agent's path, and reaches the session
  (engine.apply_scan) in the order the results came back. Until then its call still
  counts as running;
- a data-sending call first waits until every call already running has returned and its
  result has been checked, so a read can't slip its taint, or the private text it
  brought in, past a send decided beside it;
- any other call waits while a result is still being checked, so every decision is made
  on everything the results before it meant, as if each had been checked at once. A
  check takes milliseconds, so only a call that comes within them waits;
- while a data-sending call waits, new calls wait behind it, so a stream of reads can't
  starve it;
- decisions, and the approvals they ask for, happen one at a time, because the core
  tracks one pending send at a time. They run on the event loop here, where nothing else
  waits. A guard that shares its loop with other sessions, as in the hosted demo, is given
  a way to run them in a thread instead (`work`): the session waits for each, as before,
  and the others don't.

When something fails (P7):
- if the core fails on a call as a whole, a data-sending or destructive call is blocked,
  one that asks someone else's server for something needs the user's approval, and any
  other read goes ahead;
- if a result can't even be cleaned, the agent doesn't get it, and the session counts
  as tainted. If its check fails once the agent has it, the session counts as tainted
  too, as if a stranger wrote the result;
- a server gets `call_timeout` seconds to answer a call, and a call waits no longer than
  that, plus a margin, for the calls and checks ahead of it. Past that it's decided as a
  check that failed, in the same way;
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
to disk, and closing the guard writes the record that closes the session's chain, once
the results still being checked have reached the session (`settle`).

With a state store, the guard also keeps its session's row up to date for `trustlayer
sessions`, applies any `trustlayer reset` before its next decision (a "reset" record),
and records every tool list it checks, so `trustlayer pins` can show what's new or
changed. Given a pins file, it reloads it whenever the file changes, and checks the last
tool list again, so a tool the user just pinned works at once.

With the Gemma judge (a `JudgeService`, and "judge" among the config's layers):
- a result the core wants judged is asked about in the background. The agent gets the
  result at once; the answer reaches the session when it comes (engine.observe_verdict);
- a data-sending call, once the calls ahead of it are done, also waits for every answer
  about a result still on its way, for at most `judge_deadline` seconds. Those questions
  go ahead of other background ones. An answer that hasn't come by then counts as a check
  that failed: the result counts as unchecked, and the send is blocked (P7). This is the
  exit barrier; new calls wait behind a send at it, as behind any waiting send;
- a data-sending call the core wants judged before it runs (engine.wants_verdict) waits
  for that answer, up to the same deadline, and is decided again with it. No answer in
  time blocks it;
- every answer, or answer that didn't come, gets a "verdict" record, and the session
  keeps count of the questions, the sends that waited, and how much of the judge's time
  the agent's own work hid (`judge_totals`);
- while the judge is off (its day's requests are used up, or the API refused its key:
  the service says which), a question comes back at once, marked off. The other layers
  decide alone: the call's decision gets a note, and the "verdict" record says "off".
  That's the step-down. It never blocks a call, unlike an answer that's late while the
  judge is on.
A reset first lets the results still being checked reach the session (`settle`), then
forgets the questions still on their way, along with the taint.

A guard can also start with the judge off for its session (`judge_on=False`), as the
demo's sandboxes do until their visitor turns it on (`set_judge_on`, which writes a
"judge" record). It keeps the stranger's texts it reads either way, so a judge turned on
later sees what the session read before.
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
from functools import partial
from pathlib import Path
from typing import Any

from trustlayer.core import engine, messages, taint
from trustlayer.core.classifier import LIKELY
from trustlayer.core.detectors import redact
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
from trustlayer.core.judge import INJECTION, MISSING, Ruling
from trustlayer.core.judge import OFF as RULED_OFF
from trustlayer.core.pinning import standing
from trustlayer.core.records import (
    Record,
    log_answer,
    log_decision,
    log_end,
    log_held,
    log_judge,
    log_reset,
    log_tools,
    log_verdict,
    masked_arguments,
)
from trustlayer.gateway.auditlog import AuditLog
from trustlayer.gateway.config import ConfigError, load_pins
from trustlayer.gateway.state import HOLD_MINUTES, TOUCH_SECONDS, SeenTool, StateStore
from trustlayer.judge.prompts import MAX_SOURCES, Read, call_prompt, shown_result
from trustlayer.judge.service import (
    ASKED,
    BATCHED,
    CACHED,
    DEADLINE,
    DROPPED,
    FAILED,
    LATE,
    OFF,
    Judged,
    JudgeService,
    Pending,
    Share,
)

# Every layer the gateway runs without the judge, which a config adds when it has a key.
LAYERS = frozenset({"pinning", "rules", "detectors", "taint", "classifier", "scorecard"})
CALL_TIMEOUT = 60.0  # seconds a server gets to answer one call
BARRIER_MARGIN = 5.0  # extra seconds a send waits, so the calls ahead of it time out first
JUDGE_DEADLINE = DEADLINE  # seconds a data-sending call waits for the judge's answers
SETTLE_SECONDS = 5.0  # how long closing or a reset waits for results still being checked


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


# Runs a function away from the event loop, and returns what it returned: work(function, *args).
Work = Callable[..., Awaitable[Any]]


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
    judge_waited: float = 0.0  # seconds it waited for the judge before it was decided


@dataclass(slots=True, eq=False)
class Question:
    """A question about a result, put to the judge in the background."""

    call: ToolCall  # the read that returned the result
    text: str  # the result as the server sent it
    asked: float  # on the guard's timer
    pending: Pending | None = None  # the service's handle, once it's asked
    urgent: bool = False  # a send waits on it
    answered: float | None = None
    applied: bool = False  # its answer, or the lack of one, has reached the session
    discarded: str = ""  # why its answer never will apply: a reset, or the judge turned off
    waiting_since: float | None = None  # when a send began to wait on it
    held_up: float = 0.0  # seconds sends spent waiting on it


@dataclass(slots=True)
class JudgeTotals:
    """What the judge did in one session. `busy` counts the seconds the model worked on an
    answer, from asking until it came, or until the session gave up on it; `held_up` the
    part of those a call spent waiting. The rest was hidden behind the agent's own work."""

    questions: int = 0
    about_calls: int = 0
    injection: int = 0  # injection verdicts
    no_verdict: int = 0  # answers that brought no verdict in time: missing, late, dropped
    dropped: int = 0
    cached: int = 0
    off: int = 0  # questions the judge didn't take, because it was off
    sends: int = 0  # data-sending calls decided
    sends_waited: int = 0  # of those, the ones that waited for the judge
    wait_max: float = 0.0
    busy: float = 0.0
    held_up: float = 0.0

    @property
    def hidden_share(self) -> float | None:
        """The share of the judge's time no call waited for, or None before any answer."""
        if self.busy <= 0:
            return None
        return min(1.0, max(0.0, 1.0 - self.held_up / self.busy))

    def as_dict(self) -> dict[str, Any]:
        hidden = self.hidden_share
        return {
            "questions": self.questions,
            "about_calls": self.about_calls,
            "injection": self.injection,
            "no_verdict": self.no_verdict,
            "dropped": self.dropped,
            "cached": self.cached,
            "off": self.off,
            "sends": self.sends,
            "sends_waited": self.sends_waited,
            "wait_max": round(self.wait_max, 3),
            "busy": round(self.busy, 3),
            "held_up": round(self.held_up, 3),
            "hidden_share": None if hidden is None else round(hidden, 4),
        }


@dataclass(frozen=True, slots=True)
class _Waited:
    """How a send's wait at the exit barrier went."""

    seconds: float = 0.0
    happened: bool = False  # answers were on their way when it arrived
    late: bool = False  # one of them didn't come in time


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
        judge: JudgeService | None = None,
        judge_deadline: float = JUDGE_DEADLINE,
        judge_on: bool = True,
        judge_share: Share | None = None,
        work: Work | None = None,
    ) -> None:
        if ("judge" in config.layers) != (judge is not None):
            raise ValueError("the judge layer needs a judge service, and a judge service the layer")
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
        self._scanning = 0  # results the agent has, whose check hasn't reached the session
        self._finished = 0  # results handed to the agent so far: it numbers their checks
        self._applied = 0  # checks that have reached the session, in the results' order
        self._scans: set[asyncio.Task[None]] = set()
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
        self.judge = judge
        self.judge_deadline = judge_deadline
        self.judge_on = judge_on and judge is not None  # whether it's asked in this session
        self.judge_share = judge_share  # whose requests its questions are, on a shared service
        self.judge_totals = JudgeTotals()
        self._questions: list[Question] = []  # about results, while their answers are on the way
        self._reads: list[Read] = []  # the latest texts strangers wrote, for call questions
        self._earlier_reads = 0  # older ones, left out of call questions
        self._judging: set[asyncio.Task[None]] = set()
        self._timer = time.monotonic  # the judge's waits, which the clock above mustn't move
        self._work = work  # how its decisions run in a thread; None runs them right here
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

    @property
    def scanning(self) -> int:
        """Results the agent already has, whose check hasn't reached the session yet."""
        return self._scanning

    @property
    def waiting_for_judge(self) -> int:
        """Questions about results whose answers haven't reached the session yet."""
        return len(self._questions)

    @property
    def judge_active(self) -> bool:
        """Whether the judge is asked: there's a judge, and it's on for this session."""
        return self.judge is not None and self.judge_on

    async def set_judge_on(self, on: bool, note: str = "") -> bool:
        """Turn the judge on or off for this session, from its next call: a "judge"
        record, with `note` saying who did. Turned off, it forgets the questions still on
        their way. Returns whether anything changed."""
        if self.judge is None:
            raise ValueError("this guard has no judge to turn on or off")
        async with self._turn:
            if on == self.judge_on or self._closed:
                return False
            self.judge_on = on
            if not on:
                self._forget_questions("the judge was turned off", keep_reads=True)
            at = self.clock()
            self._write(
                log_judge(self._last, self.session.session_id, on=on, note=note, at=at),
                urgent=True,
            )
            self._touch(force=True)
            self._turn.notify_all()  # a send at the exit barrier no longer waits on them
            return True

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
        Closing twice does nothing more. Results still being checked get a few seconds to
        reach the session first."""
        await self.settle()
        async with self._turn:
            if self._closed:
                return
            self._closed = True
            for task in self._judging:
                task.cancel()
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
        call: a "reset" record, then the core's reset. Fingerprints of private text, approvals
        and what the user refused stay. Results still being checked reach the session first, so
        the reset covers them too."""
        await self.settle()
        async with self._turn:
            self._write(log_reset(self._last, self.session.session_id, self.clock()), urgent=True)
            self.session = engine.reset_taint(self.session)
            self._forget_questions("a reset")
            self._turn.notify_all()  # a send at the exit barrier no longer waits on them

    def flush(self) -> None:
        """Write the records waiting for the next batch. The gateway calls it every second."""
        if self.store is not None and not self._closed:
            self.store.flush()

    async def settle(self, timeout: float = SETTLE_SECONDS) -> bool:
        """Wait, at most `timeout` seconds, until every result already handed to the agent
        has been checked, and its check has reached the session. Whether they all have."""
        pending = [task for task in self._scans if not task.done()]
        if pending:
            await asyncio.wait(pending, timeout=timeout)
        return all(task.done() for task in pending)

    async def begin(
        self,
        server: str,
        tool: str,
        arguments: Mapping[str, Any],
        approver: Approver | None = None,
    ) -> Outcome:
        """Decide a call once the calls and checks ahead of it allow (see the module's notes),
        and ask the user when the core says to: through `approver` if given, the guard's own
        otherwise."""
        async with self._turn:
            waited = _Waited()
            failure: Exception | None = None
            if self.sends(server, tool):
                self.judge_totals.sends += 1
                self._sends_waiting += 1
                try:
                    async with asyncio.timeout(self.call_timeout + BARRIER_MARGIN):
                        await self._turn.wait_for(lambda: self._running == 0)
                except TimeoutError as exc:
                    return await self._decide(server, tool, arguments, approver, failure=exc)
                else:
                    if self.judge_active:
                        waited = await self._wait_for_answers()
                finally:
                    self._sends_waiting -= 1
                    self._turn.notify_all()
            else:
                try:
                    async with asyncio.timeout(self.call_timeout + BARRIER_MARGIN):
                        await self._turn.wait_for(
                            lambda: self._sends_waiting == 0 and self._scanning == 0
                        )
                except TimeoutError as exc:
                    failure = exc
            outcome = await self._decide(
                server, tool, arguments, approver, failure=failure, waited=waited
            )
            if outcome.proceed:
                self._running += 1
            return outcome

    async def finish(self, outcome: Outcome, content: str, is_error: bool) -> str | None:
        """What the agent gets back from a call that ran: the result, cleaned. None means it
        couldn't even be cleaned, so the agent mustn't get it, and the session now counts as
        tainted.

        The rest of the result's check runs in a worker thread, off the agent's path, and
        reaches the session in the order the results came back. Until it has, the call
        still counts as running, so the calls after it wait for it (see the module's
        notes), and `settle` waits for every one."""
        result = ToolResult(outcome.call.call_id, content, is_error, at=self.clock())
        try:
            shown = engine.agent_view(self.config, result)
        except Exception:
            async with self._turn:
                self.session = engine.unchecked_result(self.config, self.session, result.at)
                self._running -= 1
                self._touch()
                self._turn.notify_all()
            return None
        turn = self._finished
        self._finished += 1
        self._scanning += 1
        task = asyncio.get_running_loop().create_task(self._scan(outcome.call, result, turn))
        self._scans.add(task)
        task.add_done_callback(self._scans.discard)
        return shown

    async def _scan(self, call: ToolCall, result: ToolResult, turn: int) -> None:
        """Check a result the agent already has, then fold the check into the session once
        every result that came back before it has been folded in. Never cancelled by the
        guard: closing waits for it instead."""
        try:
            found = await (self._work or asyncio.to_thread)(
                engine.scan_result, self.config, call, result
            )
        except Exception:  # the agent has the result already; the session counts as tainted
            found = None
        async with self._turn:
            await self._turn.wait_for(lambda: self._applied == turn)
            try:
                if found is None:
                    self.session = engine.unchecked_result(self.config, self.session, result.at)
                else:
                    self._apply_scan(call, result, found)
            finally:
                self._applied += 1
                self._scanning -= 1
                self._running -= 1
                if not self._closed:
                    self._touch()
                self._turn.notify_all()

    async def _check(self, function: Callable[..., Any], *args: Any) -> Any:
        """What a pure function returns, worked out in a thread if the guard has a way to."""
        return function(*args) if self._work is None else await self._work(function, *args)

    def _apply_scan(self, call: ToolCall, result: ToolResult, found: engine.ResultScan) -> None:
        try:
            checked, self.session = engine.apply_scan(
                self.config, self.session, call, result, found
            )
        except Exception:
            self.session = engine.unchecked_result(self.config, self.session, result.at)
            return
        if self.judge is not None:
            try:
                self._note_read(call, result.content, checked)
                if checked.ask_judge and self.judge_on:
                    self._ask_about_result(call, result.content)
            except Exception:  # the agent has the result; it counts as unchecked
                self.session = engine.observe_verdict(
                    self.config, self.session, call, MISSING, result.at
                )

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
        waited: _Waited = _Waited(),
    ) -> Outcome:
        self._apply_resets()
        self._reload_pins(refresh=True)
        outcome = await self._decide_call(server, tool, arguments, approver, failure, waited)
        self._touch()
        return outcome

    async def _decide_call(
        self,
        server: str,
        tool: str,
        arguments: Mapping[str, Any],
        approver: Approver | None,
        failure: Exception | None,
        waited: _Waited,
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
        judge_waited, judged = waited.seconds, waited.happened
        if failure is None:
            before = self.session
            try:
                decision, after = await self._check(engine.inspect_call, self.config, before, call)
            except Exception as exc:
                decision, after = engine.failed_decision(self.config, call, exc), before
            else:
                if self.judge_active:
                    decision, after, asked = await self._judged(
                        call, before, decision, after, waited
                    )
                    judge_waited += asked
                    judged = judged or asked > 0
            self.session = after
        else:
            decision = engine.failed_decision(self.config, call, failure)
        if judged:
            self.judge_totals.sends_waited += 1
            self.judge_totals.wait_max = max(self.judge_totals.wait_max, judge_waited)
        outcome = await self._settle(call, decision, approver)
        return replace(outcome, judge_waited=judge_waited) if judge_waited else outcome

    async def _settle(
        self, call: ToolCall, decision: Decision, approver: Approver | None
    ) -> Outcome:
        """Log a decision, then run, hold or refuse the call as it says, asking the user
        first when it says to."""
        risky = self.risky(call.server, call.tool)
        record = await self._check(log_decision, self._last, call, decision, self._canaries)
        logged = self._write(record, urgent=risky)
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
            return self._hold(call, decision, record)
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

    def _hold(self, call: ToolCall, decision: Decision, record: Record) -> Outcome:
        """Hold a call for the user to approve from a terminal, with its arguments and reasons
        as its record has them, masked. Nothing is settled in the core: the user hasn't said
        no, and the same call may come back approved."""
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

    # The judge

    async def _judged(
        self,
        call: ToolCall,
        before: Session,
        decision: Decision,
        after: Session,
        waited: _Waited,
    ) -> tuple[Decision, Session, float]:
        """The decision with the judge's part folded in, the session after it, and the
        seconds the call waited for an answer about itself (0 when it didn't)."""
        try:
            if waited.late:  # an answer about a result didn't come in time (P7)
                ruling, seconds = MISSING, 0.0
            elif engine.wants_verdict(self.config, before, call, decision):
                ruling, seconds = await self._ask_about_call(call)
            else:
                return decision, after, 0.0
            decision, after = await self._check(
                engine.inspect_call, self.config, before, call, ruling
            )
            return decision, after, seconds
        except Exception as exc:  # the judge's part failed as a whole: as if no answer came
            return engine.failed_decision(self.config, call, exc), before, 0.0

    async def _ask_about_call(self, call: ToolCall) -> tuple[Ruling, float]:
        """Ask the judge about a call before it runs, and wait for the answer."""
        prompt = await self._check(
            partial(
                call_prompt,
                call,
                tuple(self._reads),
                classifier=self.config.classifier,
                canaries=self._canaries,
                earlier=self._earlier_reads,
            )
        )
        assert self.judge is not None
        start = self._timer()
        found = await self.judge.ask_call(prompt, self.judge_deadline, share=self.judge_share)
        seconds = 0.0 if found.how == CACHED else self._timer() - start
        totals = self.judge_totals
        totals.questions += 1
        totals.about_calls += 1
        self._count(found)
        if found.how in (ASKED, BATCHED, LATE):  # a late one held the call up all the same
            totals.busy += seconds
            totals.held_up += seconds
        self._write(self._verdict(call, "call", found, waited=seconds), urgent=False)
        return _ruling(found), seconds

    def _note_read(self, call: ToolCall, text: str, checked: ResultDecision) -> None:
        """Keep a stranger's text, or one the classifier found likely injected, for the
        questions about calls that may follow."""
        if taint.reads_untrusted(self.config.policy, call) or LIKELY in checked.labels:
            self._remember_read(Read(taint.describe(call), text))

    def _remember_read(self, read: Read) -> None:
        self._reads.append(read)
        if len(self._reads) > MAX_SOURCES:  # a call question shows only the latest ones
            self._reads.pop(0)
            self._earlier_reads += 1

    def _ask_about_result(self, call: ToolCall, text: str) -> None:
        """Ask about a result in the background: the agent gets it without waiting."""
        question = Question(call, text, self._timer())
        self._questions.append(question)
        self.judge_totals.questions += 1
        task = asyncio.get_running_loop().create_task(self._judge_result(question))
        self._judging.add(task)
        task.add_done_callback(self._judging.discard)

    async def _judge_result(self, question: Question) -> None:
        assert self.judge is not None
        try:
            source = redact(taint.describe(question.call), self._canaries)
            shown = await self._check(
                partial(
                    shown_result,
                    question.text,
                    classifier=self.config.classifier,
                    canaries=self._canaries,
                )
            )
            question.pending = self.judge.ask_result(
                source, shown, urgent=question.urgent, share=self.judge_share
            )
            found = await question.pending.future
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # the question couldn't even be asked: no verdict (P7)
            found = Judged(None, f"the question couldn't be asked ({type(exc).__name__})", FAILED)
        async with self._turn:
            self._take_answer(question, found)

    def _take_answer(self, question: Question, found: Judged) -> None:
        """Fold an answer about a result into the session, and record it."""
        if self._closed:
            return
        now = self._timer()
        question.answered = now
        if question.waiting_since is not None:  # a send is waiting on it right now
            question.held_up += now - max(question.waiting_since, question.asked)
            question.waiting_since = None
        totals = self.judge_totals
        late = question.applied
        if not late:
            if found.how in (ASKED, BATCHED):
                totals.busy += now - question.asked
                totals.held_up += question.held_up
            self._count(found)
            self._apply_answer(question, found)
        elif found.verdict == INJECTION and not question.discarded:
            totals.injection += 1  # a late find still makes the session stricter (P6)
            self._apply_answer(question, found)
        outcome = None
        if late:
            outcome = f"{_outcome(found)}, after {question.discarded or 'the deadline'}"
        record = self._verdict(
            question.call, "result", found, waited=question.held_up, outcome=outcome
        )
        self._write(record, urgent=False)
        question.text = ""
        self._touch()
        self._turn.notify_all()

    def _apply_answer(self, question: Question, found: Judged) -> None:
        self.session = engine.observe_verdict(
            self.config, self.session, question.call, _ruling(found), self.clock()
        )
        if not question.applied:
            question.applied = True
            if question in self._questions:
                self._questions.remove(question)
        if found.verdict == INJECTION and not taint.reads_untrusted(
            self.config.policy, question.call
        ):
            self._remember_read(Read(taint.describe(question.call), question.text))

    async def _wait_for_answers(self) -> _Waited:
        """The exit barrier: wait for every answer about a result still on its way, for
        at most the judge's deadline. One that hasn't come by then counts as unchecked."""
        pending = [question for question in self._questions if not question.applied]
        if not pending:
            return _Waited()
        start = self._timer()
        for question in pending:
            question.urgent = True
            question.waiting_since = start
            if question.pending is not None and self.judge is not None:
                self.judge.promote(question.pending)
        try:
            async with asyncio.timeout(self.judge_deadline):
                await self._turn.wait_for(lambda: all(q.applied for q in pending))
        except TimeoutError:
            pass
        end = self._timer()
        late = [question for question in pending if not question.applied]
        for question in late:
            if question.waiting_since is not None:
                question.held_up += end - max(question.waiting_since, question.asked)
                question.waiting_since = None
            self._give_up(question)
        return _Waited(seconds=end - start, happened=True, late=bool(late))

    def _give_up(self, question: Question) -> None:
        """An answer a send waited for didn't come in time: the result counts as
        unchecked (P7). If the answer comes later, an injection still counts."""
        self.session = engine.observe_verdict(
            self.config, self.session, question.call, MISSING, self.clock()
        )
        question.applied = True
        self._questions.remove(question)
        totals, seconds = self.judge_totals, self._timer() - question.asked
        totals.no_verdict += 1
        totals.busy += seconds
        totals.held_up += question.held_up
        why = f"no answer within {self.judge_deadline:g} seconds, so the result counts as unchecked"
        found = Judged(None, why, LATE, seconds)
        self._write(
            self._verdict(question.call, "result", found, waited=question.held_up), urgent=False
        )

    def _forget_questions(self, why: str, *, keep_reads: bool = False) -> None:
        """After a reset, the answers on their way and the texts kept for call questions
        belong to the session as it was. When the judge is turned off, only the answers
        do: the texts stay, for when it's turned on again."""
        for question in self._questions:
            question.applied = True
            question.discarded = why
            question.waiting_since = None
        self._questions.clear()
        if not keep_reads:
            self._reads.clear()
            self._earlier_reads = 0

    def _count(self, found: Judged) -> None:
        totals = self.judge_totals
        if found.how == OFF:
            totals.off += 1
            return
        if found.verdict == INJECTION:
            totals.injection += 1
        elif found.verdict is None:
            totals.no_verdict += 1
        if found.how == DROPPED:
            totals.dropped += 1
        elif found.how == CACHED:
            totals.cached += 1

    def _verdict(
        self,
        call: ToolCall,
        about: str,
        found: Judged,
        *,
        waited: float,
        outcome: str | None = None,
    ) -> Record:
        """The record of an answer about `call`, or of one that didn't come."""
        if outcome is None:
            outcome = _outcome(found)
        details = (
            f"about={about}",
            f"how={found.how}",
            f"seconds={found.seconds:.3f}",
            f"waited={waited:.3f}",
        )
        return log_verdict(
            self._last,
            call,
            about=about,
            outcome=outcome,
            note=found.reason,
            details=details,
            at=self.clock(),
            canaries=self._canaries,
        )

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
        self._forget_questions("a reset")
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
            stands = standing(session, tool.name)
            pinned = self.config.pins.get(tool.name) if stands == "changed" else None
            seen.append(
                SeenTool(
                    name=tool.name,
                    server=tool.server,
                    tool=tool.tool,
                    description=tool.description,
                    input_schema=dict(tool.input_schema),
                    standing=stands,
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
                tainted_by=self.tainted_by,
                approved=approved,
                client=self.client,
                judge=self.judge_totals.as_dict() if self.judge is not None else None,
            )
        except Exception:
            return
        self._touched = (now, tainted, approved, self.client)

    def masked_arguments(self, call: ToolCall) -> tuple[str, ...]:
        """A call's arguments with every secret masked, for an approval prompt."""
        return masked_arguments(call, self._canaries)

    @property
    def tainted_by(self) -> tuple[str, ...]:
        """What tainted the session, with every secret masked, to store or to show."""
        return tuple(redact(source, self._canaries) for source in self.session.tainted_by)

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


def _ruling(found: Judged) -> Ruling:
    """The core's ruling on an answer: OFF when the judge was off, the verdict otherwise."""
    if found.how == OFF:
        return Ruling(RULED_OFF, found.reason)
    return Ruling(found.verdict, found.reason if found.verdict else "")


def _outcome(found: Judged) -> str:
    """A verdict record's outcome: the verdict, or what became of the question."""
    if found.verdict:
        return found.verdict
    named = {DROPPED: "dropped", FAILED: "failed", LATE: "late", OFF: "off"}
    return named.get(found.how, "no verdict")
