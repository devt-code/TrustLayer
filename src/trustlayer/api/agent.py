"""Runs with Gemma as the agent, for the Attack Lab: started at once, then followed.

A run takes a while: each of the agent's turns is a request to the Gemini API. So the
service starts it in a worker thread and answers at once with the run's id. The page then
follows its events, as server-sent events (`GET /api/lab/agent/<id>/stream`), or, if the
stream can't get through, by asking for the ones after the last it has
(`GET /api/lab/agent/<id>?after=<n>`). Both read the same list, kept in memory until
KEEP_SECONDS after the run ends. A stream that drops comes back where it left off: every
event has a number, and the browser sends the last one it saw. So a stream also ends on
its own after STREAM_SECONDS, and the browser opens the next: none stays open for longer
than that, whatever its page does.

The events, in order:
- start: the scenario, the configuration and the model;
- turn: the agent is waiting for the model's next turn, and which turn it is;
- call: a call the agent made, decided, and run or refused, in the results file's shape;
- done: the whole run, scored, in the results file's shape, and what the agent cost;
- failed: the run couldn't finish, and why.

The id is random and long: only the page that started a run can follow it. At most
MAX_RUNNING runs go at once, since each holds a worker thread, and Gemma's free quota is
shared by every visitor.
"""

from __future__ import annotations

import asyncio
import secrets
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

KEEP_SECONDS = 600.0  # a finished run stays this long, for a page that comes back to it
MAX_KEPT = 50  # runs kept at once; the oldest finished one goes first
MAX_RUNNING = 2  # runs going at once
KEEPALIVE_SECONDS = 15.0  # a stream that's quiet this long says it's still there
STREAM_SECONDS = 120.0  # the longest one stream stays open
END_EVENTS = frozenset({"done", "failed"})

Emit = Callable[[dict[str, Any]], None]


@dataclass(slots=True, eq=False)
class AgentRun:
    """One run's events so far. Only the service's event loop changes it."""

    id: str
    created: float
    events: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    ended: float | None = None
    changed: asyncio.Event = field(default_factory=asyncio.Event)

    def add(self, event: dict[str, Any]) -> None:
        """Add an event, numbered; nothing comes after the one that ends the run."""
        if self.done:
            return
        self.events.append({**event, "seq": len(self.events)})
        if event.get("event") in END_EVENTS:
            self.done = True
        self.changed.set()

    def after(self, seq: int) -> list[dict[str, Any]]:
        """The events numbered after `seq`."""
        return self.events[max(seq + 1, 0) :]

    async def follow(
        self, after: int, keepalive: float = KEEPALIVE_SECONDS, longest: float = STREAM_SECONDS
    ) -> AsyncIterator[dict[str, Any] | None]:
        """The events after `after`, as they come, until the run ends or `longest` seconds
        have passed; None whenever it has been quiet for `keepalive` seconds."""
        seen = after
        until = time.monotonic() + longest
        while time.monotonic() < until:
            self.changed.clear()
            new = self.after(seen)
            for event in new:
                yield event
            if new:
                seen = new[-1]["seq"]
                continue
            if self.done:
                return
            try:
                await asyncio.wait_for(self.changed.wait(), keepalive)
            except TimeoutError:
                yield None


class AgentRuns:
    """Every run kept in memory, and how many are going."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.time,
        keep: float = KEEP_SECONDS,
        limit: int = MAX_KEPT,
        running: int = MAX_RUNNING,
    ) -> None:
        self.clock = clock
        self.keep = keep
        self.limit = limit
        self.max_running = running
        self.running = 0
        self._runs: OrderedDict[str, AgentRun] = OrderedDict()
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def full(self) -> bool:
        """Whether as many runs are going as may go at once."""
        return self.running >= self.max_running

    def start(self, work: Callable[[Emit], None]) -> AgentRun:
        """A new run, with `work` started in a worker thread. `work` gets `emit`, which adds
        an event from that thread; if it raises, or ends without a last event, the run ends
        as failed."""
        loop = asyncio.get_running_loop()
        self._expire()
        run = AgentRun(secrets.token_urlsafe(18), self.clock())
        self._runs[run.id] = run
        while len(self._runs) > self.limit:
            oldest = next((key for key, kept in self._runs.items() if kept.done), None)
            if oldest is None:
                break
            del self._runs[oldest]
        self.running += 1

        def emit(event: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(run.add, event)

        async def go() -> None:
            try:
                await asyncio.to_thread(work, emit)
            except Exception as exc:  # the run broke: say so, without what it held
                run.add({"event": "failed", "why": f"the run broke ({type(exc).__name__})"})
            finally:
                run.add({"event": "failed", "why": "the run ended without a result"})
                run.ended = self.clock()
                self.running -= 1

        task = loop.create_task(go())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return run

    def get(self, run_id: str) -> AgentRun | None:
        """The run with that id, while it's kept."""
        self._expire()
        return self._runs.get(run_id)

    def __len__(self) -> int:
        return len(self._runs)

    def _expire(self) -> None:
        now = self.clock()
        for key in [
            key
            for key, run in self._runs.items()
            if run.ended is not None and now - run.ended > self.keep
        ]:
            del self._runs[key]
