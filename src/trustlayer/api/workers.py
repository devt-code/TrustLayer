"""Threads for the work that keeps the processor busy, and a fair queue for them.

The service has one event loop, and while it works something out, nothing else gets an
answer: not even the health check, and Render restarts a service whose health check fails.
So anything that can take more than a few milliseconds runs in a thread, in one of three
lanes, so that slow work can only hold up more of its kind:

- quick: a guided run, a decision on a connector's call, the check of a result or of a
  hash chain. Two threads: Python runs one at a time, and the free instance has a tenth of
  a CPU to give them, so more wouldn't help;
- long: a custom attack, whose steps can copy each other into arguments that take a while
  to check. One thread;
- waiting: a run that also waits for Gemma. Ten threads, which mostly wait.

Each piece of work is timed by the processor time its thread used, so waiting is free, and
that time goes on its visitor's bill (`trustlayer.api.limits.Bill`), even when the visitor
has left by the time it's done. Until then it counts as GUESS. The bill decides who goes
first: when there's more work than threads, whoever owes the least is next, and the last
free quick thread is kept for someone who owes less than LIGHT. So a visitor who sends
much, or slow, work waits behind everyone who doesn't.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any, TypeVar

from trustlayer.api.limits import Bill

QUICK, LONG, WAITING = "quick", "long", "waiting"
GUESS = 0.01  # seconds a piece of work counts as until it's done: about one guided run
LIGHT = 0.1  # seconds owed, at most, to use the last free quick thread

T = TypeVar("T")


@dataclass(slots=True, eq=False)
class _Job:
    key: str
    work: Callable[[], Any]
    done: asyncio.Future[Any]


class _Lane:
    """Some threads, `kept` of them for whoever owes little, and the work waiting for one.
    Only the event loop touches it."""

    def __init__(self, name: str, threads: int, kept: int = 0) -> None:
        self.free = threads
        self.kept = kept
        self.queue: list[_Job] = []
        self.threads = ThreadPoolExecutor(threads, name)


class Workers:
    def __init__(self, bill: Bill, timer: Callable[[], float] = time.thread_time) -> None:
        self.bill = bill
        self._timer = timer
        self._lanes = {QUICK: _Lane(QUICK, 2, kept=1), LONG: _Lane(LONG, 1)}
        self._lanes[WAITING] = _Lane(WAITING, 10)

    async def run(self, key: str, work: Callable[..., T], *args: object, lane: str = QUICK) -> T:
        """What `work(*args)` returns, worked out in one of the lane's threads, on `key`'s
        bill."""
        chosen = self._lanes[lane]
        job = _Job(key, partial(work, *args), asyncio.get_running_loop().create_future())
        self.bill.add(key, GUESS)
        chosen.queue.append(job)
        self._start(chosen)
        try:
            return await job.done
        finally:
            if job in chosen.queue:  # the visitor left before it began: nothing to do, or owe
                chosen.queue.remove(job)
                self.bill.add(key, -GUESS)

    def _start(self, lane: _Lane) -> None:
        """Give each free thread the work of whoever owes the least."""
        while lane.free and lane.queue:
            job = min(lane.queue, key=lambda waiting: self.bill.owes(waiting.key))
            if lane.free <= lane.kept and self.bill.owes(job.key) > LIGHT:
                return
            lane.queue.remove(job)
            lane.free -= 1
            running = asyncio.get_running_loop().run_in_executor(lane.threads, self._timed, job)
            running.add_done_callback(partial(self._finish, lane, job))

    def _timed(self, job: _Job) -> tuple[Any, Exception | None, float]:
        """In the thread: do the work, and time it."""
        start = self._timer()
        try:
            return job.work(), None, self._timer() - start
        except Exception as exc:
            return None, exc, self._timer() - start

    def _finish(self, lane: _Lane, job: _Job, running: asyncio.Future[Any]) -> None:
        """Back on the event loop: settle the bill, hand over the answer, start what's next."""
        lane.free += 1
        if running.cancelled():  # the service is stopping
            job.done.cancel()
            return
        answer, problem, took = running.result()
        self.bill.add(job.key, took - GUESS)
        if not job.done.done():  # unless the visitor left
            if problem is None:
                job.done.set_result(answer)
            else:
                job.done.set_exception(problem)
        self._start(lane)

    def close(self) -> None:
        """Start nothing more. Work that has begun runs to its end."""
        for lane in self._lanes.values():
            lane.threads.shutdown(wait=False, cancel_futures=True)
