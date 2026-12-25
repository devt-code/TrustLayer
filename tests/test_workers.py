"""The demo's worker threads (`trustlayer.api.workers`): who goes first, and who pays."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from trustlayer.api.limits import Bill
from trustlayer.api.workers import GUESS, LIGHT, LONG, QUICK, WAITING, Workers


def new(timer: Callable[[], float] = time.thread_time) -> Workers:
    # A clock that stands still, so nothing is paid back while a test runs.
    return Workers(Bill(2.0, 0.02, clock=lambda: 0.0), timer)


def run(work: Callable[[Workers], Awaitable[Any]], workers: Workers | None = None) -> Any:
    workers = workers or new()

    async def go() -> Any:
        try:
            return await asyncio.wait_for(work(workers), 10)
        finally:
            workers.close()

    return asyncio.run(go())


class Gate:
    """Work that holds its thread until it's let go."""

    def __init__(self) -> None:
        self.open = threading.Event()
        self.began: list[str] = []

    def hold(self, name: str) -> str:
        self.began.append(name)
        assert self.open.wait(10)
        return name

    async def until(self, count: int) -> None:
        """Wait until so much work has begun, and give more a chance to."""
        while len(self.began) < count:
            await asyncio.sleep(0.001)
        await asyncio.sleep(0.02)


def test_work_runs_in_a_thread_and_the_service_keeps_answering() -> None:
    async def work(workers: Workers) -> Any:
        gate = Gate()
        slow = asyncio.create_task(workers.run("a", gate.hold, "slow"))
        await gate.until(1)
        assert not slow.done()  # and this loop got here: nothing waits for the work
        gate.open.set()
        return await slow, await workers.run("a", threading.current_thread)

    answer, thread = run(work)
    assert answer == "slow" and thread is not threading.main_thread()


def test_an_error_reaches_whoever_asked_and_the_thread_goes_on() -> None:
    def broken() -> None:
        raise KeyError("x")

    async def work(workers: Workers) -> Any:
        for _ in range(5):  # more often than there are threads
            with pytest.raises(KeyError):
                await workers.run("a", broken)
        return await workers.run("a", int, "7")

    assert run(work) == 7


def test_work_is_billed_by_the_processor_time_it_took() -> None:
    ticks = iter([0.0, 0.7, 10.0, 10.1])  # what the thread's clock reads: before and after each
    workers = new(lambda: next(ticks))

    async def work(workers: Workers) -> None:
        await workers.run("a", int)
        assert workers.bill.owes("a") == pytest.approx(0.7)
        await workers.run("b", int)
        assert workers.bill.owes("a") == pytest.approx(0.7)
        assert workers.bill.owes("b") == pytest.approx(0.1)

    run(work, workers)


def test_waiting_costs_nothing_and_working_does() -> None:
    def busy() -> None:
        until = time.thread_time() + 0.05
        while time.thread_time() < until:
            pass

    async def work(workers: Workers) -> tuple[float, float]:
        await workers.run("patient", time.sleep, 0.1)
        await workers.run("busy", busy)
        return workers.bill.owes("patient"), workers.bill.owes("busy")

    patient, worked = run(work)
    assert patient < 0.04 and worked >= 0.05


def test_whoever_owes_the_least_goes_first() -> None:
    async def work(workers: Workers) -> Any:
        gate = Gate()
        holding = [asyncio.create_task(workers.run(k, gate.hold, k)) for k in ("one", "two")]
        await gate.until(2)
        order: list[str] = []
        for key, owed in (("heavy", 0.09), ("light", 0.01), ("middling", 0.05)):
            workers.bill.add(key, owed)
            holding.append(asyncio.create_task(workers.run(key, order.append, key)))
        await asyncio.sleep(0.01)
        assert order == [], "both threads are taken"
        gate.open.set()
        await asyncio.gather(*holding)
        return order

    # Two threads come free at about the same time, so only who is last is certain.
    assert run(work)[-1] == "heavy"


def test_the_last_quick_thread_is_kept_for_someone_who_owes_little() -> None:
    async def work(workers: Workers) -> None:
        gate = Gate()
        workers.bill.add("greedy", LIGHT + 1)
        greedy = [asyncio.create_task(workers.run("greedy", gate.hold, str(n))) for n in range(5)]
        await gate.until(1)
        assert gate.began == ["0"], "one thread at most, however much they send"
        assert await workers.run("light", int, "7") == 7, "and someone else gets the other"
        gate.open.set()
        await asyncio.gather(*greedy)
        assert len(gate.began) == 5

    run(work)


def test_slow_work_only_holds_up_its_own_lane() -> None:
    async def work(workers: Workers) -> None:
        gate = Gate()
        slow = [asyncio.create_task(workers.run("a", gate.hold, "x", lane=LONG)) for _ in range(3)]
        slow += [
            asyncio.create_task(workers.run("b", gate.hold, "y", lane=WAITING)) for _ in range(10)
        ]
        await gate.until(11)
        assert gate.began.count("x") == 1 and gate.began.count("y") == 10
        assert await workers.run("c", int, "7", lane=QUICK) == 7
        gate.open.set()
        await asyncio.gather(*slow)

    run(work)


def test_a_visitor_who_leaves_before_their_work_begins_owes_nothing() -> None:
    async def work(workers: Workers) -> None:
        gate = Gate()
        first = asyncio.create_task(workers.run("a", gate.hold, "first", lane=LONG))
        await gate.until(1)
        gone = asyncio.create_task(workers.run("b", gate.hold, "never", lane=LONG))
        await asyncio.sleep(0.01)
        assert workers.bill.owes("b") == pytest.approx(GUESS)
        gone.cancel()
        with pytest.raises(asyncio.CancelledError):
            await gone
        assert workers.bill.owes("b") == pytest.approx(0)
        gate.open.set()
        await first
        assert gate.began == ["first"], "nor does the work ever begin"

    run(work)


def test_a_visitor_who_leaves_while_it_runs_still_pays_for_it() -> None:
    ticks = iter([0.0, 3.0])

    async def work(workers: Workers) -> None:
        gate = Gate()
        gone = asyncio.create_task(workers.run("a", gate.hold, "x", lane=LONG))
        await gate.until(1)
        gone.cancel()
        with pytest.raises(asyncio.CancelledError):
            await gone
        gate.open.set()
        while workers.bill.owes("a") < 1:
            await asyncio.sleep(0.001)
        assert workers.bill.owes("a") == pytest.approx(3.0)

    run(work, new(lambda: next(ticks)))


def test_work_still_waiting_when_the_service_stops_is_dropped() -> None:
    async def work(workers: Workers) -> None:
        gate = Gate()
        running = asyncio.create_task(workers.run("a", gate.hold, "x", lane=LONG))
        await gate.until(1)
        workers.close()
        gate.open.set()
        assert await running == "x", "what has begun runs to its end"

    run(work)
