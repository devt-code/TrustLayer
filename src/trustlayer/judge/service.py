"""The Gemma judge as the gateway runs it: in the background, within the rate limits.

The guard asks two kinds of question (trustlayer.judge.prompts):
- about a result the classifier wasn't sure of. It's asked in the background: the agent
  gets the result at once, and the answer reaches the session when it comes;
- about a data-sending call, before the call runs. The call waits for the answer, up to a
  deadline.

`JudgeService` puts both to the model:
- a question a call waits on (an exit question) goes first, and may use the share of the
  rate limits kept for exits (trustlayer.judge.scheduler). A background question the guard
  promotes, because a send now waits on it, goes as one too;
- background questions that pile up, while the limits or the requests already on their
  way hold them back, go together, up to BATCH texts in one request;
- a background question that waits longer than MAX_WAIT for its turn is dropped, and so
  is one asked while MAX_QUEUE wait, or once the day's requests are used up;
- answers are kept by content: the same text, prepared and masked as the judge sees it,
  isn't asked about twice while its answer is kept. A question already on its way is
  shared, not asked again;
- an answer without a verdict, a dropped question and a request that failed all come back
  without a verdict, which the guard treats as a check that failed (P7).

Nothing here decides anything: the core does, with the answers (core/judge.py).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import itertools
import json
import math
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from trustlayer.judge.client import Backend, ModelError, Prompt, RateLimited, Refused
from trustlayer.judge.prompts import VERSION, results_prompt
from trustlayer.judge.scheduler import (
    BACKGROUND,
    DEFAULT_LIMITS,
    EXIT,
    Grant,
    Limits,
    Scheduler,
    estimate,
)
from trustlayer.judge.verdicts import parse, parse_batch, request_key

DEADLINE = 10.0  # seconds a data-sending call waits for the judge's answers, by default
BATCH = 4  # texts one request may carry
BATCH_TOKENS = 6_000  # estimated tokens one batched request may carry
MAX_WAIT = 30.0  # seconds a background question may wait for its turn
MAX_QUEUE = 64  # background questions waiting at once; one more is dropped
RUNNING = 2  # background requests on their way at once; exit requests don't count
REQUEST_SECONDS = 30.0  # the longest a background request may take, retries included
PAUSE = 10.0  # seconds to pause after a 429 that didn't say how long
CACHE_SIZE = 4_096  # answers kept

# What became of a question.
ASKED = "asked"  # answered by a request of its own
BATCHED = "batched"  # answered by a request it shared with other texts
CACHED = "cached"  # answered from an earlier answer about the same content
DROPPED = "dropped"  # never asked: the queue, the wait or the day's budget
FAILED = "failed"  # asked, but the request failed
LATE = "late"  # the caller stopped waiting before the answer came


@dataclass(frozen=True, slots=True)
class Judged:
    """The judge's answer to one question, or what became of it. `reason` is the model's
    sentence, or why there's no verdict; `seconds` the time from asking to the answer."""

    verdict: str | None  # "injection", "clean", or None when no verdict came
    reason: str = ""
    how: str = ASKED
    seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class Pending:
    """A background question on its way: `future` gives its answer."""

    key: str
    future: asyncio.Future[Judged]


@dataclass(slots=True, eq=False)
class _Item:
    key: str
    kind: str  # "result" or "call"
    tokens: int  # estimated for this text alone
    asked: float
    expires: float  # dropped if it hasn't gone by then
    future: asyncio.Future[Judged]
    priority: str
    source: str = ""  # a result's source, masked
    shown: str = ""  # a result's text, as the judge sees it
    prompt: Prompt | None = None  # a call's question


class JudgeService:
    """Asks the model the guard's questions, within `limits`, keeping the answers."""

    def __init__(
        self,
        backend: Backend,
        *,
        limits: Limits = DEFAULT_LIMITS,
        batch: int = BATCH,
        max_wait: float = MAX_WAIT,
        max_queue: int = MAX_QUEUE,
        running: int = RUNNING,
        cache_size: int = CACHE_SIZE,
        clock: Callable[[], float] = time.time,
        timer: Callable[[], float] = time.monotonic,
    ) -> None:
        if batch < 1 or running < 1 or max_queue < 1 or cache_size < 1 or max_wait <= 0:
            raise ValueError("the batch, the queue, the cache and the waits must be above zero")
        self.backend = backend
        self.scheduler = Scheduler(limits, clock=clock, timer=timer)
        self.batch = batch
        self.max_wait = max_wait
        self.max_queue = max_queue
        self.running = running
        self.cache_size = cache_size
        self.timer = timer
        self.counts: Counter[str] = Counter()  # requests, texts, tokens, and each `how`
        self.problem = ""  # the latest refusal no retry can fix, such as a bad key
        self._answers: OrderedDict[str, Judged] = OrderedDict()
        self._waiting: dict[str, _Item] = {}  # queued or on their way, by key
        self._exits: deque[_Item] = deque()
        self._background: deque[_Item] = deque()
        self._busy = 0  # background requests on their way
        self._sending: set[asyncio.Task[None]] = set()
        self._worker: asyncio.Task[None] | None = None
        self._wake: asyncio.Event | None = None
        self._closed = False

    @property
    def model(self) -> str:
        return self.backend.model

    def result_key(self, shown: str) -> str:
        """Which question a result is: the model, the question's version and the text as
        the judge sees it. The same text read twice is the same question."""
        fields = [self.model, VERSION, "result", shown]
        return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode("utf-8")).hexdigest()

    def call_key(self, prompt: Prompt) -> str:
        return request_key(self.model, prompt)

    def ask_result(self, source: str, shown: str, *, urgent: bool = False) -> Pending:
        """Ask about a result in the background. `source` is what returned it, masked, and
        `shown` its text as prompts.shown_result gives it. `urgent`: a send waits on it."""
        loop = asyncio.get_running_loop()
        key = self.result_key(shown)
        known = self._remembered(key)
        if known is not None:
            return Pending(key, _done(loop, known))
        item = self._waiting.get(key)
        if item is not None:
            self.counts["shared"] += 1
            if urgent:
                self._promote(item)
            return Pending(key, item.future)
        if self._closed:
            return Pending(key, _done(loop, Judged(None, "the gateway is stopping", DROPPED)))
        if not urgent and len(self._background) >= self.max_queue:
            self.counts[DROPPED] += 1
            why = f"the judge's queue was full, with {self.max_queue} waiting"
            return Pending(key, _done(loop, Judged(None, why, DROPPED)))
        now = self.timer()
        item = _Item(
            key=key,
            kind="result",
            tokens=estimate(results_prompt([(source, shown)])),
            asked=now,
            expires=now + self.max_wait,
            future=loop.create_future(),
            priority=EXIT if urgent else BACKGROUND,
            source=source,
            shown=shown,
        )
        self._enqueue(item)
        return Pending(key, item.future)

    def promote(self, pending: Pending) -> None:
        """A send now waits on this question: let it go ahead of background ones."""
        item = self._waiting.get(pending.key)
        if item is not None:
            self._promote(item)

    async def ask_call(self, prompt: Prompt, timeout: float) -> Judged:
        """The answer about a call, waited for at most `timeout` seconds. An answer that
        comes later is still kept, for when the same call comes back."""
        key = self.call_key(prompt)
        known = self._remembered(key)
        if known is not None:
            return known
        item = self._waiting.get(key)
        if item is not None:
            self.counts["shared"] += 1
            self._promote(item)
        elif self._closed:
            return Judged(None, "the gateway is stopping", DROPPED)
        else:
            now = self.timer()
            item = _Item(
                key=key,
                kind="call",
                tokens=estimate(prompt),
                asked=now,
                expires=now + timeout,
                future=asyncio.get_running_loop().create_future(),
                priority=EXIT,
                prompt=prompt,
            )
            self._enqueue(item)
        try:
            async with asyncio.timeout(timeout):
                return await asyncio.shield(item.future)
        except TimeoutError:
            return Judged(None, f"no answer within {timeout:g} seconds", LATE, timeout)

    def status(self) -> dict[str, Any]:
        """What the judge has done so far, for health checks and the bench."""
        return {
            "model": self.model,
            "today": self.scheduler.today,
            "day_ends": self.scheduler.day_ends,
            "spent": self.scheduler.spent,
            "waiting": len(self._waiting),
            "problem": self.problem,
            **dict(self.counts),
        }

    async def aclose(self) -> None:
        """Stop asking: every question still waiting gets no verdict."""
        self._closed = True
        tasks = [task for task in (self._worker, *self._sending) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for item in list(self._waiting.values()):
            self._resolve(item, Judged(None, "the gateway stopped", DROPPED))
        self._exits.clear()
        self._background.clear()
        with contextlib.suppress(Exception):
            await self.backend.aclose()

    # Asking

    def _enqueue(self, item: _Item) -> None:
        self._waiting[item.key] = item
        (self._exits if item.priority == EXIT else self._background).append(item)
        if self._worker is None or self._worker.done():
            self._wake = asyncio.Event()
            self._worker = asyncio.get_running_loop().create_task(self._work())
        assert self._wake is not None
        self._wake.set()

    def _promote(self, item: _Item) -> None:
        if item.priority == EXIT:
            return
        item.priority = EXIT
        if item in self._background:
            self._background.remove(item)
            self._exits.append(item)
            if self._wake is not None:
                self._wake.set()

    async def _work(self) -> None:
        """Sends what may go, when it may go: exits first, then background batches."""
        assert self._wake is not None
        while True:
            self._wake.clear()
            self._expire()
            group, priority = self._next()
            if not group:
                await self._wake.wait()
                continue
            prompt = self._prompt(group)
            tokens = estimate(prompt)
            wait = self.scheduler.wait(tokens, priority)
            if wait == math.inf:
                if priority == BACKGROUND and not self.scheduler.spent:
                    why = "today's share of requests for background questions is used up"
                else:
                    why = "the judge's requests for today are used up"
                for item in group:
                    self._drop(item, why)
                continue
            if priority == BACKGROUND and self._busy >= self.running:
                wait = math.inf  # until a request on its way comes back
            if wait > 0:
                wait = min(wait, max(0.0, self._next_expiry() - self.timer()))
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(None if wait == math.inf else wait):
                        await self._wake.wait()
                continue
            self._take(group, priority)
            grant = self.scheduler.take(tokens)
            task = asyncio.get_running_loop().create_task(
                self._send(group, prompt, grant, priority)
            )
            self._sending.add(task)
            task.add_done_callback(self._sending.discard)

    def _next(self) -> tuple[list[_Item], str]:
        """What goes next: the oldest exit question alone, or else the oldest background
        questions, as many as fit in one request."""
        if self._exits:
            return [self._exits[0]], EXIT
        if not self._background:
            return [], BACKGROUND
        group = [self._background[0]]
        tokens = group[0].tokens
        for item in itertools.islice(self._background, 1, None):
            if len(group) >= self.batch or tokens + item.tokens > BATCH_TOKENS:
                break
            group.append(item)
            tokens += item.tokens
        return group, BACKGROUND

    def _take(self, group: list[_Item], priority: str) -> None:
        queue = self._exits if priority == EXIT else self._background
        for _ in group:
            queue.popleft()
        if priority == BACKGROUND:
            self._busy += 1

    def _prompt(self, group: list[_Item]) -> Prompt:
        if group[0].kind == "call":
            assert group[0].prompt is not None
            return group[0].prompt
        return results_prompt([(item.source, item.shown) for item in group])

    async def _send(self, group: list[_Item], prompt: Prompt, grant: Grant, priority: str) -> None:
        if priority == BACKGROUND:
            deadline = self.timer() + REQUEST_SECONDS
        else:
            deadline = max(item.expires for item in group)
        try:
            reply = await self.backend.generate(prompt, deadline)
        except asyncio.CancelledError:
            for item in group:
                self._resolve(item, self._judged(item, None, "the gateway stopped", DROPPED))
            raise
        except RateLimited as exc:
            if exc.daily:
                self.scheduler.spend_day()
            else:
                self.scheduler.pause(exc.retry_after or PAUSE)
            self._fail(group, exc)
        except Refused as exc:
            self.problem = str(exc)
            self._fail(group, exc)
        except Exception as exc:  # any other model error, or a backend that broke
            self._fail(group, exc)
        else:
            self.counts["requests"] += 1
            self.counts["texts"] += len(group)
            used = reply.input_tokens + reply.output_tokens + reply.thought_tokens
            self.counts["tokens"] += used or grant.tokens
            self.scheduler.settle(grant, used or grant.tokens)
            if len(group) == 1:
                verdicts = [parse(reply.text)]
                how = ASKED
            else:
                verdicts = parse_batch(reply.text, len(group))
                how = BATCHED
            for item, verdict in zip(group, verdicts, strict=True):
                if verdict is None:
                    judged = self._judged(item, None, "the model's answer held no verdict", how)
                else:
                    judged = self._judged(item, verdict.label, verdict.reason, how)
                    self._remember(item.key, judged)
                self._resolve(item, judged)
        finally:
            if priority == BACKGROUND:
                self._busy -= 1
            if self._wake is not None:
                self._wake.set()

    def _fail(self, group: list[_Item], exc: BaseException) -> None:
        detail = str(exc) if isinstance(exc, ModelError) else type(exc).__name__
        why = f"the request failed: {detail}"[:240]
        for item in group:
            self._resolve(item, self._judged(item, None, why, FAILED))

    def _judged(self, item: _Item, verdict: str | None, reason: str, how: str) -> Judged:
        return Judged(verdict, reason, how, self.timer() - item.asked)

    # Keeping track

    def _expire(self) -> None:
        now = self.timer()
        for queue in (self._exits, self._background):
            for item in [item for item in queue if item.expires <= now]:
                queue.remove(item)
                if item.kind == "call":
                    self._drop(item, "the call stopped waiting before its turn came")
                else:
                    self._drop(item, f"it waited {self.max_wait:g} seconds for its turn")

    def _next_expiry(self) -> float:
        times = [item.expires for item in itertools.chain(self._exits, self._background)]
        return min(times, default=math.inf)

    def _drop(self, item: _Item, why: str) -> None:
        for queue in (self._exits, self._background):
            if item in queue:
                queue.remove(item)
        self._resolve(item, self._judged(item, None, why, DROPPED))

    def _resolve(self, item: _Item, judged: Judged) -> None:
        if self._waiting.get(item.key) is item:
            del self._waiting[item.key]
        if not item.future.done():
            self.counts[judged.how] += 1
            item.future.set_result(judged)

    def _remembered(self, key: str) -> Judged | None:
        found = self._answers.get(key)
        if found is None:
            return None
        self._answers.move_to_end(key)
        self.counts[CACHED] += 1
        return replace(found, how=CACHED, seconds=0.0)

    def _remember(self, key: str, judged: Judged) -> None:
        self._answers[key] = judged
        self._answers.move_to_end(key)
        while len(self._answers) > self.cache_size:
            self._answers.popitem(last=False)


def _done(loop: asyncio.AbstractEventLoop, judged: Judged) -> asyncio.Future[Judged]:
    future: asyncio.Future[Judged] = loop.create_future()
    future.set_result(judged)
    return future
