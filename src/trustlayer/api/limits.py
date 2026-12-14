"""Limits that keep the free demo service up: per visitor, for everyone, and per day.

- Each visitor gets a bucket of runs that refills over time, keyed by their address. On
  Render, Cloudflare stands in front of the service and sets `CF-Connecting-IP` to the
  address it saw. The address a client writes in X-Forwarded-For is never used, because
  it can be forged. In a local run there's no Cloudflare, and the peer's address is used.
- Everyone together gets a bucket too, sized to what a tenth of a CPU can run.
- Each UTC day has a budget of bytes sent. Render's free plan allows 5 GB of traffic a
  month, and going over without a card suspends the service until the next month. Past
  the budget, runs get a 503 until the next UTC day, and the recorded replays on the site
  keep working.

Limits per visitor are a courtesy, not a wall: anyone can change address. The bucket for
everyone and the byte budget are what keep the service up. Everything lives in memory and
starts over when the service restarts.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

DAY = 86_400


@dataclass(slots=True)
class Bucket:
    """Up to `capacity` tokens, refilled at `per_second`. Each run takes one."""

    capacity: float
    per_second: float
    tokens: float
    stamp: float

    def take(self, now: float) -> bool:
        self.tokens = min(self.capacity, self.tokens + (now - self.stamp) * self.per_second)
        self.stamp = now
        if self.tokens < 1:
            return False
        self.tokens -= 1
        return True

    def retry_after(self) -> int:
        """Whole seconds until the next token."""
        return max(1, math.ceil((1 - self.tokens) / self.per_second))


@dataclass(frozen=True, slots=True)
class Verdict:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int  # seconds; 0 when allowed


class Limiter:
    """A bucket per key, and one for everyone. A key whose bucket has filled up again is
    forgotten once there are too many keys, so memory stays bounded."""

    def __init__(
        self,
        capacity: int,
        per_second: float,
        *,
        everyone: tuple[int, float],
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 10_000,
    ) -> None:
        self.capacity = capacity
        self.per_second = per_second
        self.clock = clock
        self.max_keys = max_keys
        self._buckets: dict[str, Bucket] = {}
        size, rate = everyone
        self._everyone = Bucket(size, rate, size, clock())

    def take(self, key: str) -> Verdict:
        now = self.clock()
        bucket = self._buckets.get(key)
        if bucket is None:
            if len(self._buckets) >= self.max_keys:
                self._forget_full(now)
            bucket = self._buckets[key] = Bucket(self.capacity, self.per_second, self.capacity, now)
        if not bucket.take(now):
            return Verdict(False, self.capacity, 0, bucket.retry_after())
        if not self._everyone.take(now):
            bucket.tokens += 1  # this visitor's run didn't happen: give the token back
            return Verdict(False, self.capacity, int(bucket.tokens), self._everyone.retry_after())
        return Verdict(True, self.capacity, int(bucket.tokens), 0)

    def _forget_full(self, now: float) -> None:
        for key, bucket in list(self._buckets.items()):
            if bucket.tokens + (now - bucket.stamp) * bucket.per_second >= bucket.capacity:
                del self._buckets[key]
        if len(self._buckets) >= self.max_keys:  # all busy: forget the oldest
            oldest = min(self._buckets, key=lambda k: self._buckets[k].stamp)
            del self._buckets[oldest]

    def __len__(self) -> int:
        return len(self._buckets)


class DailyBudget:
    """Bytes sent today, against a limit. A new UTC day starts from zero."""

    def __init__(self, limit: int, clock: Callable[[], float] = time.time) -> None:
        self.limit = limit
        self.clock = clock
        self._day = self._today()
        self.used = 0

    def spend(self, size: int) -> None:
        self._roll()
        self.used += size

    def exhausted(self) -> bool:
        self._roll()
        return self.used >= self.limit

    def seconds_left_today(self) -> int:
        return int((self._day + 1) * DAY - self.clock())

    def snapshot(self) -> dict[str, int]:
        self._roll()
        return {"used": self.used, "limit": self.limit}

    def _today(self) -> int:
        return int(self.clock() // DAY)

    def _roll(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self.used = today, 0


class CountBytes:
    """Counts every byte of every answer's body against the day's budget."""

    def __init__(self, app: ASGIApp, budget: DailyBudget) -> None:
        self.app = app
        self.budget = budget

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_counted(message: Message) -> None:
            if message["type"] == "http.response.body":
                self.budget.spend(len(message.get("body", b"")))
            await send(message)

        await self.app(scope, receive, send_counted)


def client_address(request: Request) -> str:
    """Who's asking, as far as the service can tell: Cloudflare's `CF-Connecting-IP` when
    Cloudflare is in front, otherwise the address of the peer."""
    found = request.headers.get("cf-connecting-ip", "").strip()
    if found:
        return found[:64]
    return request.client.host if request.client else "unknown"
