"""Limits that keep the free demo service up: for each visitor, for everyone, and per day.

The service has a tenth of a CPU, 512 MB of memory and 5 GB of traffic a month, and anyone
can send it anything. Each of those can run out, so each has a limit:

- Requests: a `Limiter` gives each visitor a bucket that refills over time, and everyone
  together another. The gate (`trustlayer.api.middleware`) counts every request with one;
  runs, new links and connector calls have tighter ones of their own.
- Requests at once: `AtOnce` counts the ones being answered now.
- The processor: a `Bill` keeps the processor time each visitor's work took lately. Work
  that's slow for its size is paid for by whoever sent it, so a slow input that nobody
  thought of costs its sender their turn, and not everyone else theirs. It also decides
  whose work goes first (`trustlayer.api.workers`).
- Traffic: a `DailyBudget` of bytes sent. Going over Render's 5 GB without a card on file
  suspends the service until the next month. Past the day's budget, everything but the
  health check gets a 503 until the next UTC day, and the recorded replays on the site
  keep working. One visitor can use a tenth of it, and one link a fiftieth.

Who a visitor is (`visitor`): on Render, Cloudflare stands in front of the service and sets
`CF-Connecting-IP` to the address it saw. Anywhere else that header is only what a client
wrote, so the peer's address counts instead. X-Forwarded-For never counts, because it can
be forged. An IPv6 visitor is their /64, since one connection gets that many addresses. A
call to the connector counts for its link: claude.ai sends every user's calls from
Anthropic's shared addresses.

Limits per visitor are a courtesy, not a wall: anyone can change address. The limits for
everyone and the byte budget are what keep the service up. Everything lives in memory and
starts over when the service restarts.
"""

from __future__ import annotations

import ipaddress
import math
import re
import time
from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from starlette.datastructures import Headers
from starlette.types import Scope

from trustlayer.api.links import Links

DAY = 86_400
MAX_KEYS = 10_000  # visitors a limit remembers; past that, the one seen longest ago goes
VISITOR_SHARE = 1 / 10  # of the day's traffic, for one visitor: hundreds of runs
LINK_SHARE = 1 / 50  # and for one link's connector: hundreds of ordinary calls
CONNECTOR = re.compile(r"/c/([a-z2-7]+)/mcp")  # the connector's address, under a link
LINK_KEY = "link:"  # how a link's key starts, among visitors' addresses


@dataclass(slots=True)
class Bucket:
    """Up to `capacity` tokens, refilled at `per_second`. Each request or run takes one."""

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
    everyone: bool = False  # refused because everyone's bucket is empty, not the visitor's


class Limiter:
    """A bucket for each visitor, and one for everyone."""

    def __init__(
        self,
        capacity: int,
        per_second: float,
        *,
        everyone: tuple[int, float],
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = MAX_KEYS,
    ) -> None:
        self.capacity = capacity
        self.per_second = per_second
        self.clock = clock
        self.max_keys = max_keys
        self._buckets: OrderedDict[str, Bucket] = OrderedDict()  # last seen last
        size, rate = everyone
        self._everyone = Bucket(size, rate, size, clock())

    def take(self, key: str) -> Verdict:
        now = self.clock()
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._buckets[key] = Bucket(self.capacity, self.per_second, self.capacity, now)
            if len(self._buckets) > self.max_keys:
                self._buckets.popitem(last=False)
        else:
            self._buckets.move_to_end(key)
        if not bucket.take(now):
            return Verdict(False, self.capacity, 0, bucket.retry_after())
        if not self._everyone.take(now):
            bucket.tokens += 1  # this visitor's request didn't happen: give the token back
            wait = self._everyone.retry_after()
            return Verdict(False, self.capacity, int(bucket.tokens), wait, everyone=True)
        return Verdict(True, self.capacity, int(bucket.tokens), 0)

    def __len__(self) -> int:
        return len(self._buckets)


class Bill:
    """The processor time each visitor's work took lately, in seconds. Time pays it back at
    `per_second`. A visitor who owes more than `allowance` waits until they don't."""

    def __init__(
        self,
        allowance: float,
        per_second: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = MAX_KEYS,
    ) -> None:
        self.allowance = allowance
        self.per_second = per_second
        self.clock = clock
        self.max_keys = max_keys
        self._owed: OrderedDict[str, tuple[float, float]] = OrderedDict()  # what, as of when

    def add(self, key: str, seconds: float) -> None:
        self._owed[key] = (self.owes(key) + seconds, self.clock())
        self._owed.move_to_end(key)
        if len(self._owed) > self.max_keys:
            self._owed.popitem(last=False)

    def owes(self, key: str) -> float:
        owed, stamp = self._owed.get(key, (0.0, 0.0))
        return max(0.0, owed - (self.clock() - stamp) * self.per_second)

    def wait(self, key: str) -> int:
        """Whole seconds until this visitor may go on; 0 when they may now."""
        over = self.owes(key) - self.allowance
        return max(1, math.ceil(over / self.per_second)) if over > 0 else 0


class AtOnce:
    """How many requests are being answered now: for each visitor, and for everyone."""

    def __init__(self, each: int, everyone: int) -> None:
        self.each = each
        self.everyone = everyone
        self.total = 0
        self._now: Counter[str] = Counter()

    def full(self, key: str) -> str:
        """Which limit one more request from this visitor would pass: "everyone", "visitor",
        or "" when there's room."""
        if self.total >= self.everyone:
            return "everyone"
        return "visitor" if self._now[key] >= self.each else ""

    def enter(self, key: str) -> None:
        self.total += 1
        self._now[key] += 1

    def leave(self, key: str) -> None:
        self.total -= 1
        self._now[key] -= 1
        if self._now[key] <= 0:
            del self._now[key]


class DailyBudget:
    """Bytes sent today, against a limit: by everyone, and by each visitor and link. A new
    UTC day starts from zero."""

    def __init__(
        self, limit: int, clock: Callable[[], float] = time.time, max_keys: int = MAX_KEYS
    ) -> None:
        self.limit = limit
        self.clock = clock
        self.max_keys = max_keys
        self._day = self._today()
        self.used = 0
        self._by: dict[str, int] = {}

    def spend(self, size: int, key: str = "") -> None:
        self._roll()
        self.used += size
        if key:
            key = self._known(key)
            self._by[key] = self._by.get(key, 0) + size

    def exhausted(self) -> bool:
        self._roll()
        return self.used >= self.limit

    def share_used(self, key: str) -> bool:
        """Whether this visitor or link has used all of its own share of the day."""
        self._roll()
        share = LINK_SHARE if key.startswith(LINK_KEY) else VISITOR_SHARE
        return self._by.get(self._known(key), 0) >= self.limit * share

    def seconds_left_today(self) -> int:
        return int((self._day + 1) * DAY - self.clock())

    def snapshot(self) -> dict[str, int]:
        self._roll()
        return {"used": self.used, "limit": self.limit}

    def _known(self, key: str) -> str:
        """The key itself, or, on a day with more visitors than it counts apart, one that
        the late ones share."""
        return key if key in self._by or len(self._by) < self.max_keys else "(others)"

    def _today(self) -> int:
        return int(self.clock() // DAY)

    def _roll(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self.used = today, 0
            self._by.clear()


def visitor(scope: Scope, links: Links, behind_cloudflare: bool) -> str:
    """Whose request this is, for the limits: the link it came through for a call to the
    connector, otherwise the address it came from."""
    if scope.get("method") == "POST":
        found = CONNECTOR.fullmatch(scope.get("path", ""))
        link = links.check(found.group(1)) if found else None
        if link is not None:
            return f"{LINK_KEY}{link.id}"
    claimed = cloudflare_address(scope) if behind_cloudflare else ""
    client = scope.get("client")
    return _network(claimed or (client[0] if client else "unknown"))


def cloudflare_address(scope: Scope) -> str:
    """The visitor's address as Cloudflare wrote it, or "" when the request didn't come
    through Cloudflare, as Render's own health checks don't."""
    return Headers(scope=scope).get("cf-connecting-ip", "").strip()[:64]


def _network(address: str) -> str:
    """An address as the limits count it: an IPv6 one by its /64."""
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:  # not an address, as in a test: as it is
        return address
    if isinstance(parsed, ipaddress.IPv6Address):
        if parsed.ipv4_mapped is not None:
            return str(parsed.ipv4_mapped)
        return str(ipaddress.ip_network((parsed.packed, 64), strict=False))
    return str(parsed)
