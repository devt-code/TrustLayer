"""Limits that keep the free demo service up: for each visitor, for everyone, and per day.

The service has a tenth of a CPU, 512 MB of memory and 5 GB of traffic a month, and anyone
can send it anything. Each of those can run out, so each has a limit:

- Requests: a `Limiter` gives each visitor a bucket that refills over time, and everyone
  together another. The gate (`trustlayer.api.middleware`) counts every request with one;
  runs, new links and connector calls have tighter ones of their own.
- Requests at once: `AtOnce` counts the ones arriving, and the ones being answered now.
- The processor: a `Bill` keeps the processor time each visitor's work took lately. Work
  that's slow for its size is paid for by whoever sent it, so a slow input that nobody
  thought of costs its sender their turn, and not everyone else theirs. It also decides
  whose work goes first (`trustlayer.api.workers`).
- Traffic: a `DailyBudget` of bytes sent. Going over Render's 5 GB without a card on file
  suspends the service until the next month. Past the day's budget, everything gets a 503
  until the next UTC day, and the recorded replays on the site keep working. One visitor
  can use a tenth of it. Refusals have a budget of their own, a tenth of the size: past
  it, or past a visitor's tenth of it, the service hangs up instead of saying why. So a
  flood of requests can't spend what the answers need, and the two together stay under
  Render's 5 GB whatever anyone sends.
- Gemma: Google's free tier answers so many requests a day, for everyone together. They
  have a `DailyBudget` too, whose day ends when Google's does, at midnight Pacific time,
  and what a visitor's runs and links ask counts for that visitor (`VisitorShare`). Once
  they've had a tenth of the day, Gemma is off for them, and the other layers decide.

A limit for everyone is itself a way to shut everyone out: a few visitors who each take
all they may would use it up. So the last quarter of each (KEPT) is for visitors whose
network has used little of it lately, and a flood has to come from dozens of networks at
once before it keeps anyone else out.

Who a visitor is (`visitor`): on Render, Cloudflare stands in front of the service and sets
`CF-Connecting-IP` to the address it saw. Anywhere else that header is only what a client
wrote, so the peer's address counts instead. X-Forwarded-For never counts, because it can
be forged. An IPv6 visitor is their /64, since one connection gets that many addresses. A
call to the connector counts for the visitor who made its link: claude.ai sends every
user's calls from Anthropic's shared addresses. The limits know visitors by a keyed hash,
never by their address, and a link's id ends with its maker's (`trustlayer.api.links`).

A visitor's network is wider: their /24, or an IPv6 one's /48, as many as one customer
often gets. Counting the reserve by network is what makes 65,536 addresses in one /48 no
better than one.

Limits per visitor are a courtesy, not a wall: anyone can change address, and enough
networks together can still use up what's shared. The limits for everyone and the byte
budgets are what keep the service up. Everything lives in memory and starts over when the
service restarts.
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

from trustlayer.api.links import MARK, Links

DAY = 86_400
MAX_KEYS = 10_000  # visitors a limit remembers; past that, the one seen longest ago goes
KEPT = 1 / 4  # of whatever everyone shares, for networks that have used little of it
CROWD = 40  # networks it takes, at once, to keep out someone who asks now and then
VISITOR_SHARE = 1 / 10  # of the day's traffic, for one visitor: hundreds of runs
LITTLE_SHARE = 1 / 100  # what a network may have used to get at the day's last quarter
CONNECTOR = re.compile(r"/c/([a-z2-7]+)/mcp")  # the connector's address, under a link


@dataclass(slots=True)
class Bucket:
    """Up to `capacity` tokens, refilled at `per_second`. Each request or run takes one."""

    capacity: float
    per_second: float
    tokens: float
    stamp: float

    def take(self, now: float, keep: float = 0.0) -> bool:
        """A token, unless that would leave fewer than `keep`."""
        self.tokens = min(self.capacity, self.tokens + (now - self.stamp) * self.per_second)
        self.stamp = now
        if self.tokens < 1 + keep:
            return False
        self.tokens -= 1
        return True

    def retry_after(self) -> int:
        """Whole seconds until the next token."""
        return max(1, math.ceil((1 - self.tokens) / self.per_second))


class _Buckets:
    """A bucket for each key. Past `most` of them, the one seen longest ago makes way."""

    def __init__(self, capacity: float, per_second: float, most: int) -> None:
        self.capacity = capacity
        self.per_second = per_second
        self.most = most
        self._found: OrderedDict[str, Bucket] = OrderedDict()  # last seen last

    def of(self, key: str, now: float) -> Bucket:
        bucket = self._found.get(key)
        if bucket is None:
            bucket = self._found[key] = Bucket(self.capacity, self.per_second, self.capacity, now)
            if len(self._found) > self.most:
                self._found.popitem(last=False)
        else:
            self._found.move_to_end(key)
        return bucket

    def __len__(self) -> int:
        return len(self._found)


@dataclass(frozen=True, slots=True)
class Verdict:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int  # seconds; 0 when allowed
    everyone: bool = False  # refused because everyone's bucket is low, not the visitor's


class Limiter:
    """A bucket for each visitor, and one for everyone.

    The last quarter of everyone's is for networks that have used little lately. Each network
    has a small bucket as well, a fortieth of everyone's, and only a request that finds a
    token there may dip into that quarter. However fast fewer than 40 networks ask, that
    leaves some for a visitor who asks now and then."""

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
        self.clock = clock
        self._visitors = _Buckets(capacity, per_second, max_keys)
        size, rate = everyone
        self._networks = _Buckets(max(1.0, size / CROWD), rate / CROWD, max_keys)
        self._everyone = Bucket(size, rate, size, clock())
        self._kept = size * KEPT

    def take(self, key: str) -> Verdict:
        now = self.clock()
        mine = self._visitors.of(key, now)
        if not mine.take(now):
            return Verdict(False, self.capacity, 0, mine.retry_after())
        little = self._networks.of(network(key), now)
        light = little.take(now)
        if not self._everyone.take(now, keep=0.0 if light else self._kept):
            # Once their network has a token again, they can have one of the last quarter.
            wait = (self._everyone if light else little).retry_after()
            mine.tokens += 1  # this request didn't happen: give the tokens back
            little.tokens += light
            return Verdict(False, self.capacity, int(mine.tokens), wait, everyone=True)
        return Verdict(True, self.capacity, int(mine.tokens), 0)

    def __len__(self) -> int:
        return len(self._visitors)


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
    """How many requests are in one state now, arriving or being answered: each visitor's,
    and everyone's. The last quarter of everyone's places is for networks with none."""

    def __init__(self, each: int, everyone: int) -> None:
        self.each = each
        self.everyone = everyone
        self.total = 0
        self._visitors: Counter[str] = Counter()
        self._networks: Counter[str] = Counter()

    def full(self, key: str) -> str:
        """Which limit one more request from this visitor would pass: "everyone", "visitor",
        or "" when there's room."""
        kept = int(self.everyone * KEPT) if self._networks[network(key)] else 0
        if self.total >= self.everyone - kept:
            return "everyone"
        return "visitor" if self._visitors[key] >= self.each else ""

    def enter(self, key: str) -> None:
        self.total += 1
        self._visitors[key] += 1
        self._networks[network(key)] += 1

    def leave(self, key: str) -> None:
        self.total -= 1
        for counts, name in ((self._visitors, key), (self._networks, network(key))):
            counts[name] -= 1
            if counts[name] <= 0:
                del counts[name]


def utc_midnight(now: float) -> float:
    """When the UTC day that `now` is in ends."""
    return (now // DAY + 1) * DAY


class DailyBudget:
    """What was spent today, against a limit: by everyone, by each visitor, and by each
    network. It counts bytes sent, or requests to Gemma. A new day starts from zero, and
    `ends` says when the day of a moment ends: the UTC day, unless it's given."""

    def __init__(
        self,
        limit: int,
        clock: Callable[[], float] = time.time,
        max_keys: int = MAX_KEYS,
        ends: Callable[[float], float] = utc_midnight,
    ) -> None:
        self.limit = limit
        self.clock = clock
        self.max_keys = max_keys
        self.ends = ends
        self._day_ends = ends(clock())
        self.used = 0
        self._visitors: OrderedDict[str, int] = OrderedDict()  # last seen last
        self._networks: OrderedDict[str, int] = OrderedDict()

    def spend(self, size: int, key: str = "") -> None:
        self._roll()
        self.used += size
        if key:
            for counts, name in ((self._visitors, key), (self._networks, network(key))):
                counts[name] = counts.get(name, 0) + size
                counts.move_to_end(name)
                if len(counts) > self.max_keys:
                    counts.popitem(last=False)

    def exhausted(self) -> bool:
        self._roll()
        return self.used >= self.limit

    def share_used(self, key: str) -> bool:
        """Whether this visitor gets nothing more of the day: they've used a tenth of it, or
        its last quarter has begun and their network has already used a hundredth."""
        self._roll()
        if self._visitors.get(key, 0) >= self.limit * VISITOR_SHARE:
            return True
        late = self.used >= self.limit * (1 - KEPT)
        return late and self._networks.get(network(key), 0) >= self.limit * LITTLE_SHARE

    def over(self, key: str) -> bool:
        """Whether this visitor gets nothing more today, for either reason."""
        return self.exhausted() or self.share_used(key)

    def seconds_left_today(self) -> int:
        return int(self._day_ends - self.clock())

    def snapshot(self) -> dict[str, int]:
        self._roll()
        return {"used": self.used, "limit": self.limit}

    def _roll(self) -> None:
        ends = self.ends(self.clock())
        if ends != self._day_ends:
            self._day_ends, self.used = ends, 0
            self._visitors.clear()
            self._networks.clear()


@dataclass(frozen=True, slots=True)
class VisitorShare:
    """A visitor's part of a day's budget, for whatever spends it on their behalf."""

    budget: DailyBudget
    key: str

    def over(self) -> bool:
        return self.budget.share_used(self.key)

    def spend(self) -> None:
        self.budget.spend(1, self.key)


def visitor(scope: Scope, links: Links, behind_cloudflare: bool) -> str:
    """Whose request this is, for the limits: whoever made the link it came through, for a
    call to the connector, otherwise the address it came from. The key is two marks, one for
    the visitor and one for their network (`trustlayer.api.links.Links.mark`)."""
    if scope.get("method") == "POST":
        found = CONNECTOR.fullmatch(scope.get("path", ""))
        link = links.check(found.group(1)) if found else None
        if link is not None:
            return link.maker
    claimed = cloudflare_address(scope) if behind_cloudflare else ""
    client = scope.get("client")
    alone, among = _networks(claimed or (client[0] if client else "unknown"))
    return links.mark(alone) + links.mark(among)


def network(key: str) -> str:
    """The network of a visitor, or of a link's maker: the last mark in either's name."""
    return key[-MARK:]


def cloudflare_address(scope: Scope) -> str:
    """The visitor's address as Cloudflare wrote it, or "" when the request didn't come
    through Cloudflare, as Render's own health checks don't."""
    return Headers(scope=scope).get("cf-connecting-ip", "").strip()[:64]


def _networks(address: str) -> tuple[str, str]:
    """An address as the limits count it: the visitor, an IPv6 one by its /64, and the
    network they're on, their /24 or /48."""
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:  # not an address, as in a test: as it is
        return address, address
    if isinstance(parsed, ipaddress.IPv6Address):
        if parsed.ipv4_mapped is None:
            return _around(parsed, 64), _around(parsed, 48)
        parsed = parsed.ipv4_mapped
    return str(parsed), _around(parsed, 24)


def _around(address: ipaddress.IPv4Address | ipaddress.IPv6Address, bits: int) -> str:
    return str(ipaddress.ip_network((address.packed, bits), strict=False))
