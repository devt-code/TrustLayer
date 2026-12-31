"""The judge's rate limits: how many requests and tokens may go to the model, and when.

The Gemini API's free tier limits each project to so many requests a minute (RPM), input
tokens a minute (TPM) and requests a day (RPD), and a day ends at midnight Pacific time.
The scheduler counts what has gone out and says how long a new request must wait.

A minute is any 60 seconds, not a fixed slot on the clock, so no minute ever holds more
than the limit, however the API counts. A token bucket that refills as it goes can't
promise that: a full bucket plus what refills within a minute is more than the limit.

Two kinds of request share the limits:
- an exit request, a question a call is waiting on, may use all of them;
- a background request may use only part. RESERVE of each limit is kept for exits, so a
  burst of background questions can't make a data-sending call wait for the rate limit as
  well as for the model.

A request counts at an estimate when it goes (four characters a token) and at the input
tokens the API reports once it's back. What the model writes doesn't count. A 429 that
asks for a pause pauses every request; one for the daily quota stops them until the day
ends. A request that needed several attempts counts once for each, since the API may count
them all.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from trustlayer.judge.client import Prompt

MINUTE = 60.0
RESERVE = 0.2  # of each limit, kept for exit requests
EXIT = "exit"
BACKGROUND = "background"
PRIORITIES = (EXIT, BACKGROUND)


@dataclass(frozen=True, slots=True)
class Limits:
    """A project's limits: requests a minute, input tokens a minute and requests a day.
    The defaults are Gemma 4's on the free tier, as Google AI Studio showed them on
    2026-12-30 (30, 16,000 and 14,400), less a little: a request can take longer to reach
    Google than the one before it, so Google's minute can hold one more than ours. A
    project can have others: https://aistudio.google.com/rate-limit shows them."""

    rpm: int = 28
    tpm: int = 15_000
    rpd: int = 14_000

    def __post_init__(self) -> None:
        for name in ("rpm", "tpm", "rpd"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a whole number above zero")


DEFAULT_LIMITS = Limits()


def estimate(prompt: Prompt) -> int:
    """The input tokens of a request, roughly: four characters a token."""
    return (len(prompt.system) + len(prompt.user)) // 4


@dataclass(slots=True)
class Grant:
    """A request the scheduler let through: when it went, and its input tokens so far."""

    at: float
    tokens: int


class Scheduler:
    """Counts requests and tokens against the limits.

    `clock` is the wall clock, which says when the day ends; `timer` measures the minutes
    and pauses, and must not jump.
    """

    def __init__(
        self,
        limits: Limits = DEFAULT_LIMITS,
        *,
        clock: Callable[[], float] = time.time,
        timer: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limits = limits
        self.clock = clock
        self.timer = timer
        self._recent: deque[Grant] = deque()  # the requests of the last minute, oldest first
        self._today = 0
        self._day_ends = next_reset(clock())
        self._paused_until = -math.inf
        self.spent = False  # the API said the day's quota is used up

    @property
    def today(self) -> int:
        """Requests sent since the day began."""
        self._roll()
        return self._today

    @property
    def day_ends(self) -> float:
        """When the day's count starts over: the next midnight in Pacific time."""
        self._roll()
        return self._day_ends

    def exhausted(self, priority: str = EXIT) -> bool:
        """Whether the day's requests are used up for a request of `priority`: all of
        them for an exit request, the share background requests may use for one of those.
        The API saying the daily quota is used up counts for both."""
        if priority not in PRIORITIES:
            raise ValueError(f"priority must be one of {', '.join(PRIORITIES)}")
        self._roll()
        return self.spent or self._today >= _share(self.limits.rpd, priority == BACKGROUND)

    def wait(self, tokens: int, priority: str = EXIT) -> float:
        """Seconds before a request of about `tokens` input tokens may go: 0 means now, and
        infinity means not before the day ends."""
        if self.exhausted(priority):
            return math.inf
        return self._minute(1, tokens, priority == BACKGROUND)

    def room(self, requests: int, tokens: int) -> float:
        """Seconds until the minute has room for that many more requests, of `tokens` input
        tokens in all, without what's kept for exits: 0 when it has. Whoever starts several
        requests in a row asks this first, since the later ones would wait."""
        self._roll()
        return self._minute(requests, tokens, background=True)

    def _minute(self, requests: int, tokens: int, background: bool) -> float:
        """Seconds until `requests` more requests, of `tokens` in all, fit in the minute."""
        now = self.timer()
        waits = [self._paused_until - now]
        over = len(self._recent) + requests - _share(self.limits.rpm, background)
        if self._recent and over > 0:
            # The request that has to leave the minute before these may go.
            waits.append(self._recent[min(over, len(self._recent)) - 1].at + MINUTE - now)
        budget = _share(self.limits.tpm, background)
        remaining = sum(grant.tokens for grant in self._recent)
        if self._recent and remaining + tokens > budget:
            # Wait until enough of the oldest requests leave the minute. A request bigger
            # than the whole budget goes alone, once the minute is empty.
            for grant in self._recent:
                remaining -= grant.tokens
                if remaining + tokens <= budget or remaining <= 0:
                    waits.append(grant.at + MINUTE - now)
                    break
        return max(0.0, *waits)

    def take(self, tokens: int) -> Grant:
        """Count a request that goes now."""
        self._roll()
        grant = Grant(self.timer(), tokens)
        self._recent.append(grant)
        self._today += 1
        return grant

    def settle(self, grant: Grant, tokens: int) -> None:
        """Count a request at the input tokens the API reported for it."""
        grant.tokens = tokens

    def retried(self, attempts: int) -> None:
        """Count the attempts a request needed after its first."""
        for _ in range(attempts):
            self.take(0)

    def pause(self, seconds: float) -> None:
        """Send nothing for `seconds`, as a 429 asked."""
        self._paused_until = max(self._paused_until, self.timer() + seconds)

    def spend_day(self) -> None:
        """Send nothing more until the day ends: the API said the daily quota is used up."""
        self.spent = True

    def _roll(self) -> None:
        now = self.timer()
        while self._recent and self._recent[0].at <= now - MINUTE:
            self._recent.popleft()
        if self.clock() >= self._day_ends:
            self._today = 0
            self.spent = False
            self._day_ends = next_reset(self.clock())


def _share(limit: int, background: bool) -> int:
    """How much of a limit a request may use: all of it for an exit request, all but the
    reserve for a background one."""
    return limit - int(limit * RESERVE) if background else limit


def next_reset(now: float) -> float:
    """The next midnight in Pacific time, as a Unix time: when a daily quota starts over."""
    utc = datetime.fromtimestamp(now, UTC)
    local = (utc + _pacific_offset(utc)).replace(tzinfo=None)
    midnight = datetime.combine(local.date() + timedelta(days=1), datetime.min.time())
    guess = (midnight - _pacific_offset(utc)).replace(tzinfo=UTC)
    # The clocks change at 2 am, never at midnight: the offset just before the guess holds.
    exact = midnight - _pacific_offset(guess - timedelta(seconds=1))
    return exact.replace(tzinfo=UTC).timestamp()


def _pacific_offset(utc: datetime) -> timedelta:
    """Pacific time's offset from UTC at a moment. Daylight time runs from 2 am on the
    second Sunday in March to 2 am on the first Sunday in November, as in the US since 2007."""
    starts = _sunday(utc.year, 3, 2) + timedelta(hours=10)  # 2 am PST is 10:00 UTC
    ends = _sunday(utc.year, 11, 1) + timedelta(hours=9)  # 2 am PDT is 09:00 UTC
    return timedelta(hours=-7) if starts <= utc < ends else timedelta(hours=-8)


def _sunday(year: int, month: int, nth: int) -> datetime:
    """The nth Sunday of a month, at midnight UTC."""
    first = datetime(year, month, 1, tzinfo=UTC)
    return first + timedelta(days=(6 - first.weekday()) % 7 + 7 * (nth - 1))
