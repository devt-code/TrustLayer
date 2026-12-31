"""The judge's rate limits: requests and tokens in any minute, requests in a Pacific day,
and the share of each kept for questions a call waits on."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest

from trustlayer.judge.client import Prompt
from trustlayer.judge.scheduler import (
    BACKGROUND,
    DEFAULT_LIMITS,
    EXIT,
    Limits,
    Scheduler,
    estimate,
    next_reset,
)


class Clock:
    """One fake clock for both the wall time and the timer."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def at(*parts: int) -> float:
    return datetime(*parts, tzinfo=UTC).timestamp()


def scheduler(limits: Limits, now: float = at(2026, 12, 22, 15, 0)) -> tuple[Scheduler, Clock]:
    clock = Clock(now)
    return Scheduler(limits, clock=clock, timer=clock), clock


def test_limits_must_be_whole_numbers_above_zero() -> None:
    for bad in ({"rpm": 0}, {"tpm": -1}, {"rpd": 1.5}, {"rpm": True}):
        with pytest.raises(ValueError):
            Limits(**bad)  # type: ignore[arg-type]


def test_the_defaults_stay_under_what_the_free_tier_gives_gemma_4() -> None:
    """As Google AI Studio showed them on 2026-12-30."""
    assert DEFAULT_LIMITS.rpm < 30
    assert DEFAULT_LIMITS.tpm < 16_000
    assert DEFAULT_LIMITS.rpd < 14_400


def test_estimate_counts_four_characters_a_token_and_not_the_answer() -> None:
    assert estimate(Prompt(system="s" * 40, user="u" * 60, max_tokens=64)) == 25


def test_no_minute_holds_more_requests_than_the_limit() -> None:
    clock_scheduler, clock = scheduler(Limits(rpm=3, tpm=100_000, rpd=100))
    for second in range(3):
        clock.now += 1 if second else 0
        assert clock_scheduler.wait(10) == 0
        clock_scheduler.take(10)
    # The first request left at the start; the fourth may go once it's a minute old.
    assert clock_scheduler.wait(10) == pytest.approx(58.0)
    clock.now += 58
    assert clock_scheduler.wait(10) == 0


def test_tokens_in_a_minute_wait_for_room_and_a_big_request_goes_alone() -> None:
    limits, clock = scheduler(Limits(rpm=100, tpm=1_000, rpd=100))
    limits.take(600)
    assert limits.wait(600) == pytest.approx(60.0)
    assert limits.wait(400) == 0
    clock.now += 60
    assert limits.wait(1_500) == 0, "an empty minute lets one oversized request through"
    limits.take(1_500)
    assert limits.wait(10) == pytest.approx(60.0)


def test_background_requests_leave_a_share_of_each_limit_for_exits() -> None:
    limits, _ = scheduler(Limits(rpm=10, tpm=100_000, rpd=100))
    for _ in range(8):
        assert limits.wait(10, BACKGROUND) == 0
        limits.take(10)
    assert limits.wait(10, BACKGROUND) > 0, "two of the ten are kept for exits"
    assert limits.wait(10, EXIT) == 0
    limits.take(10)
    limits.take(10)
    assert limits.wait(10, EXIT) > 0


def test_every_attempt_a_request_needed_counts_against_the_limits() -> None:
    limits, _ = scheduler(Limits(rpm=4, tpm=1_000, rpd=100))
    limits.settle(limits.take(200), 150)
    limits.retried(3)
    assert limits.today == 4 and limits.wait(10) == pytest.approx(60.0)


def test_room_is_for_several_requests_in_a_row_and_leaves_the_exits_share() -> None:
    minute, clock = scheduler(Limits(rpm=10, tpm=1_000, rpd=100))  # 8 and 800 for these
    assert minute.room(8, 800) == 0, "an empty minute"
    for _ in range(6):
        minute.take(50)
        clock.now += 1
    assert minute.room(2, 500) == 0
    assert minute.room(3, 500) == pytest.approx(54.0), "once the first of the six is a minute old"
    assert minute.room(4, 500) == pytest.approx(55.0), "once two of them are"
    assert minute.room(2, 600) == pytest.approx(55.0), "tokens can be what's short"
    assert minute.room(50, 500) == pytest.approx(59.0), "never more than the whole minute"
    minute.pause(120)
    assert minute.room(1, 10) == pytest.approx(120.0), "a pause the API asked for counts"


def test_room_is_about_the_minute_and_not_the_day() -> None:
    minute, clock = scheduler(Limits(rpm=100, tpm=100_000, rpd=5))
    for _ in range(4):
        minute.take(10)
    assert minute.wait(10, BACKGROUND) == math.inf
    assert minute.room(1, 10) == 0


def test_settling_counts_what_the_api_reported() -> None:
    limits, _ = scheduler(Limits(rpm=100, tpm=1_000, rpd=100))
    grant = limits.take(900)
    assert limits.wait(200) > 0
    limits.settle(grant, 300)
    assert limits.wait(200) == 0


def test_the_day_ends_at_midnight_pacific_and_background_stops_short_of_it() -> None:
    now = at(2026, 12, 22, 15, 0)  # 7 am in Los Angeles
    limits, clock = scheduler(Limits(rpm=100, tpm=100_000, rpd=5), now)
    for _ in range(4):
        limits.take(10)
    assert limits.wait(10, BACKGROUND) == math.inf, "one of the five is kept for exits"
    assert limits.wait(10, EXIT) == 0
    limits.take(10)
    assert limits.wait(10, EXIT) == math.inf
    assert limits.today == 5
    assert limits.day_ends == at(2026, 12, 23, 8, 0)
    clock.now = at(2026, 12, 23, 8, 0)
    assert limits.wait(10, EXIT) == 0
    assert limits.today == 0


def test_a_pause_and_a_spent_day_hold_every_request() -> None:
    limits, clock = scheduler(Limits())
    limits.pause(12)
    assert limits.wait(10) == pytest.approx(12.0)
    clock.now += 12
    assert limits.wait(10) == 0
    limits.spend_day()
    assert limits.wait(10) == math.inf
    clock.now = limits.day_ends
    assert limits.wait(10) == 0 and not limits.spent


def test_priorities_are_named() -> None:
    limits, _ = scheduler(Limits())
    with pytest.raises(ValueError):
        limits.wait(10, "urgent")


@pytest.mark.parametrize(
    ("now", "reset"),
    [
        (at(2026, 12, 22, 15, 0), at(2026, 12, 23, 8, 0)),  # winter: midnight is 08:00 UTC
        (at(2026, 7, 4, 12, 0), at(2026, 7, 5, 7, 0)),  # summer: 07:00 UTC
        (at(2026, 12, 23, 7, 59), at(2026, 12, 23, 8, 0)),  # a minute before it
        (at(2026, 12, 23, 8, 0), at(2026, 12, 24, 8, 0)),  # at midnight: the next one
        (at(2026, 3, 8, 9, 0), at(2026, 3, 9, 7, 0)),  # 1 am on the day the clocks go forward
        (at(2026, 11, 1, 8, 30), at(2026, 11, 2, 8, 0)),  # 1:30 am on the day they go back
    ],
)
def test_the_next_reset_is_midnight_in_los_angeles(now: float, reset: float) -> None:
    assert next_reset(now) == reset


def test_exhausted_says_when_the_day_s_requests_are_used_up_for_each_priority() -> None:
    scheduler = Scheduler(Limits(rpm=100, tpm=100_000, rpd=5))
    for _ in range(4):
        scheduler.take(10)
    assert scheduler.exhausted(BACKGROUND) and not scheduler.exhausted(EXIT)
    scheduler.take(10)
    assert scheduler.exhausted(EXIT)
    fresh = Scheduler(Limits())
    fresh.spend_day()
    assert fresh.exhausted(EXIT) and fresh.exhausted(BACKGROUND)
    with pytest.raises(ValueError):
        fresh.exhausted("soon")
