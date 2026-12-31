"""The demo's limits (`trustlayer.api.limits`): who a visitor is, and what each one gets."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from trustlayer.api.limits import (
    CROWD,
    DAY,
    AtOnce,
    Bill,
    DailyBudget,
    Limiter,
    VisitorShare,
    cloudflare_address,
    network,
    visitor,
)
from trustlayer.api.links import MARK, Links, maker_of
from trustlayer.judge.scheduler import next_reset


class Clock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


LINKS = Links(b"a secret for the tests")


def named(alone: str, among: str) -> str:
    """The key of a visitor, by the address and the network that count for them."""
    return LINKS.mark(alone) + LINKS.mark(among)


def visitors(network: str, count: int) -> list[str]:
    """The keys of several visitors on one network."""
    return [named(f"{network} {n}", network) for n in range(count)]


def request(
    headers: dict[str, str] | None = None,
    peer: str = "192.0.2.1",
    path: str = "/api/lab/run",
    method: str = "POST",
) -> dict[str, Any]:
    raw = [(name.lower().encode(), value.encode()) for name, value in (headers or {}).items()]
    return {
        "type": "http",
        "method": method,
        "path": path,
        "headers": raw,
        "client": (peer, 5000),
    }


# Who a request counts for


def test_a_visitor_is_the_address_cloudflare_saw_and_never_x_forwarded_for() -> None:
    claimed = request({"CF-Connecting-IP": "203.0.113.7", "X-Forwarded-For": "203.0.113.9"})
    seen, peer = named("203.0.113.7", "203.0.113.0/24"), named("192.0.2.1", "192.0.2.0/24")
    assert visitor(claimed, LINKS, behind_cloudflare=True) == seen
    # With no Cloudflare in front, anyone can write that header, so only the peer counts.
    assert visitor(claimed, LINKS, behind_cloudflare=False) == peer
    assert visitor(request(), LINKS, behind_cloudflare=True) == peer
    nobody = {**request(), "client": None}
    assert visitor(nobody, LINKS, behind_cloudflare=True) == named("unknown", "unknown")


def test_the_limits_know_a_visitor_by_a_mark_and_never_by_their_address() -> None:
    key = visitor(request({"CF-Connecting-IP": "203.0.113.7"}), LINKS, behind_cloudflare=True)
    assert len(key) == 2 * MARK and "203" not in bytes.fromhex(key).decode("latin-1")
    other = Links(b"another secret for the tests")
    assert visitor(request({"CF-Connecting-IP": "203.0.113.7"}), other, True) != key


def test_only_a_request_through_cloudflare_has_its_address() -> None:
    assert cloudflare_address(request()) == ""  # as Render's own health check
    assert cloudflare_address(request({"CF-Connecting-IP": " 203.0.113.7 "})) == "203.0.113.7"
    assert len(cloudflare_address(request({"CF-Connecting-IP": "9" * 5_000}))) == 64


@pytest.mark.parametrize(
    ("address", "alone", "among"),
    [
        ("2001:db8:1:2::1", "2001:db8:1:2::/64", "2001:db8:1::/48"),
        # The same connection, another one of the same customer's, and another customer's.
        ("2001:DB8:1:2:ffff:ffff:ffff:ffff", "2001:db8:1:2::/64", "2001:db8:1::/48"),
        ("2001:db8:1:3::1", "2001:db8:1:3::/64", "2001:db8:1::/48"),
        ("2001:db8:2:2::1", "2001:db8:2:2::/64", "2001:db8:2::/48"),
        ("::ffff:203.0.113.7", "203.0.113.7", "203.0.113.0/24"),  # IPv4, written as IPv6
        ("203.0.113.7", "203.0.113.7", "203.0.113.0/24"),
        ("testclient", "testclient", "testclient"),  # not an address at all: as it is
    ],
)
def test_a_visitor_is_an_address_or_a_64_on_a_wider_network(
    address: str, alone: str, among: str
) -> None:
    key = visitor(request({"CF-Connecting-IP": address}), LINKS, behind_cloudflare=True)
    assert key == named(alone, among) and network(key) == LINKS.mark(among)


def test_a_call_to_the_connector_counts_for_whoever_made_the_link() -> None:
    maker = visitor(request({"CF-Connecting-IP": "203.0.113.7"}), LINKS, behind_cloudflare=True)
    link = LINKS.issue(maker)
    assert link.maker == maker_of(link.id) == maker and network(link.id) == network(maker)
    path = f"/c/{link.token}/mcp"
    for peer in ("160.79.104.1", "160.79.104.2"):  # Anthropic's addresses, whoever's chat it is
        assert visitor(request(path=path, peer=peer), LINKS, behind_cloudflare=True) == maker
    # A browser at that address, a made-up link, or the link's page: the visitor's address.
    for other in (
        request(path=path, method="GET"),
        request(path=f"/c/{link.token[:-1]}a2/mcp"),
        request(path=f"/c/{'a' * 48}/mcp"),
        request(path=f"/api/links/{link.token}/reset"),
    ):
        peer = named("192.0.2.1", "192.0.2.0/24")
        assert visitor(other, LINKS, behind_cloudflare=True) == peer


# Requests over time


def test_a_visitor_gets_a_burst_that_refills_over_time() -> None:
    clock = Clock()
    limiter = Limiter(2, 1.0, everyone=(100, 100.0), clock=clock)
    assert [limiter.take("a").allowed for _ in range(3)] == [True, True, False]
    refused = limiter.take("a")
    assert refused.retry_after == 1 and not refused.everyone
    assert limiter.take("b").allowed  # another visitor has a bucket of their own
    clock.now += 1.0
    verdict = limiter.take("a")
    assert verdict.allowed and verdict.remaining == 0 and verdict.limit == 2


def test_everyone_together_has_a_limit_too_and_a_refused_visitor_keeps_their_turn() -> None:
    limiter = Limiter(5, 1.0, everyone=(3, 1.0), clock=Clock())
    assert [limiter.take(key).allowed for key in "abc"] == [True, True, True]
    refused = limiter.take("d")
    assert not refused.allowed and refused.everyone
    assert refused.remaining == 5  # d's own turn wasn't spent


def test_the_last_quarter_of_everyone_s_is_for_networks_that_have_used_little() -> None:
    clock = Clock()
    limiter = Limiter(200, 10.0, everyone=(400, 40.0), clock=clock)
    heavy = [visitors(f"flood {n}", 1)[0] for n in range(4)]

    def flood() -> int:
        return sum(limiter.take(key).allowed for _ in range(200) for key in heavy)

    assert flood() == 300, "a few visitors who each take all they may leave a quarter"
    refused = limiter.take(heavy[0])
    assert refused.everyone and refused.retry_after == 1
    clock.now += 0.25
    assert flood() == 10, "and nothing of it, however soon they come back"
    quiet = visitors("quiet", 1)[0]
    assert [limiter.take(quiet).allowed for _ in range(11)] == [True] * 10 + [False]
    clock.now += 2.0  # a network's part grows back at a fortieth of everyone's rate
    flood()
    assert [limiter.take(quiet).allowed for _ in range(3)] == [True, True, False]


def test_a_visitor_refused_for_everyone_s_sake_hears_when_they_can_be_sure_of_a_turn() -> None:
    clock = Clock()
    runs = Limiter(20, 0.5, everyone=(60, 5.0), clock=clock)
    heavy = [visitors(f"flood {n}", 1)[0] for n in range(12)]
    quiet = visitors("quiet", 1)[0]

    def flood() -> None:
        for _ in range(20):
            for key in heavy:
                runs.take(key)

    flood()
    assert runs.take(quiet).allowed
    refused = runs.take(quiet)
    assert refused.everyone and refused.retry_after == 4, "half a turn left, an eighth a second"
    clock.now += refused.retry_after
    flood()
    assert runs.take(quiet).allowed


def test_it_takes_a_crowd_of_networks_to_use_up_what_everyone_shares() -> None:
    # A flood asks as fast as it may for a minute, and someone quiet asks once a second.
    def answered(networks: int) -> int:
        clock = Clock()
        limiter = Limiter(240, 10.0, everyone=(600, 40.0), clock=clock)
        flood = [visitors(f"flood {n}", 1)[0] for n in range(networks)]
        quiet, got = visitors("quiet", 1)[0], 0
        for _ in range(60):
            for _ in range(12):
                for key in flood:
                    limiter.take(key)
            got += limiter.take(quiet).allowed
            clock.now += 1.0
        return got

    assert answered(5) == answered(CROWD // 2) == answered(CROWD - 5) == 60
    assert answered(CROWD * 2) < 10, "it's a wall with a height"


def test_many_addresses_on_one_network_are_no_better_than_one() -> None:
    limiter = Limiter(4, 1.0, everyone=(100, 1.0), clock=Clock())
    flood = visitors("one /48", 1_000)
    assert sum(limiter.take(key).allowed for key in flood) == 75
    assert limiter.take(visitors("somebody else", 1)[0]).allowed


def test_a_refused_request_costs_its_network_nothing_either() -> None:
    limiter = Limiter(4, 1.0, everyone=(1, 0.001), clock=Clock())
    first, second = visitors("one", 1)[0], visitors("two", 1)[0]
    assert limiter.take(first).allowed
    assert [limiter.take(second).everyone for _ in range(5)] == [True] * 5
    assert limiter._networks.of(network(second), 0.0).tokens == 1.0


def test_a_flood_of_addresses_pushes_out_whoever_was_seen_longest_ago() -> None:
    clock = Clock()
    limiter = Limiter(1, 0.001, everyone=(10_000, 100.0), clock=clock, max_keys=3)
    for key in ("a", "b", "c", "a"):  # a comes back, so b is the one seen longest ago
        limiter.take(key)
    limiter.take("d")
    assert len(limiter) == 3
    assert not limiter.take("a").allowed, "a is still known, and still has nothing left"
    assert limiter.take("b").allowed, "b was forgotten, so it starts over"
    for n in range(500):
        limiter.take(f"address {n}")
    assert len(limiter) == 3


# Processor time


def test_a_visitor_pays_for_the_work_they_send_and_time_pays_it_back() -> None:
    clock = Clock()
    bill = Bill(2.0, 0.02, clock=clock)
    assert bill.owes("a") == 0 and bill.wait("a") == 0
    bill.add("a", 1.5)
    assert bill.wait("a") == 0, "under the allowance"
    bill.add("a", 1.0)
    assert bill.wait("a") == 25  # half a second over, at 0.02 a second
    assert bill.wait("b") == 0, "and nobody else pays"
    clock.now += 24.5
    assert bill.wait("a") == 1
    clock.now += 0.6
    assert bill.wait("a") == 0
    clock.now += 10_000
    assert bill.owes("a") == 0, "time never pays more than what's owed"


def test_a_bill_remembers_only_so_many_visitors() -> None:
    bill = Bill(1.0, 0.0001, clock=Clock(), max_keys=2)
    for key in ("a", "b", "a", "c"):
        bill.add(key, 5.0)
    assert bill.owes("b") == 0, "the one billed longest ago is forgotten"
    assert bill.owes("a") == 10.0 and bill.owes("c") == 5.0


# Requests at once


def test_requests_at_once_are_counted_for_each_visitor_and_for_everyone() -> None:
    at_once = AtOnce(2, 3)
    assert at_once.full("a") == ""
    at_once.enter("a")
    at_once.enter("a")
    assert at_once.full("a") == "visitor" and at_once.full("b") == ""
    at_once.enter("b")
    assert at_once.full("b") == at_once.full("a") == "everyone" and at_once.total == 3
    at_once.leave("a")
    assert at_once.full("a") == "" and at_once.total == 2
    at_once.leave("a")
    at_once.leave("b")
    assert at_once.total == 0
    assert not at_once._visitors and not at_once._networks, "nobody is kept once they're done"


def test_the_last_places_are_for_networks_with_nothing_going_on() -> None:
    at_once = AtOnce(8, 40)
    flood = visitors("one /48", 100)
    entered = 0
    for key in flood:
        while at_once.full(key) == "":
            at_once.enter(key)
            entered += 1
    assert entered == 30 and at_once.full(flood[-1]) == "everyone"
    quiet = [visitors(f"network {n}", 1)[0] for n in range(11)]
    for key in quiet[:10]:
        assert at_once.full(key) == ""
        at_once.enter(key)
        assert at_once.full(key) == "everyone", "one place each"
    assert at_once.full(quiet[10]) == "everyone" and at_once.total == 40


# The day's traffic


def test_the_day_s_last_quarter_is_for_networks_that_have_used_little() -> None:
    budget = DailyBudget(10_000, clock=Clock())
    crowd = [visitors(f"network {n}", 1)[0] for n in range(8)]
    for key in crowd[:7]:
        budget.spend(999, key)  # just under a tenth each
    neighbours = visitors("one network", 2)
    budget.spend(101, neighbours[0])
    assert not any(budget.share_used(key) for key in [*crowd, *neighbours])
    budget.spend(500)
    assert budget.used >= 7_500 and not budget.exhausted()
    assert all(budget.share_used(key) for key in crowd[:7]), "they've had plenty"
    assert not budget.share_used(crowd[7]) and not budget.over(crowd[7])
    assert all(budget.share_used(key) for key in neighbours), "a network counts as one"
    budget.spend(10_000)
    assert budget.over(crowd[7]) and not budget.share_used(crowd[7])


def test_a_day_s_traffic_is_counted_for_everyone_and_for_each_visitor() -> None:
    clock = Clock(10 * DAY + 100)
    budget = DailyBudget(1_000, clock=clock)
    budget.spend(60, "a")
    budget.spend(39, "a")
    assert not budget.share_used("a")
    budget.spend(1, "a")
    assert budget.share_used("a"), "a tenth of the day's traffic"
    assert budget.over("a") and not budget.over("b") and not budget.exhausted()
    budget.spend(900)
    assert budget.exhausted() and budget.snapshot() == {"used": 1_000, "limit": 1_000}
    assert budget.seconds_left_today() == DAY - 100
    clock.now += DAY
    assert not budget.exhausted() and not budget.share_used("a")
    assert budget.snapshot() == {"used": 0, "limit": 1_000}


def test_a_crowded_day_forgets_whoever_was_seen_longest_ago_and_never_the_total() -> None:
    budget = DailyBudget(1_000, clock=Clock(), max_keys=2)
    budget.spend(100, "a")
    budget.spend(100, "b")
    budget.spend(1, "a")
    budget.spend(100, "c")
    assert budget.share_used("a") and budget.share_used("c") and budget.used == 301
    assert not budget.share_used("b"), "a flood of addresses can't use up the late ones' share"
    assert len(budget._visitors) == len(budget._networks) == 2


# Gemma's day


def test_gemma_s_day_ends_at_midnight_in_california_and_a_visitor_has_a_tenth_of_it() -> None:
    clock = Clock(datetime(2026, 12, 30, 23, 59, tzinfo=UTC).timestamp())
    budget = DailyBudget(100, clock=clock, ends=next_reset)
    mine, theirs = (VisitorShare(budget, visitors(f"network {n}", 1)[0]) for n in range(2))
    for _ in range(10):
        assert not mine.over()
        mine.spend()
    assert mine.over() and not theirs.over()
    clock.now += 120  # the next day in UTC, still the same one in California
    assert mine.over() and budget.used == 10
    assert budget.seconds_left_today() == 8 * 3_600 - 60
    clock.now += 8 * 3_600
    assert not mine.over() and budget.used == 0
