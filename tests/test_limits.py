"""The demo's limits (`trustlayer.api.limits`): who a visitor is, and what each one gets."""

from __future__ import annotations

from typing import Any

import pytest

from trustlayer.api.limits import (
    DAY,
    LINK_KEY,
    AtOnce,
    Bill,
    DailyBudget,
    Limiter,
    cloudflare_address,
    visitor,
)
from trustlayer.api.links import Links


class Clock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


LINKS = Links(b"a secret for the tests")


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
    assert visitor(claimed, LINKS, behind_cloudflare=True) == "203.0.113.7"
    # With no Cloudflare in front, anyone can write that header, so only the peer counts.
    assert visitor(claimed, LINKS, behind_cloudflare=False) == "192.0.2.1"
    assert visitor(request(), LINKS, behind_cloudflare=True) == "192.0.2.1"
    nobody = {**request(), "client": None}
    assert visitor(nobody, LINKS, behind_cloudflare=True) == "unknown"


def test_only_a_request_through_cloudflare_has_its_address() -> None:
    assert cloudflare_address(request()) == ""  # as Render's own health check
    assert cloudflare_address(request({"CF-Connecting-IP": " 203.0.113.7 "})) == "203.0.113.7"
    assert len(cloudflare_address(request({"CF-Connecting-IP": "9" * 5_000}))) == 64


@pytest.mark.parametrize(
    ("address", "key"),
    [
        ("2001:db8:1:2::1", "2001:db8:1:2::/64"),
        ("2001:DB8:1:2:ffff:ffff:ffff:ffff", "2001:db8:1:2::/64"),  # the same connection
        ("2001:db8:1:3::1", "2001:db8:1:3::/64"),  # another one
        ("::ffff:203.0.113.7", "203.0.113.7"),  # an IPv4 address, written as IPv6
        ("203.0.113.7", "203.0.113.7"),
        ("testclient", "testclient"),  # not an address at all: as it is
    ],
)
def test_an_ipv6_visitor_is_their_whole_network(address: str, key: str) -> None:
    assert visitor(request({"CF-Connecting-IP": address}), LINKS, behind_cloudflare=True) == key


def test_a_call_to_the_connector_counts_for_its_link() -> None:
    link = LINKS.issue()
    path = f"/c/{link.token}/mcp"
    first = visitor(request(path=path, peer="160.79.104.1"), LINKS, behind_cloudflare=True)
    assert first == f"{LINK_KEY}{link.id}"
    assert visitor(request(path=path, peer="160.79.104.2"), LINKS, True) == first
    # A browser at that address, a made-up link, or the link's page: the visitor's address.
    for other in (
        request(path=path, method="GET"),
        request(path=f"/c/{link.token[:-1]}a2/mcp"),
        request(path=f"/c/{'a' * 48}/mcp"),
        request(path=f"/api/links/{link.token}/reset"),
    ):
        assert visitor(other, LINKS, behind_cloudflare=True) == "192.0.2.1"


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
    assert at_once.total == 0 and not at_once._now, "nobody is kept once their answers are done"


# The day's traffic


def test_a_day_s_traffic_is_counted_for_everyone_and_for_each_visitor() -> None:
    clock = Clock(10 * DAY + 100)
    budget = DailyBudget(1_000, clock=clock)
    budget.spend(60, "a")
    budget.spend(39, "a")
    assert not budget.share_used("a")
    budget.spend(1, "a")
    assert budget.share_used("a"), "a tenth of the day's traffic"
    assert not budget.share_used("b") and not budget.exhausted()
    budget.spend(19, f"{LINK_KEY}x")
    assert not budget.share_used(f"{LINK_KEY}x")
    budget.spend(1, f"{LINK_KEY}x")
    assert budget.share_used(f"{LINK_KEY}x"), "a link gets a fiftieth"
    budget.spend(880)
    assert budget.exhausted() and budget.snapshot() == {"used": 1_000, "limit": 1_000}
    assert budget.seconds_left_today() == DAY - 100
    clock.now += DAY
    assert not budget.exhausted() and not budget.share_used("a")
    assert budget.snapshot() == {"used": 0, "limit": 1_000}


def test_on_a_crowded_day_late_visitors_share_one_share() -> None:
    budget = DailyBudget(1_000, clock=Clock(), max_keys=2)
    budget.spend(10, "a")
    budget.spend(10, "b")
    budget.spend(60, "c")
    budget.spend(40, "d")
    assert budget.share_used("c") and budget.share_used("d") and budget.share_used("e")
    assert not budget.share_used("a") and not budget.share_used("b")
