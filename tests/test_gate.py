"""What every request to the demo passes through (`trustlayer.api.middleware`): the gate,
the headers, the log's line and the traffic count."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from trustlayer.api.app import Settings, create_app
from trustlayer.api.lab import Lab
from trustlayer.api.limits import AtOnce, Bill, DailyBudget, Limiter
from trustlayer.api.links import Links
from trustlayer.api.middleware import HANG_UP, HEALTH, MAX_BODY, Allowances

ROOT = Path(__file__).resolve().parent.parent
LAB = Lab.load(ROOT / "scenarios")
SITE = "https://devt-code.github.io"
CLOUDFLARE = {"CF-Connecting-IP": "203.0.113.7"}
SOMEONE_ELSE = {"CF-Connecting-IP": "198.51.100.4"}
LINKS = Links(b"a secret for the gate's tests")
ME = LINKS.mark("testclient") * 2  # who the limits take a test's client for


def allowances(*, refusals: int | None = None, **changes: Any) -> Allowances:
    """The demo's own, with the test's changes, and room for `refusals` bytes of refusals."""
    changes.setdefault("budget", DailyBudget(1_000_000))
    allow = Allowances(**changes)
    if refusals is not None:
        allow.refusals = DailyBudget(refusals)
    return allow


def service(allow: Allowances | None = None, **settings: Any) -> FastAPI:
    """The demo, with a few addresses of the test's own added."""
    allow = allow or allowances()
    app = create_app(Settings(**settings), lab=LAB, allowances=allow, links=LINKS)

    @app.get("/test/broken")
    async def broken() -> None:
        raise RuntimeError("what a visitor sent")

    @app.get("/test/slow")
    async def slow() -> dict[str, bool]:
        await asyncio.sleep(10)
        return {"ok": True}

    @app.get("/test/half")
    async def half() -> StreamingResponse:
        async def parts() -> Any:
            yield b"half an answer"
            raise RuntimeError("what a visitor sent")

        return StreamingResponse(parts())

    @app.post("/test/echo")
    async def echo(request: Request) -> dict[str, Any]:
        return {"length": len(await request.body())}

    @app.get("/test/refused")
    async def refused() -> None:
        raise HTTPException(418, "no coffee")

    return app


@pytest.fixture
def lines() -> Iterator[list[str]]:
    """What the service logs, a line at a time."""
    found: list[str] = []

    class Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            found.append(record.getMessage())

    logger, handler = logging.getLogger("trustlayer.api"), Keep()
    before = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield found
    logger.removeHandler(handler)
    logger.setLevel(before)


def carries_everything(answer: Any) -> bool:
    """Whether an answer has the security headers, and one the demo's pages can read."""
    headers = answer.headers
    return (
        headers["x-content-type-options"] == "nosniff"
        and headers["x-frame-options"] == "DENY"
        and "frame-ancestors 'none'" in headers["content-security-policy"]
        and headers["strict-transport-security"].startswith("max-age=")
        and headers["cross-origin-resource-policy"] == "same-origin"
        and headers["cache-control"] == "no-store"
        and headers["server-timing"].startswith("app;dur=")
        and headers["access-control-allow-origin"] == SITE
    )


# What it refuses


def test_too_many_requests_from_one_visitor_get_a_429_and_everyone_s_a_503() -> None:
    allow = allowances(requests=Limiter(2, 0.01, everyone=(3, 0.01)))
    with TestClient(service(allow, behind_cloudflare=True)) as http:
        mine = [http.get("/", headers={**CLOUDFLARE, "Origin": SITE}) for _ in range(3)]
        others = [http.get("/", headers={**SOMEONE_ELSE, "Origin": SITE}) for _ in range(2)]
    assert [answer.status_code for answer in mine] == [200, 200, 429]
    assert mine[-1].json()["detail"].startswith("That's a lot of requests. Try again in ")
    assert int(mine[-1].headers["retry-after"]) > 60 and carries_everything(mine[-1])
    assert [answer.status_code for answer in others] == [200, 503]
    assert others[-1].json()["detail"].startswith("The demo is busy.")
    assert carries_everything(others[-1])
    assert allow.refused == {"rate": 1, "busy": 1}


def test_a_refusal_is_readable_by_the_demo_s_pages_and_nobody_else_s() -> None:
    allow = allowances(requests=Limiter(1, 0.01, everyone=(100, 1.0)))
    with TestClient(service(allow)) as http:
        http.get("/")
        ours = http.get("/", headers={"Origin": SITE})
        theirs = http.get("/", headers={"Origin": "https://evil.example"})
        nobody_s = http.get("/")
    assert ours.status_code == theirs.status_code == nobody_s.status_code == 429
    assert ours.headers["access-control-allow-origin"] == SITE
    for other in (theirs, nobody_s):
        assert "access-control-allow-origin" not in other.headers
    assert all(answer.headers["vary"] == "Origin" for answer in (ours, theirs, nobody_s))


def test_a_browser_s_preflights_count_as_the_requests_they_are() -> None:
    allow = allowances(requests=Limiter(3, 0.01, everyone=(100, 1.0)))
    asks = {"Origin": SITE, "Access-Control-Request-Method": "POST"}
    with TestClient(service(allow)) as http:
        answers = [http.options("/api/lab/run", headers=asks) for _ in range(4)]
        traffic = allow.budget.used
    assert [answer.status_code for answer in answers] == [200, 200, 200, 429]
    assert answers[0].headers["access-control-allow-methods"] == "GET, POST"
    assert traffic > 500 and allow.refused == {"rate": 1}


def test_a_visitor_whose_work_took_too_long_waits_and_can_still_see_why() -> None:
    allow = allowances(bill=Bill(1.0, 0.5))
    allow.bill.add(ME, 6.0)
    with TestClient(service(allow)) as http:
        refused = http.post("/api/lab/run", json={"scenario": "attack-issue-comment-env"})
        health = http.get(HEALTH)
    assert refused.status_code == 429
    assert "took the demo a lot of work" in refused.json()["detail"]
    assert int(refused.headers["retry-after"]) in (9, 10)
    assert health.status_code == 200 and health.json()["load"]["refused"] == {"processor": 1}


def test_past_the_day_s_traffic_everything_but_the_health_check_stops() -> None:
    allow = allowances()
    allow.budget.spend(1_000_000)
    with TestClient(service(allow, behind_cloudflare=True)) as http:
        http.headers.update(CLOUDFLARE)
        refused = [http.get("/"), http.get("/api/lab/scenarios"), http.post("/api/links")]
        refused.append(http.get("/no/such/page"))
        health = http.get(HEALTH)
    for answer in refused:
        assert answer.status_code == 503
        assert "used today's traffic allowance" in answer.json()["detail"]
        assert 0 < int(answer.headers["retry-after"]) <= 86_400
    assert health.status_code == 200 and allow.refused == {"budget": 4}
    # All of it came out of the refusals' budget, the health check too.
    assert health.json()["traffic_today"] == {"used": 1_000_000, "limit": 1_000_000}
    spent = health.json()["refusals_today"]
    assert spent["limit"] == 100_000 and 4 * 400 < spent["used"] < 4 * 700
    assert allow.refusals.used > spent["used"] + 800


def test_a_flood_of_refusals_can_t_spend_what_the_answers_need() -> None:
    allow = allowances(refusals=20_000, requests=Limiter(2, 0.001, everyone=(1_000, 100.0)))
    app = service(allow)

    async def work() -> Any:
        flood = [await ask_and_be_cut(app, "203.0.113.7") for _ in range(300)]
        before = allow.budget.used, allow.refusals.used
        return flood, before, [await ask_and_be_cut(app, "198.51.100.4") for _ in range(3)]

    flood, (answers, refusals), others = asyncio.run(work())
    told = flood.count(429)
    assert flood == [200, 200] + [429] * told + [None] * (298 - told) and 3 <= told <= 6
    assert answers < 3_000, "two answers, and nothing of the flood's"
    assert 2_000 <= refusals < 3_000, "a tenth of the refusals' budget, and then silence"
    assert allow.refused == {"rate": 299} and allow.hung_up == 298 - told
    assert others == [200, 200, 429], "and someone else still hears why"


def test_past_the_refusals_share_a_health_check_gets_no_answer_either() -> None:
    allow = allowances(refusals=50_000)
    allow.budget.spend(1_000_000)
    with TestClient(service(allow, behind_cloudflare=True)) as http:
        answers = [http.get(HEALTH, headers=CLOUDFLARE) for _ in range(12)]
        own = http.get(HEALTH)  # Render's own
    codes = [answer.status_code for answer in answers]
    assert codes[0] == 200 and codes[-1] == 503 and not answers[-1].content
    assert codes == sorted(codes) and own.status_code == 200


def test_one_visitor_can_t_use_up_everyone_s_traffic() -> None:
    allow = allowances(budget=DailyBudget(100_000), refusals=1_000_000)
    app = service(allow, behind_cloudflare=True)
    with TestClient(app) as http:
        codes = [http.get("/", headers=CLOUDFLARE).status_code for _ in range(40)]
        last = http.get("/", headers=CLOUDFLARE)
        other = http.get("/", headers=SOMEONE_ELSE)
    assert codes[0] == 200 and codes[-1] == 429, "a tenth of the day's traffic, then no more"
    assert "used your share of the demo's traffic" in last.json()["detail"]
    assert other.status_code == 200
    assert allow.budget.used < 100_000 * 0.13, "what it's told after that isn't on the answers"


def test_only_so_many_answers_are_worked_on_at_once() -> None:
    allow = allowances(at_once=AtOnce(1, 2))
    with TestClient(service(allow)) as http:
        allow.at_once.enter(ME)
        mine = http.get("/")
        allow.at_once.leave(ME)
        allow.at_once.enter("somebody")
        allow.at_once.enter("somebody else")
        everyone = http.get("/")
        health = http.get(HEALTH, headers=CLOUDFLARE)
        allow.at_once.leave("somebody")
        again = http.get("/")
    assert mine.status_code == 429 and mine.headers["retry-after"] == "2"
    assert "answers 1 of your requests at once" in mine.json()["detail"]
    assert everyone.status_code == 503 and everyone.headers["retry-after"] == "5"
    assert health.status_code == 200, "the pages can still ask what's going on"
    assert again.status_code == 200
    assert allow.at_once.total == 1, "each answer leaves when it's done"


def test_a_stream_is_counted_apart_from_the_other_requests() -> None:
    allow = allowances(at_once=AtOnce(1, 1), streams=AtOnce(1, 1))
    with TestClient(service(allow)) as http:
        allow.at_once.enter("somebody")
        stream = http.get("/api/stream/check?ticks=1&gap=0.1")
        allow.at_once.leave("somebody")
        allow.streams.enter("somebody")
        full = http.get("/api/lab/agent/some-run/stream")
        other = http.get("/api/lab/agent/some-run")
    assert stream.status_code == 200 and full.status_code == 503
    assert other.status_code == 404, "asking for a run's events isn't a stream"
    assert allow.streams.total == 1 and allow.at_once.total == 0


def test_render_s_own_health_check_is_never_refused_and_a_visitor_s_counts() -> None:
    allow = allowances(requests=Limiter(1, 0.001, everyone=(1, 0.001)))
    allow.budget.spend(2_000_000)
    allow.bodies.total = allow.at_once.total = 10_000  # as full as can be
    with TestClient(service(allow, behind_cloudflare=True)) as http:
        own = [http.get(HEALTH).status_code for _ in range(50)]
        visitors = [http.get(HEALTH, headers=CLOUDFLARE).status_code for _ in range(2)]
    assert own == [200] * 50
    assert visitors == [503, 429]


# A request's body, and the time an answer may take


def test_a_body_that_s_too_long_is_refused_whatever_it_says_about_its_length() -> None:
    def chunks() -> Iterator[bytes]:  # sent in pieces, with no length given
        for _ in range(5):
            yield b"x" * 4_096

    allow = allowances()
    with TestClient(service(allow)) as http:
        fits = http.post("/test/echo", content=b"x" * MAX_BODY)
        too_long = http.post("/test/echo", content=b"x" * (MAX_BODY + 1))
        in_pieces = http.post("/test/echo", content=chunks())
        # Every feature's addresses are behind the same gate.
        lab = http.post("/api/lab/run", content=b"x" * (MAX_BODY + 1), headers={"Origin": SITE})
    assert fits.json() == {"length": MAX_BODY}
    for answer in (too_long, in_pieces, lab):
        assert answer.status_code == 413
        assert answer.json() == {"detail": "The demo takes at most 16 KB at a time."}
    assert carries_everything(lab)
    assert allow.refused == {"body": 3}


def test_a_request_that_gives_its_length_two_ways_is_refused_and_ends_the_connection() -> None:
    async def never() -> Any:
        raise AssertionError("the body is never read")

    both = [(b"content-length", b"4"), (b"transfer-encoding", b"chunked")]
    asked = ask(service(), "/test/echo", never, method="POST", headers=both)
    status, headers, body = asyncio.run(asked)
    assert status == 400 and "one way, not two" in body and headers["connection"] == "close"


@pytest.mark.parametrize("length", [b"-1", b"1e3", b"+5", b"99999999999999999999", b"0x10"])
def test_a_length_that_isn_t_a_plain_number_is_refused(length: bytes) -> None:
    async def never() -> Any:
        raise AssertionError("the body is never read")

    status, _, body = asyncio.run(
        ask(service(), "/test/echo", never, method="POST", headers=[(b"content-length", length)])
    )
    assert status == 413 and "at most 16 KB" in body


async def ask(
    app: FastAPI,
    path: str,
    receive: Callable[[], Awaitable[Any]],
    *,
    method: str = "GET",
    headers: list[tuple[bytes, bytes]] | None = None,
    **more: Any,
) -> tuple[int | None, dict[str, str], str]:
    """One request, straight to the app, with a client that sends what `receive` says."""
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": headers or [],
        "client": ("192.0.2.1", 5000),
        "server": ("demo", 80),
        "scheme": "http",
        "http_version": "1.1",
        "state": {},
        **more,
    }
    status, found, body = None, {}, b""

    async def send(message: Any) -> None:
        nonlocal status, body
        if message["type"] == "http.response.start":
            status = message["status"]
            found.update({k.decode().lower(): v.decode() for k, v in message["headers"]})
        else:
            body += message.get("body", b"")

    await app(scope, receive, send)
    return status, found, body.decode()


async def ask_and_be_cut(app: FastAPI, address: str, path: str = "/") -> int | None:
    """One request from `address`, on a connection the service can close: the status of its
    answer, or None when the connection closed without one."""
    closed, said = asyncio.Event(), False

    async def receive() -> Any:
        nonlocal said
        if not said:
            said = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await closed.wait()
        return {"type": "http.disconnect"}

    status, _, _ = await ask(
        app, path, receive, client=(address, 5000), extensions={HANG_UP: closed.set}
    )
    assert (status is None) == closed.is_set()
    return status


def test_a_body_that_never_arrives_gets_a_408() -> None:
    async def silent() -> Any:
        await asyncio.sleep(60)

    allow = allowances(body_seconds=0.05)
    status, headers, body = asyncio.run(ask(service(allow), "/test/echo", silent, method="POST"))
    assert status == 408 and "didn't arrive in time" in body
    assert headers["x-content-type-options"] == "nosniff"
    assert allow.at_once.total == 0 and allow.refused == {"body": 1}


def test_a_body_sent_a_byte_at_a_time_gets_a_408_too() -> None:
    async def dripping() -> Any:
        await asyncio.sleep(0.01)
        return {"type": "http.request", "body": b"x", "more_body": True}

    allow = allowances(body_seconds=0.05)
    status, _, _ = asyncio.run(ask(service(allow), "/test/echo", dripping, method="POST"))
    assert status == 408, "the time is for the whole body, not for each piece"


def test_a_body_on_its_way_takes_no_place_from_an_answer() -> None:
    allow = allowances(at_once=AtOnce(1, 1), bodies=AtOnce(2, 3), body_seconds=0.5)
    app = service(allow)

    async def silent() -> Any:
        await asyncio.sleep(60)

    async def said() -> Any:
        return {"type": "http.request", "body": b"abc", "more_body": False}

    async def work() -> Any:
        slow = [asyncio.create_task(ask(app, "/test/echo", silent, method="POST")) for _ in "ab"]
        await asyncio.sleep(0.05)
        arriving = allow.bodies.total, allow.at_once.total
        third = await ask(app, "/test/echo", said, method="POST")
        other = await ask(app, "/test/echo", said, method="POST", client=("198.51.100.4", 1))
        return arriving, third, other, await asyncio.gather(*slow)

    arriving, third, other, slow = asyncio.run(work())
    assert arriving == (2, 0), "two bodies are on their way, and no answer has a place yet"
    assert third[0] == 429, "one visitor may have only so many on their way"
    assert other[0] == 200 and "3" in other[2], "and someone else's answer has room"
    assert [status for status, _, _ in slow] == [408, 408] and allow.bodies.total == 0


def test_a_request_it_hangs_up_on_leaves_no_line_in_the_log(lines: list[str]) -> None:
    allow = allowances(refusals=0, requests=Limiter(1, 0.001, everyone=(100, 1.0)))
    app = service(allow)

    async def work() -> Any:
        return [await ask_and_be_cut(app, "203.0.113.7") for _ in range(5)]

    assert asyncio.run(work()) == [200, None, None, None, None]
    assert allow.hung_up == 4 and allow.refused == {"rate": 4}
    assert len([line for line in lines if line.startswith("GET / ")]) == 1, "the first alone"


def test_a_visitor_who_leaves_in_the_middle_gets_nothing_and_is_logged_as_gone(
    lines: list[str],
) -> None:
    async def gone() -> Any:
        return {"type": "http.disconnect"}

    allow = allowances()
    status, _, _ = asyncio.run(ask(service(allow), "/test/echo", gone, method="POST"))
    assert status is None and allow.at_once.total == 0 and not allow.refused
    assert any(line.startswith("POST /test/echo 499 ") for line in lines)


def test_an_answer_that_takes_too_long_is_stopped_with_a_504() -> None:
    allow = allowances(answer_seconds=0.05)
    with TestClient(service(allow)) as http:
        answer = http.get("/test/slow", headers={"Origin": SITE})
    assert answer.status_code == 504
    assert answer.json() == {"detail": "That took the demo too long, so it stopped."}
    assert carries_everything(answer)
    assert allow.refused == {"slow": 1} and allow.at_once.total == 0


# Errors


def test_an_error_becomes_a_500_that_says_nothing_about_it(lines: list[str]) -> None:
    allow = allowances()
    with TestClient(service(allow)) as http:  # it raises here if an error gets out
        answer = http.get("/test/broken", headers={"Origin": SITE})
        fine = http.get("/test/refused", headers={"Origin": SITE})
    assert answer.status_code == 500
    assert answer.json() == {"detail": "Something broke on the demo's side."}
    assert carries_everything(answer) and allow.refused == {"error": 1}
    assert fine.status_code == 418 and fine.json() == {"detail": "no coffee"}
    logged = [line for line in lines if "didn't handle" in line]
    assert len(logged) == 1 and "RuntimeError at " in logged[0] and "test_gate.py:" in logged[0]
    assert not any("what a visitor sent" in line for line in lines)


def test_an_error_halfway_through_an_answer_ends_it(lines: list[str]) -> None:
    said = False

    async def patient() -> Any:  # nothing to send, and then it waits for the answer
        nonlocal said
        if said:
            await asyncio.sleep(60)
        said = True
        return {"type": "http.request", "body": b"", "more_body": False}

    allow = allowances()
    status, _, body = asyncio.run(ask(service(allow), "/test/half", patient))
    assert status == 200 and body == "half an answer", "with no second answer after it"
    assert allow.refused == {"error": 1} and allow.at_once.total == 0
    assert not any("what a visitor sent" in line for line in lines)


def test_an_invalid_request_is_told_what_s_wrong_without_hearing_it_again() -> None:
    flood = {f"field {n} " + "x" * 200: "y" * 200 for n in range(20)}
    with TestClient(service()) as http:
        answer = http.post("/api/lab/run", json={"scenario": "z" * 5_000, **flood})
        several = http.post("/api/lab/custom", json={"steps": [{"tool": "x" * 900}] * 6})
    assert answer.status_code == several.status_code == 422
    for found in (answer, several):
        assert 0 < len(found.json()["detail"]) <= 5
        assert {frozenset(problem) for problem in found.json()["detail"]} == {
            frozenset({"loc", "msg"})
        }
        assert len(found.content) < 2_500
    assert "zzzz" not in answer.text and "yyyy" not in answer.text


# Each feature's off switch


def test_a_feature_that_s_switched_off_says_so_at_every_address_of_its_own() -> None:
    everything = {
        "lab": [
            ("GET", "/api/lab/scenarios"),
            ("POST", "/api/lab/run"),
            ("POST", "/api/lab/custom"),
            ("POST", "/api/lab/agent"),
            ("GET", "/api/lab/agent/some-run"),
            ("GET", "/api/lab/agent/some-run/stream"),
        ],
        "connector": [
            ("POST", "/api/links"),
            ("GET", "/api/links/some-token"),
            ("GET", "/api/links/some-token/events"),
            ("GET", "/api/links/some-token/verify"),
            ("POST", "/api/links/some-token/reset"),
            ("POST", "/api/links/some-token/judge"),
            ("POST", "/c/some-token/mcp"),
            ("GET", "/c/some-token/mcp"),
        ],
    }
    for feature, addresses in everything.items():
        other = "connector" if feature == "lab" else "lab"
        with TestClient(service(**{feature: False})) as http:
            for method, path in addresses:
                answer = http.request(method, path, headers={"Origin": SITE})
                assert answer.status_code == 503, (method, path)
                assert "is switched off on this demo service for now" in answer.json()["detail"]
                assert carries_everything(answer)
            for method, path in everything[other]:
                assert http.request(method, path).status_code != 503, (method, path)
            health = http.get(HEALTH).json()
        assert health[feature]["on"] is False and health[feature]["state"] == "switched_off"
        assert f"TRUSTLAYER_{feature.upper()} switches it off" in health[feature]["why"]
        assert health[other] == {"on": True, "state": "on", "why": None}


def test_the_lab_s_switch_takes_the_real_agent_mode_with_it() -> None:
    with TestClient(service(lab=False)) as http:
        health = http.get(HEALTH).json()
    assert health["agent"]["on"] is False and health["agent"]["state"] == "switched_off"
    assert "TRUSTLAYER_LAB" in health["agent"]["why"] and health["scenarios"] is None


def test_the_switches_come_from_the_environment() -> None:
    found = Settings.from_env({"TRUSTLAYER_LAB": "off", "TRUSTLAYER_CONNECTOR": "OFF"})
    assert not found.lab and not found.connector and found.judge and found.agent
    assert Settings.from_env({"TRUSTLAYER_LAB": "on"}).lab
    with pytest.raises(ValueError, match="TRUSTLAYER_CONNECTOR"):
        Settings.from_env({"TRUSTLAYER_CONNECTOR": "of"})  # a slip mustn't leave it on


# The day's traffic


def test_every_byte_of_an_answer_counts_headers_included() -> None:
    allow = allowances()
    with TestClient(service(allow)) as http:
        answer = http.get("/")
    sent = len(answer.content) + sum(len(k) + len(v) + 4 for k, v in answer.headers.raw)
    assert sent <= allow.budget.used <= sent + 100
    assert allow.budget._visitors == {ME: allow.budget.used}


def test_a_connector_s_traffic_counts_for_whoever_made_the_link() -> None:
    allow = allowances(budget=DailyBudget(100_000), refusals=1_000_000)
    claude = {"CF-Connecting-IP": "160.79.104.7"}  # one of Anthropic's addresses
    with TestClient(service(allow, behind_cloudflare=True)) as http:
        link = http.post("/api/links", headers=CLOUDFLARE).json()
        address, before = f"/c/{link['token']}/mcp", allow.budget.used
        http.post(address, json={}, headers=claude)
        (maker,) = allow.budget._visitors  # nobody else has used anything
        assert allow.budget._visitors[maker] == allow.budget.used > before
        assert link["link"].endswith(maker)
        allow.budget.spend(10_000, maker)
        refused = [
            http.post(address, json={}, headers=claude),
            http.get(f"/api/links/{link['token']}", headers=CLOUDFLARE),
        ]
        other = http.get(f"/api/links/{link['token']}", headers=SOMEONE_ELSE)
    for answer in refused:
        assert answer.status_code == 429 and "share of the demo's traffic" in answer.text
    assert other.status_code == 200


def test_the_list_of_scenarios_is_packed_once_and_sent_as_it_is() -> None:
    with TestClient(service()) as http:
        packed = http.get("/api/lab/scenarios")
        plain = http.get("/api/lab/scenarios", headers={"Accept-Encoding": "identity"})
    assert packed.headers["content-encoding"] == "gzip"
    assert "content-encoding" not in plain.headers and packed.json() == plain.json()
    assert int(packed.headers["content-length"]) < int(plain.headers["content-length"]) / 3
    for answer in (packed, plain):  # a cache keeps the two apart, and by who asked
        assert {"Accept-Encoding", "Origin"} <= set(answer.headers["vary"].split(", "))
    assert json.loads(plain.content) == LAB.catalogue()
