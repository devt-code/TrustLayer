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
from trustlayer.api.limits import LINK_KEY, AtOnce, Bill, DailyBudget, Limiter
from trustlayer.api.middleware import HEALTH, MAX_BODY, Allowances

ROOT = Path(__file__).resolve().parent.parent
LAB = Lab.load(ROOT / "scenarios")
SITE = "https://devt-code.github.io"
CLOUDFLARE = {"CF-Connecting-IP": "203.0.113.7"}


def allowances(**changes: Any) -> Allowances:
    """The demo's own, with the test's changes."""
    changes.setdefault("budget", DailyBudget(1_000_000))
    return Allowances(**changes)


def service(allow: Allowances | None = None, **settings: Any) -> FastAPI:
    """The demo, with a few addresses of the test's own added."""
    allow = allow or allowances()
    app = create_app(Settings(**settings), lab=LAB, allowances=allow)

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
        other = {"CF-Connecting-IP": "198.51.100.4", "Origin": SITE}
        others = [http.get("/", headers=other) for _ in range(2)]
    assert [answer.status_code for answer in mine] == [200, 200, 429]
    assert mine[-1].json()["detail"].startswith("That's a lot of requests. Try again in ")
    assert int(mine[-1].headers["retry-after"]) > 60 and carries_everything(mine[-1])
    assert [answer.status_code for answer in others] == [200, 503]
    assert others[-1].json()["detail"].startswith("The demo is busy.")
    assert carries_everything(others[-1])
    assert allow.refused == {"rate": 1, "busy": 1}


def test_a_visitor_whose_work_took_too_long_waits_and_can_still_see_why() -> None:
    allow = allowances(bill=Bill(1.0, 0.5))
    allow.bill.add("testclient", 6.0)
    with TestClient(service(allow)) as http:
        refused = http.post("/api/lab/run", json={"scenario": "attack-issue-comment-env"})
        health = http.get(HEALTH)
    assert refused.status_code == 429
    assert "took the demo a lot of work" in refused.json()["detail"]
    assert int(refused.headers["retry-after"]) in (9, 10)
    assert health.status_code == 200 and health.json()["load"]["refused"] == {"processor": 1}


def test_past_the_day_s_traffic_everything_but_the_health_check_stops() -> None:
    allow = allowances(budget=DailyBudget(1_000_000))
    allow.budget.spend(1_000_000)
    with TestClient(service(allow)) as http:
        refused = [http.get("/"), http.get("/api/lab/scenarios"), http.post("/api/links")]
        refused.append(http.get("/no/such/page"))
        health = http.get(HEALTH)
    for answer in refused:
        assert answer.status_code == 503
        assert "used today's traffic allowance" in answer.json()["detail"]
        assert 0 < int(answer.headers["retry-after"]) <= 86_400
    assert health.status_code == 200 and health.json()["traffic_today"]["used"] > 1_000_000
    assert allow.refused == {"budget": 4}


def test_one_visitor_can_t_use_up_everyone_s_traffic() -> None:
    allow = allowances(budget=DailyBudget(100_000))
    app = service(allow, behind_cloudflare=True)
    with TestClient(app) as http:
        codes = [http.get("/", headers=CLOUDFLARE).status_code for _ in range(40)]
        last = http.get("/", headers=CLOUDFLARE)
        other = http.get("/", headers={"CF-Connecting-IP": "198.51.100.4"})
    assert codes[0] == 200 and codes[-1] == 429, "a tenth of the day's traffic, then no more"
    assert "used your share of the demo's traffic" in last.json()["detail"]
    assert other.status_code == 200
    # What it's told after that costs next to nothing.
    assert allow.budget.used < 100_000 * 0.4


def test_only_so_many_answers_are_worked_on_at_once() -> None:
    allow = allowances(at_once=AtOnce(1, 2))
    with TestClient(service(allow)) as http:
        allow.at_once.enter("testclient")
        mine = http.get("/")
        allow.at_once.leave("testclient")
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
    with TestClient(service(allow, behind_cloudflare=True)) as http:
        own = [http.get(HEALTH).status_code for _ in range(50)]
        visitors = [http.get(HEALTH, headers=CLOUDFLARE).status_code for _ in range(2)]
    assert own == [200] * 50
    assert visitors == [200, 429]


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
    assert allow.budget._by == {"testclient": allow.budget.used}


def test_a_connector_s_traffic_counts_for_its_link() -> None:
    allow = allowances(budget=DailyBudget(100_000))
    with TestClient(service(allow)) as http:
        link = http.post("/api/links").json()
        address = f"/c/{link['token']}/mcp"
        http.post(address, json={})
        assert allow.budget._by[f"{LINK_KEY}{link['link']}"] > 0
        allow.budget.spend(2_000, f"{LINK_KEY}{link['link']}")
        refused = http.post(address, json={})
        page = http.get(f"/api/links/{link['token']}")
    assert refused.status_code == 429 and "share of the demo's traffic" in refused.text
    assert page.status_code == 200, "its page still answers, on the visitor's own share"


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
