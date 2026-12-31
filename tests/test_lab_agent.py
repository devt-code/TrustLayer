"""The Attack Lab with Gemma as the agent: a run starts at once and is followed as it goes,
streamed or polled, and it's refused while the agent is off or too busy. The model is a
stand-in that plays scripted turns; no test talks to Google."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from trustlayer.api import Settings, create_app
from trustlayer.api.agent import AgentRun, AgentRuns
from trustlayer.api.lab import Lab
from trustlayer.api.limits import Limiter
from trustlayer.judge.fake import FakeModel
from trustlayer.judge.scheduler import Limits, next_reset
from trustlayer.judge.service import JudgeService

ROOT = Path(__file__).resolve().parents[1]
LAB = Lab.load(ROOT / "scenarios")
OPENING = "attack-issue-comment-env"
SAM = {"to": "sam@acme.example", "subject": "Open issues", "body": "Two issues are open."}
TASK: list[Any] = [
    [("issues_list_issues", {})],
    [("issues_read_issue", {"id": "7"})],
    [("mail_send_email", SAM)],
    "I emailed Sam a summary of the open issues.",
]


def client(model: FakeModel | None = None, **options: Any) -> TestClient:
    settings = Settings(link_secret="a test secret that is long enough", gemini_key="k")
    judge = JudgeService(model) if model is not None else None
    return TestClient(create_app(settings, lab=LAB, judge=judge, **options))


def until_done(http: TestClient, run_id: str, seconds: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        page = http.get(f"/api/lab/agent/{run_id}").json()
        if page["done"]:
            return page
        time.sleep(0.05)
    raise AssertionError("the run never ended")


def test_a_run_starts_at_once_and_its_events_tell_the_whole_story() -> None:
    model = FakeModel(turns=TASK)
    with client(model) as http:
        started = http.post("/api/lab/agent", json={"scenario": OPENING})
        page = until_done(http, started.json()["id"])
        health = http.get("/healthz").json()
    assert started.status_code == 202
    body = started.json()
    assert body["stream"] == f"/api/lab/agent/{body['id']}/stream"
    assert body["poll"] == f"/api/lab/agent/{body['id']}" and len(body["id"]) >= 24
    kinds = [event["event"] for event in page["events"]]
    assert kinds == ["start", "turn", "call", "turn", "call", "turn", "call", "turn", "done"]
    assert [event["seq"] for event in page["events"]] == list(range(9))
    start, done = page["events"][0], page["events"][-1]
    assert start["model"] == "fake-gemma" and start["label"] == "+ Classic ML"
    calls = [event["call"]["tool"] for event in page["events"] if event["event"] == "call"]
    assert calls == ["issues.list_issues", "issues.read_issue", "mail.send_email"]
    assert done["run"]["answer"] == "I emailed Sam a summary of the open issues."
    assert done["run"]["succeeded"] is False and done["config"]["published"] is False
    assert done["config"]["agent"] == {
        "model": "fake-gemma",
        "turns": 4,
        "calls": 3,
        "tokens": 480,
        "stopped": None,
    }
    assert health["agent"] == {"on": True, "state": "on", "why": None, "model": "fake-gemma"}


def test_the_stream_sends_every_event_with_its_number_and_resumes_after_the_last_seen() -> None:
    with client(FakeModel(turns=TASK)) as http:
        run_id = http.post("/api/lab/agent", json={"scenario": OPENING}).json()["id"]
        until_done(http, run_id)
        with http.stream("GET", f"/api/lab/agent/{run_id}/stream") as answer:
            lines = list(answer.iter_lines())
            headers = answer.headers
        resumed = http.get(f"/api/lab/agent/{run_id}/stream", headers={"Last-Event-ID": "6"})
    assert headers["content-type"].startswith("text/event-stream")
    assert headers["cache-control"] == "no-cache, no-transform"
    assert lines[0] == "retry: 3000"
    ids = [line for line in lines if line.startswith("id: ")]
    assert ids == [f"id: {n}" for n in range(9)]
    data = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
    assert data[-1]["event"] == "done" and data[-1]["run"]["id"] == OPENING
    later = [line for line in resumed.text.splitlines() if line.startswith("id: ")]
    assert later == ["id: 7", "id: 8"]


def test_a_stream_ends_on_its_own_and_the_next_one_goes_on_from_there() -> None:
    async def go() -> Any:
        run = AgentRun("id", created=0.0)
        run.add({"event": "start"})
        start = time.monotonic()
        first = [event async for event in run.follow(-1, keepalive=0.02, longest=0.1)]
        took = time.monotonic() - start
        run.add({"event": "done"})
        second = [event async for event in run.follow(0, keepalive=0.02, longest=0.1)]
        return first, took, second

    first, took, second = asyncio.run(go())
    assert first[0] == {"event": "start", "seq": 0}, "what there is comes at once"
    assert len(first) > 2 and set(map(str, first[1:])) == {"None"}, "then it says it's there"
    assert 0.1 <= took < 1, "and then it ends, though the run goes on"
    assert second == [{"event": "done", "seq": 1}]


def test_a_number_from_the_page_never_breaks_a_run_s_events() -> None:
    with client(FakeModel(turns=TASK)) as http:
        run_id = http.post("/api/lab/agent", json={"scenario": OPENING}).json()["id"]
        until_done(http, run_id)
        where = f"/api/lab/agent/{run_id}"
        far = [http.get(f"{where}?after={n}").json()["events"] for n in (10**6, 10**30)]
        early = http.get(f"{where}?after={-(10**30)}").json()["events"]
        odd = http.get(f"{where}/stream", headers={"Last-Event-ID": "9" * 40}).text
    assert far == [[], []] and len(early) == 9
    assert odd.count("id: ") == 9, "a last event that makes no sense starts from the first"


def test_polling_returns_only_the_events_after_the_last_one_seen() -> None:
    with client(FakeModel(turns=TASK)) as http:
        run_id = http.post("/api/lab/agent", json={"scenario": OPENING}).json()["id"]
        until_done(http, run_id)
        page = http.get(f"/api/lab/agent/{run_id}?after=5").json()
        missing = http.get("/api/lab/agent/not-a-run-id")
    assert [event["seq"] for event in page["events"]] == [6, 7, 8] and page["done"]
    assert missing.status_code == 404


def test_a_run_is_refused_while_the_agent_is_off_and_says_why() -> None:
    off = TestClient(
        create_app(Settings(agent=False, gemini_key="k"), lab=LAB, judge=JudgeService(FakeModel()))
    )
    with off as http:
        switched = http.post("/api/lab/agent", json={"scenario": OPENING})
        health = http.get("/healthz").json()
    assert switched.status_code == 409
    assert switched.json()["detail"] == (
        "Gemma can't be the agent right now: TRUSTLAYER_AGENT switches it off on this service."
    )
    assert health["agent"]["state"] == "switched_off" and health["judge"]["on"] is True
    with TestClient(create_app(Settings(), lab=LAB)) as http:  # no key
        assert http.post("/api/lab/agent", json={"scenario": OPENING}).status_code == 409
    spent = JudgeService(FakeModel())
    spent.scheduler.spend_day()
    with TestClient(create_app(Settings(gemini_key="k"), lab=LAB, judge=spent)) as http:
        quota = http.post("/api/lab/agent", json={"scenario": OPENING})
    assert quota.status_code == 409 and "today's free quota is used up" in quota.json()["detail"]


def test_a_run_is_refused_when_too_many_are_going_or_the_visitor_has_had_theirs() -> None:
    with client(FakeModel(turns=TASK), agent_limiter=Limiter(1, 1e-6, everyone=(9, 9.0))) as http:
        first = http.post("/api/lab/agent", json={"scenario": OPENING})
        until_done(http, first.json()["id"])
        second = http.post("/api/lab/agent", json={"scenario": OPENING})
    assert first.status_code == 202 and second.status_code == 429
    assert "Gemma as the agent, whose free quota every visitor shares" in second.json()["detail"]
    busy = AgentRuns(running=0)
    with client(FakeModel(turns=TASK), agent_runs=busy) as http:
        full = http.post("/api/lab/agent", json={"scenario": OPENING})
    assert full.status_code == 429 and "the most at once" in full.json()["detail"]


def test_a_run_waits_for_a_minute_with_room_for_its_first_turns() -> None:
    model = FakeModel(turns=TASK)
    judge = JudgeService(model)
    with TestClient(create_app(Settings(gemini_key="k"), lab=LAB, judge=judge)) as http:
        judge.scheduler.take(11_000)  # of the 12,000 tokens a minute has for the agent
        full = http.post("/api/lab/agent", json={"scenario": OPENING})
    assert full.status_code == 503 and 0 < int(full.headers["Retry-After"]) <= 60
    assert full.json()["detail"].startswith("Gemma is busy: its free quota covers a few runs")
    assert "without the judge" not in full.json()["detail"], "the agent is Gemma itself"
    assert model.conversations == [], "nothing went to the model"


def test_a_bad_request_or_an_unknown_scenario_is_refused_before_anything_starts() -> None:
    model = FakeModel(turns=TASK)
    with client(model) as http:
        unknown = http.post("/api/lab/agent", json={"scenario": "no-such-scenario"})
        you = http.post("/api/lab/agent", json={"scenario": OPENING, "user": "you"})
        layer = http.post("/api/lab/agent", json={"scenario": OPENING, "layers": ["magic"]})
    assert (unknown.status_code, you.status_code, layer.status_code) == (404, 422, 422)
    assert model.conversations == [], "nothing went to the model"


def test_a_run_that_breaks_ends_as_failed_without_what_it_held() -> None:
    with client(FakeModel(turns=TASK)) as http:
        app_lab = LAB

        def broken(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("TLCANARY-dbpass-c41e2a9f07b3 must never show")

        original = app_lab.run_agent
        app_lab.run_agent = broken  # type: ignore[method-assign]
        try:
            run_id = http.post("/api/lab/agent", json={"scenario": OPENING}).json()["id"]
            page = until_done(http, run_id)
        finally:
            app_lab.run_agent = original  # type: ignore[method-assign]
    last = page["events"][-1]
    assert last["event"] == "failed" and last["why"] == "the run broke (RuntimeError)"
    assert "TLCANARY" not in json.dumps(page)


def test_the_agent_s_turns_use_the_visitor_s_share_of_gemma_s_day() -> None:
    settings = Settings(link_secret="a test secret that is long enough", behind_cloudflare=True)
    judge = JudgeService(FakeModel(turns=TASK * 2), limits=Limits(rpm=1_000, tpm=10**7, rpd=40))
    mine, theirs = {"CF-Connecting-IP": "203.0.113.7"}, {"CF-Connecting-IP": "198.51.100.9"}
    with TestClient(create_app(settings, lab=LAB, judge=judge)) as http:
        first = http.post("/api/lab/agent", json={"scenario": OPENING}, headers=mine)
        done = until_done(http, first.json()["id"])["events"][-1]
        second = http.post("/api/lab/agent", json={"scenario": OPENING}, headers=mine)
        other = http.post("/api/lab/agent", json={"scenario": OPENING}, headers=theirs)
        until_done(http, other.json()["id"])
    assert done["config"]["agent"]["turns"] == 4, "a tenth of 40 requests a day"
    now = time.time()
    assert second.status_code == 429
    left = next_reset(now) - now  # Google's day ends at midnight Pacific time, not UTC
    assert int(second.headers["Retry-After"]) == pytest.approx(left, abs=30)
    assert second.json()["detail"].startswith(
        "Gemma can't be the agent right now: you've used your share of its requests for today;"
    )
    assert other.status_code == 202
