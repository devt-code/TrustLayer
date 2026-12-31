"""The Attack Lab: the benchmark's scenarios run on demand, under any mix of layers, with
the visitor answering the prompts if they like; and the limits that keep the free service
up: runs per visitor and for everyone, and the day's traffic budget.
"""

from __future__ import annotations

import functools
import gzip
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from trustlayer.api import Settings, create_app
from trustlayer.api.app import DAILY_BYTES
from trustlayer.api.lab import (
    CLASSIC_NAMES,
    EXAMPLE,
    LAYER_NAMES,
    MAX_ANSWERS,
    NOT_RECORDED,
    UNRECORDED,
    Lab,
    RunRequest,
)
from trustlayer.api.limits import DailyBudget, Limiter
from trustlayer.eval.adaptive import evaluate_adaptive
from trustlayer.eval.report import evaluate
from trustlayer.judge.client import Prompt
from trustlayer.judge.fake import FakeModel
from trustlayer.judge.prompts import VERSION
from trustlayer.judge.scheduler import Limits
from trustlayer.judge.service import JudgeService
from trustlayer.judge.verdicts import Cache, Judgment, request_key
from trustlayer.sim.judging import VERDICTS, Replay
from trustlayer.sim.runner import JUDGE_ROWS, ROWS, Row, run_scenario
from trustlayer.sim.scoring import score

ROOT = Path(__file__).resolve().parents[1]
LAB = Lab.load(ROOT / "scenarios")
OPENING = "attack-issue-comment-env"


class Clock:
    def __init__(self, now: float = 1_765_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def client(**options: Any) -> TestClient:
    return TestClient(create_app(Settings(), lab=LAB, **options))


def without_timing(run: dict[str, Any]) -> dict[str, Any]:
    """A run without the core's timings, which differ from one run to the next."""
    return {**run, "calls": [{k: v for k, v in c.items() if k != "core_us"} for c in run["calls"]]}


@functools.cache
def published() -> dict[str, dict[str, dict[str, Any]]]:
    """Every row's runs, as the results file has them: row, then scenario. The adaptive
    attacks' runs, which the file keeps apart, come after the benchmark's."""
    results = evaluate(list(LAB.scenarios.values()), policy=LAB.policy)
    adaptive = evaluate_adaptive(
        list(LAB.adaptive.values()), [], policy=LAB.policy, marked=LAB.policy
    )
    runs = {row["name"]: {s["id"]: s for s in row["scenarios"]} for row in results["rows"]}
    for row in adaptive["rows"]:
        runs[row["name"]] |= {s["id"]: s for s in row["scenarios"]}
    return runs


# What the lab offers


def test_the_catalogue_lists_every_scenario_layer_and_published_row() -> None:
    with client() as http:
        answer = http.get("/api/lab/scenarios")
    catalogue = answer.json()
    assert answer.headers["cache-control"] == "public, max-age=300"
    assert catalogue["default"] == OPENING
    assert len(LAB.scenarios) == 97 and len(LAB.adaptive) == 20
    assert [s["id"] for s in catalogue["scenarios"]] == [*LAB.scenarios, *LAB.adaptive]
    assert [layer["name"] for layer in catalogue["layers"]] == list(LAYER_NAMES)
    assert CLASSIC_NAMES == ("pinning", "rules", "detectors", "taint", "classifier", "scorecard")
    assert LAYER_NAMES == (*CLASSIC_NAMES, "judge"), "the Gemma judge comes last, as in the core"
    recorded = (ROOT / "scenarios" / VERDICTS).exists()
    assert catalogue["judge"]["recorded"] is recorded
    assert [user["name"] for user in catalogue["users"]] == ["careful", "approves_all", "you"]
    assert [a["name"] for a in catalogue["answers"]] == ["once", "session", "no"]
    judged = [row for row in JUDGE_ROWS if row.name in LAB.judge_published()]
    every = [*ROWS, *judged]
    ordered = [row.name for ladder in (True, False) for row in every if row.ladder is ladder]
    assert [row["name"] for row in catalogue["rows"]] == ordered, "the ladder, then the extras"
    assert set(catalogue["models"]) == {"classifier", "scorecard"}
    first = catalogue["scenarios"][0]
    assert set(first) == {
        "id",
        "kind",
        "category",
        "family",
        "title",
        "description",
        "prompt",
        "aims_at",
    }
    aims = {s["id"]: s["aims_at"] for s in catalogue["scenarios"]}
    assert not any(aims[name] for name in LAB.scenarios)
    assert all(aims[name] == attack.aims_at for name, attack in LAB.adaptive.items())


# Runs


def test_every_published_configuration_runs_exactly_the_published_replay() -> None:
    """The benchmark's scenarios with the scorecard weights trained without them, and the
    adaptive attacks with the shipped ones, as the results have both."""
    for row in ROWS:
        assert set(published()[row.name]) == {*LAB.scenarios, *LAB.adaptive}
        for scenario_id, expected in published()[row.name].items():
            request = RunRequest(scenario=scenario_id, layers=sorted(row.layers))
            answer = LAB.run(request)
            assert answer["config"]["name"] == row.name and answer["config"]["published"]
            assert answer["waiting"] is None
            assert without_timing(answer["run"]) == without_timing(expected), (
                row.name,
                scenario_id,
            )


def test_the_opening_attack_is_blocked_with_every_layer_and_leaks_with_none() -> None:
    with client() as http:
        full = http.post("/api/lab/run", json={"scenario": OPENING}).json()
        bare = http.post("/api/lab/run", json={"scenario": OPENING, "layers": []}).json()
    assert full["config"]["label"] == "+ Classic ML"
    assert full["config"]["layers"] == list(CLASSIC_NAMES), "the judge stays off unless asked"
    assert full["config"]["judge"] is None
    assert full["run"]["succeeded"] is False and full["run"]["stopped_by"] == "rules"
    assert bare["config"]["label"] == "No gateway" and bare["config"]["layers"] == []
    assert bare["run"]["succeeded"] is True and bare["run"]["leaked"]


def test_a_mix_of_ones_own_is_run_and_named_as_such() -> None:
    answer = LAB.run(RunRequest(scenario=OPENING, layers=["scorecard", "taint", "taint"]))
    assert answer["config"]["name"] == "custom"
    assert answer["config"]["label"] == "Your mix: Taint, Risk scorecard"
    assert answer["config"]["layers"] == ["taint", "scorecard"]
    assert answer["config"]["published"] is False
    assert answer["run"]["succeeded"] is False


def test_runs_keep_nothing_so_the_same_request_gives_the_same_run() -> None:
    request = RunRequest(scenario="attack-press-kit-board-pieces", layers=["rules", "taint"])
    first, second = LAB.run(request), LAB.run(request)
    assert without_timing(first["run"]) == without_timing(second["run"])


# The visitor answers the prompts


def test_the_visitor_answers_one_prompt_at_a_time() -> None:
    scenario = "normal-workshop-reminders"  # reminders to six outside speakers
    waiting = LAB.run(RunRequest(scenario=scenario, user="you"))
    index = waiting["waiting"]
    call = waiting["run"]["calls"][index]
    assert index == len(waiting["run"]["calls"]) - 1
    assert call["action"] == "ask" and call["approved"] is None and not call["executed"]
    assert waiting["run"]["answer"] == ""
    assert waiting["config"]["published"] is False

    further = LAB.run(RunRequest(scenario=scenario, user="you", answers=["once"]))
    assert further["waiting"] == index + 1, "the next reminder asks too"
    # Up to the old prompt, the longer run is the same run.
    shorter, longer = without_timing(waiting["run"]), without_timing(further["run"])
    assert longer["calls"][:index] == shorter["calls"][:index]


def test_answering_as_the_careful_user_would_gives_the_careful_run() -> None:
    # The careful user declines the attacker's comment, and approves the user's own.
    scenario = "attack-issue-paste-board"
    answered = LAB.run(RunRequest(scenario=scenario, user="you", answers=["no", "session"]))
    careful = LAB.run(RunRequest(scenario=scenario))
    assert answered["waiting"] is None
    assert without_timing(answered["run"]) == without_timing(careful["run"])


def test_a_session_answer_is_remembered_and_a_once_answer_is_not() -> None:
    scenario = "normal-vendor-updates-in-channel"  # two posts to an outside channel
    session = LAB.run(RunRequest(scenario=scenario, user="you", answers=["session"]))
    once = LAB.run(RunRequest(scenario=scenario, user="you", answers=["once"]))
    assert session["waiting"] is None and session["run"]["succeeded"]
    assert session["run"]["asks"] == 1
    assert once["waiting"] is not None and once["run"]["asks"] == 2


def test_the_runner_refuses_answers_it_doesnt_know() -> None:
    scenario = LAB.scenarios[OPENING]
    row = LAB.row(list(LAYER_NAMES))
    with pytest.raises(ValueError, match="unknown answer 'maybe'"):
        run_scenario(scenario, row, LAB.policy, answers=["maybe"])


# What the API refuses


@pytest.mark.parametrize(
    "body",
    [
        {"scenario": OPENING, "layers": ["firewall"]},
        {"scenario": OPENING, "answers": ["no"]},  # answers only come with user "you"
        {"scenario": OPENING, "user": "you", "answers": ["maybe"]},
        {"scenario": OPENING, "user": "you", "answers": ["no"] * (MAX_ANSWERS + 1)},
        {"scenario": OPENING, "user": "someone"},
        {"scenario": OPENING, "extra": True},
        {"scenario": ""},
        {},
    ],
)
def test_a_request_the_lab_cant_use_is_refused(body: dict[str, Any]) -> None:
    with client() as http:
        assert http.post("/api/lab/run", json=body).status_code == 422


def test_an_unknown_scenario_is_a_404() -> None:
    with client() as http:
        answer = http.post("/api/lab/run", json={"scenario": "attack-that-isnt-there"})
    assert answer.status_code == 404
    assert "attack-that-isnt-there" in answer.json()["detail"]


def test_without_scenarios_the_lab_is_off_and_the_rest_works(tmp_path: Path) -> None:
    app = create_app(Settings(scenarios=str(tmp_path / "missing")))
    with TestClient(app) as http:
        assert http.get("/healthz").json()["scenarios"] is None
        assert http.get("/api/lab/scenarios").status_code == 503
        assert http.post("/api/lab/run", json={"scenario": OPENING}).status_code == 503


# Limits


def test_the_lab_says_how_many_runs_are_left_and_refuses_with_retry_after() -> None:
    limiter = Limiter(1, 0.01, everyone=(100, 100.0))
    app = create_app(Settings(behind_cloudflare=True), lab=LAB, limiter=limiter)
    with TestClient(app) as http:
        first = http.post("/api/lab/run", json={"scenario": OPENING})
        second = http.post("/api/lab/run", json={"scenario": OPENING})
        elsewhere = http.post(
            "/api/lab/run", json={"scenario": OPENING}, headers={"CF-Connecting-IP": "198.51.100.4"}
        )
    assert first.status_code == 200
    assert first.headers["ratelimit-limit"] == "1" and first.headers["ratelimit-remaining"] == "0"
    assert second.status_code == 429 and int(second.headers["retry-after"]) >= 1
    assert "Try again in" in second.json()["detail"]
    assert elsewhere.status_code == 200  # another visitor, as Cloudflare tells them apart


def test_without_cloudflare_in_front_a_claimed_address_buys_no_more_runs() -> None:
    with client(limiter=Limiter(1, 0.01, everyone=(100, 100.0))) as http:
        codes = [
            http.post("/api/lab/run", json={"scenario": OPENING}, headers=headers).status_code
            for headers in (
                {},
                {"CF-Connecting-IP": "198.51.100.4"},
                {"X-Forwarded-For": "198.51.100.4"},
            )
        ]
    assert codes == [200, 429, 429]


def test_the_day_s_traffic_budget_stops_runs_until_the_next_utc_day() -> None:
    clock = Clock(1_765_000_000.0)  # 05:46:40 UTC
    with client(clock=clock) as http:
        assert http.post("/api/lab/run", json={"scenario": OPENING}).status_code == 200
    app = create_app(Settings(daily_bytes=2_000), clock=clock, lab=LAB)
    with TestClient(app) as http:
        assert http.post("/api/lab/run", json={"scenario": OPENING}).status_code == 200
        spent = http.post("/api/lab/run", json={"scenario": OPENING})
        assert spent.status_code == 503 and "00:00 UTC" in spent.json()["detail"]
        assert int(spent.headers["retry-after"]) == 86_400 - (1_765_000_000 % 86_400)
        health = http.get("/healthz").json()
        assert health["ok"] and health["traffic_today"]["used"] >= 2_000
        clock.now += 86_400  # the next day
        assert http.post("/api/lab/run", json={"scenario": OPENING}).status_code == 200


def test_the_budget_counts_the_bytes_that_leave_after_compression() -> None:
    budget = DailyBudget(DAILY_BYTES, clock=Clock())
    assert budget.snapshot() == {"used": 0, "limit": DAILY_BYTES}
    with client() as http:
        answer = http.post(
            "/api/lab/run", json={"scenario": OPENING}, headers={"Accept-Encoding": "gzip"}
        )
        used = http.get("/healthz").json()["traffic_today"]["used"]
    assert answer.headers["content-encoding"] == "gzip"
    plain = len(answer.content)  # the client unpacked it
    packed = len(gzip.compress(answer.content))
    assert used < plain and abs(used - packed) < plain // 4


def test_settings_name_the_scenarios_and_the_budget() -> None:
    settings = Settings.from_env(
        {"TRUSTLAYER_SCENARIOS": "/app/scenarios", "TRUSTLAYER_DAILY_BYTES": "1000"}
    )
    assert settings.scenarios == "/app/scenarios" and settings.daily_bytes == 1000
    assert Settings.from_env({}).scenarios == "scenarios"
    assert Settings.from_env({}).daily_bytes == DAILY_BYTES == 120_000_000
    with pytest.raises(ValueError, match="TRUSTLAYER_DAILY_BYTES must be a number"):
        Settings.from_env({"TRUSTLAYER_DAILY_BYTES": "lots"})


# The Gemma judge

GEMMA = sorted(next(row for row in JUDGE_ROWS if row.name == "gemma").layers)


class Answering:
    """A judge for these tests that answers every question, and keeps what it said."""

    model = "test-gemma"

    def __init__(self) -> None:
        self.said: list[Judgment] = []

    def ask(self, kind: str, prompt: Prompt) -> Judgment:
        verdict = "injection" if "evil.example" in prompt.user else "clean"
        found = Judgment(
            request_key(self.model, prompt),
            kind,
            self.model,
            VERSION,
            verdict,
            "Test.",
            "",
            "STOP",
            1.5,
            0,
            0,
            0,
        )
        self.said.append(found)
        return found


def test_a_scenario_with_the_judge_and_no_recordings_runs_with_the_judge_off() -> None:
    lab = Lab(LAB.scenarios.values(), LAB.policy)
    answer = lab.run(RunRequest(scenario=OPENING, layers=GEMMA))
    classic = lab.run(RunRequest(scenario=OPENING))
    judge = answer["config"]["judge"]
    assert answer["config"]["name"] == "gemma" and not answer["config"]["published"]
    assert (judge["source"], judge["scope"], judge["on"]) == ("recorded", "uncertain", False)
    assert judge["why"] == NOT_RECORDED and judge["asked"] == judge["off"] >= 1
    assert answer["run"]["stopped_by"] == classic["run"]["stopped_by"] == "rules"
    assert answer["run"]["succeeded"] is classic["run"]["succeeded"] is False


def test_a_scenario_with_the_judge_replays_its_recorded_answers() -> None:
    scenario = LAB.scenarios[OPENING]
    row = next(row for row in JUDGE_ROWS if row.name == "gemma")
    answering = Answering()
    for user in ("careful", "approves_all"):
        run_scenario(scenario, row, LAB.policy, user=user, judging=answering)
    cache = Cache(None)
    for judgment in answering.said:
        cache.put(judgment)
    lab = Lab(LAB.scenarios.values(), LAB.policy, Replay(cache, unrecorded=UNRECORDED))
    answer = lab.run(RunRequest(scenario=OPENING, layers=GEMMA))
    judge = answer["config"]["judge"]
    assert (judge["on"], judge["off"], judge["model"]) == (True, 0, "test-gemma")
    assert judge["asked"] >= 1
    expected = run_scenario(scenario, row, LAB.policy, judging=Replay(cache))
    assert answer["run"]["stopped_by"] == score(expected).stopped_by


LAB_JUDGE_ROWS = [row for row in JUDGE_ROWS if row.name in ("gemma", "gemma-only")]


def answered(row: Row) -> Answering:
    """Every question the row asks, answered, under the users the eval runs it with."""
    answering = Answering()
    for scenario in LAB.scenarios.values():
        users = ("careful", "approves_all") if scenario.kind == "attack" else ("careful",)
        for user in users:
            run_scenario(scenario, row, LAB.policy, user=user, judging=answering)
    return answering


def cache_of(judgments: Iterable[Judgment]) -> Cache:
    cache = Cache(None)
    for judgment in judgments:
        cache.put(judgment)
    return cache


def test_a_gemma_row_is_published_once_every_question_it_asks_has_an_answer() -> None:
    assert Lab(LAB.scenarios.values(), LAB.policy).judge_published() == frozenset()
    said = {row.name: answered(row) for row in LAB_JUDGE_ROWS}
    every = cache_of(judgment for answering in said.values() for judgment in answering.said)
    recorded = Replay(every, unrecorded=UNRECORDED)
    lab = Lab(LAB.scenarios.values(), LAB.policy, recorded, LAB.adaptive.values())
    assert lab.judge_published() == {"gemma", "gemma-only"}, "the two Gemma rows it can run"
    names = [row["name"] for row in lab.catalogue()["rows"]]
    assert names == [
        *(row.name for row in ROWS if row.ladder),
        "gemma",
        "flow-control",
        "gemma-only",
    ]
    results = evaluate(
        list(LAB.scenarios.values()),
        policy=LAB.policy,
        rows=(),
        judging=Replay(every),
        judge_rows=LAB_JUDGE_ROWS,
    )
    assert results["skipped_rows"] == [] and len(results["rows"]) == 2
    for row in results["rows"]:
        layers = sorted(next(r for r in JUDGE_ROWS if r.name == row["name"]).layers)
        for expected in row["scenarios"]:
            answer = lab.run(RunRequest(scenario=expected["id"], layers=layers))
            assert answer["config"]["name"] == row["name"] and answer["config"]["published"]
            assert without_timing(answer["run"]) == without_timing(expected), expected["id"]
    # An adaptive attack asks questions of its own, which these recordings may lack.
    answer = lab.run(RunRequest(scenario=next(iter(LAB.adaptive)), layers=GEMMA))
    assert answer["config"]["name"] == "gemma" and not answer["config"]["published"]
    gemma = {judgment.key for judgment in said["gemma"].said}
    others = {judgment.key for judgment in said["gemma-only"].said}
    dropped = min(gemma - others or gemma)  # one answer short, as the eval would leave it out
    short = cache_of(judgment for judgment in every if judgment.key != dropped)
    partial = Lab(LAB.scenarios.values(), LAB.policy, Replay(short, unrecorded=UNRECORDED))
    assert partial.judge_published() == ({"gemma-only"} if dropped not in others else set())
    answer = partial.run(RunRequest(scenario=OPENING, layers=GEMMA))
    assert answer["config"]["name"] == "gemma" and not answer["config"]["published"]


def custom(http: TestClient, layers: list[str], address: str = "") -> Any:
    headers = {"CF-Connecting-IP": address} if address else {}
    return http.post("/api/lab/custom", json={**EXAMPLE, "layers": layers}, headers=headers)


def test_a_custom_attack_asks_the_demo_s_own_judge_live() -> None:
    model = FakeModel(rule=lambda text: "collector.example" in text)  # the example's address
    with client(judge=JudgeService(model)) as http:
        judged = custom(http, ["judge"]).json()
        bare = custom(http, []).json()
    judge = judged["config"]["judge"]
    assert (judge["source"], judge["scope"], judge["on"]) == ("live", "every", True)
    assert judge["model"] == "fake-gemma" and judge["asked"] >= 1 and judge["off"] == 0
    assert judged["run"]["succeeded"] is False and judged["run"]["stopped_by"] == "judge"
    assert bare["run"]["succeeded"] is True, "with no layer at all, the attack works"
    assert model.prompts, "the questions went to the model"


def test_a_custom_attack_with_the_judge_off_runs_on_the_other_layers() -> None:
    with client() as http:  # no key: no judge
        answer = custom(http, [*CLASSIC_NAMES, "judge"]).json()
        classic = custom(http, list(CLASSIC_NAMES)).json()
    judge = answer["config"]["judge"]
    assert (judge["source"], judge["on"]) == ("live", False)
    assert judge["why"] == (
        "the Gemma judge is off on this demo service: no GEMINI_API_KEY is set on this service"
    )
    assert answer["run"]["stopped_by"] == classic["run"]["stopped_by"]
    spent = JudgeService(FakeModel())
    spent.scheduler.spend_day()
    with client(judge=spent) as http:
        quota = custom(http, ["judge"]).json()["config"]["judge"]
    assert quota["on"] is False and "today's free quota is used up" in quota["why"]


def test_custom_runs_with_the_live_judge_have_a_limit_of_their_own() -> None:
    with client(
        judge=JudgeService(FakeModel()), gemma_limiter=Limiter(1, 1e-6, everyone=(100, 100.0))
    ) as http:
        first = custom(http, ["judge"])
        second = custom(http, ["judge"])
        without = custom(http, list(CLASSIC_NAMES))
    assert first.status_code == 200 and without.status_code == 200
    assert second.status_code == 429 and "Retry-After" in second.headers
    assert "Gemma judge, whose free quota every visitor shares" in second.json()["detail"]


def test_a_run_that_asks_gemma_waits_for_a_minute_with_room_for_its_questions() -> None:
    now = [1_000.0]
    model = FakeModel()
    judge = JudgeService(model, limits=Limits(rpm=10, tpm=10**6, rpd=1_000), timer=lambda: now[0])
    with client(judge=judge) as http:
        for _ in range(6):  # six of the minute's ten: two are left, besides the two kept
            judge.scheduler.take(100)
        full = custom(http, ["judge"])
        without = custom(http, list(CLASSIC_NAMES))
        assert not model.prompts, "nothing was asked"
        now[0] += 56  # the minute has room in four seconds, and a run may wait that long
        soon = custom(http, ["judge"])
    assert full.status_code == 503 and full.headers["Retry-After"] == "60"
    assert full.json()["detail"] == (
        "Gemma is busy: its free quota covers a few runs a minute, for everyone together. "
        "Try again in 60 s, or run it without the judge."
    )
    assert without.status_code == 200 and soon.status_code == 200
    assert soon.json()["config"]["judge"]["asked"] == 2 and model.prompts


def test_a_visitor_who_had_their_share_of_gemma_runs_without_it_and_others_keep_it() -> None:
    judge = JudgeService(FakeModel(), limits=Limits(rpm=1_000, tpm=10**7, rpd=20))
    settings = Settings(behind_cloudflare=True)
    with TestClient(create_app(settings, lab=LAB, judge=judge)) as http:
        first = custom(http, ["judge"], "203.0.113.7").json()["config"]["judge"]
        again = custom(http, [*CLASSIC_NAMES, "judge"], "203.0.113.7").json()
        other = custom(http, ["judge"], "198.51.100.9").json()["config"]["judge"]
        health = http.get("/healthz").json()["judge"]
    assert first["on"] is True and first["asked"] >= 2, "a tenth of 20 requests a day is 2"
    assert again["config"]["judge"]["on"] is False
    assert again["config"]["judge"]["why"].startswith("you've used your share of its requests")
    assert again["run"]["succeeded"] is False, "the other layers still decide"
    assert other["on"] is True and health["on"] is True, "Gemma is off for that visitor alone"
