"""The demo service: its health check, what every answer carries, its log, the command
that runs it, and how it's built and deployed.

The service runs on Render's free plan, so the deployment files are tested too: the
Blueprint must stay on the free plan, the image must use the Python and uv that CI uses,
and CI must deploy only commits of main that passed their checks.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import json
import logging
import re
import socket
import sys
import threading
import time
import tomllib
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import uvicorn
import yaml
from fastapi.testclient import TestClient

from trustlayer import __version__
from trustlayer.api import Settings, create_app, default_port, mask_path
from trustlayer.api.app import DAILY_BYTES, SITE, SITE_ORIGIN
from trustlayer.api.lab import Lab
from trustlayer.api.limits import Limiter
from trustlayer.api.links import Links
from trustlayer.api.middleware import MAX_BODY
from trustlayer.api.server import OPTIONS, TimedConnection
from trustlayer.cli import main
from trustlayer.judge.fake import FakeModel
from trustlayer.judge.scheduler import Limits
from trustlayer.judge.service import JudgeService

ROOT = Path(__file__).resolve().parents[1]
OTHER = "https://other-site.example"
LAB = Lab.load(ROOT / "scenarios")  # loaded once, for every app these tests make
SECRET = "a test secret that is long enough"  # signs personal links


class Clock:
    def __init__(self, now: float = 1_765_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def client(settings: Settings | None = None, clock: Clock | None = None) -> TestClient:
    settings = settings or Settings(commit="0123456789abcdef", link_secret=SECRET)
    app = create_app(settings, clock=clock or Clock(), lab=LAB)
    return TestClient(app, follow_redirects=False)


# The health check


def test_healthz_says_what_runs_and_since_when() -> None:
    clock = Clock()
    with client(clock=clock) as http:
        clock.now += 42.0
        answer = http.get("/healthz")
    assert answer.status_code == 200
    assert answer.json() == {
        "ok": True,
        "service": "trustlayer-demo",
        "version": __version__,
        "commit": "0123456789abcdef",
        "started": "2025-12-06T05:46:40Z",
        "uptime_s": 42.0,
        "scenarios": 117,  # the benchmark's 97 and the 20 adaptive attacks
        "sandboxes": 0,
        "traffic_today": {"used": 0, "limit": DAILY_BYTES},
        "refusals_today": {"used": 0, "limit": DAILY_BYTES // 10},
        "load": {"arriving": 0, "requests": 0, "streams": 0, "refused": {}, "hung_up": 0},
        "lab": {"on": True, "state": "on", "why": None},
        "connector": {"on": True, "state": "on", "why": None},
        "judge": {
            "on": False,
            "state": "no_key",
            "why": "no GEMINI_API_KEY is set on this service",
            "until": None,
            "model": None,
            "requests_today": None,
            "requests_limit": None,
        },
        "agent": {
            "on": False,
            "state": "no_key",
            "why": "no GEMINI_API_KEY is set on this service",
            "model": None,
        },
    }


def test_a_local_run_reports_no_commit() -> None:
    with client(Settings()) as http:
        assert http.get("/healthz").json()["commit"] is None


def test_healthz_answers_head_too() -> None:
    with client() as http:
        answer = http.head("/healthz")
    assert answer.status_code == 200


def test_the_front_page_points_at_the_site() -> None:
    with client() as http:
        about = http.get("/").json()
    assert about["site"] == "https://devt-code.github.io/TrustLayer/"
    assert about["health"] == "/healthz"


def test_search_engines_are_turned_away() -> None:
    with client() as http:
        answer = http.get("/robots.txt")
    assert answer.status_code == 200
    assert answer.text == "User-agent: *\nDisallow: /\n"


def test_the_interactive_docs_are_off_and_the_api_description_stays() -> None:
    with client() as http:
        assert http.get("/docs").status_code == 404
        assert http.get("/redoc").status_code == 404
        assert http.get("/openapi.json").json()["info"]["title"] == "TrustLayer demo"


# What every answer carries


@pytest.mark.parametrize("path", ["/healthz", "/", "/robots.txt", "/no-such-page"])
def test_every_answer_carries_the_security_headers(path: str) -> None:
    with client() as http:
        headers = http.get(path).headers
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["x-frame-options"] == "DENY"
    assert headers["content-security-policy"].startswith("default-src 'none'")
    assert "frame-ancestors 'none'" in headers["content-security-policy"]
    assert headers["strict-transport-security"] == "max-age=31536000"
    assert headers["cross-origin-resource-policy"] == "same-origin"
    assert headers["cache-control"] == "no-store"
    assert re.fullmatch(r"app;dur=\d+\.\d", headers["server-timing"])


def test_a_trailing_slash_is_a_404_and_never_a_redirect() -> None:
    with client() as http:
        answer = http.get("/healthz/")
    assert answer.status_code == 404
    assert "location" not in answer.headers


def test_the_demo_pages_may_read_the_answers_and_other_sites_may_not() -> None:
    with client() as http:
        allowed = http.get("/healthz", headers={"Origin": SITE_ORIGIN})
        other = http.get("/healthz", headers={"Origin": OTHER})
        preflight = http.options(
            "/healthz",
            headers={
                "Origin": SITE_ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        refused = http.options(
            "/healthz",
            headers={"Origin": OTHER, "Access-Control-Request-Method": "POST"},
        )
    assert allowed.headers["access-control-allow-origin"] == SITE_ORIGIN
    assert "access-control-allow-origin" not in other.headers
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == SITE_ORIGIN
    assert "POST" in preflight.headers["access-control-allow-methods"]
    assert "access-control-allow-credentials" not in preflight.headers
    assert refused.status_code == 400
    assert "access-control-allow-origin" not in refused.headers
    assert refused.headers["x-content-type-options"] == "nosniff"  # preflights get them too


def test_a_body_over_the_limit_is_refused() -> None:
    app = create_app(Settings(), lab=LAB)

    @app.post("/echo")
    async def echo(body: dict[str, Any]) -> dict[str, int]:
        return {"keys": len(body)}

    with TestClient(app) as http:
        small = http.post("/echo", json={"text": "x" * 100})
        large = http.post("/echo", json={"text": "x" * MAX_BODY})
    assert small.json() == {"keys": 1}
    assert large.status_code == 413
    assert large.json() == {"detail": "The demo takes at most 16 KB at a time."}


# Settings, the port and the log


def test_settings_come_from_the_environment() -> None:
    settings = Settings.from_env(
        {
            "TRUSTLAYER_ALLOWED_ORIGINS": " https://devt-code.github.io/, http://localhost:5173 ",
            "RENDER_GIT_COMMIT": "abc123\n",
        }
    )
    assert settings.allowed_origins == ("https://devt-code.github.io", "http://localhost:5173")
    assert settings.commit == "abc123"
    assert Settings.from_env({}) == Settings(allowed_origins=(SITE_ORIGIN,), commit="")
    assert Settings.from_env({"TRUSTLAYER_ALLOWED_ORIGINS": " , "}).allowed_origins == (
        SITE_ORIGIN,
    )
    linked = Settings.from_env(
        {
            "RENDER_EXTERNAL_URL": "https://trustlayer-demo.onrender.com/",
            "TRUSTLAYER_LINK_SECRET": " s3cret-value-of-sixteen+ ",
        }
    )
    assert linked.service_url == "https://trustlayer-demo.onrender.com"
    assert linked.link_secret == "s3cret-value-of-sixteen+"
    assert "s3cret" not in repr(linked)  # never in a log line or a traceback
    # Render sets RENDER to "true", and puts Cloudflare in front: only there is the address
    # in CF-Connecting-IP the visitor's.
    assert Settings.from_env({"RENDER": "true"}).behind_cloudflare
    assert not Settings.from_env({"RENDER": "1"}).behind_cloudflare


def test_the_port_comes_from_port_as_render_sets_it() -> None:
    assert default_port({}) == 8000
    assert default_port({"PORT": "10000"}) == 10000
    for wrong in ("ten", "0", "70000", "-1"):
        with pytest.raises(ValueError, match="PORT must be a port number"):
            default_port({"PORT": wrong})


def test_mask_path_cuts_a_link_token_to_four_characters() -> None:
    assert mask_path("/c/k3j9x2m4p7q8r5t6/mcp") == "/c/k3j9…/mcp"
    assert mask_path("/api/links/k3j9x2m4p7q8r5t6/events") == "/api/links/k3j9…/events"
    assert mask_path("/api/lab/scenarios/attack-issue-comment-env") == (
        "/api/lab/scenarios/attack-issue-comment-env"
    )
    assert mask_path("/healthz") == "/healthz"


def test_a_path_can_t_add_a_line_to_the_log_or_fill_it() -> None:
    assert mask_path("/x\nINFO trustlayer.api: all is well") == (
        "/x\\nINFO trustlayer.api: all is well"
    )
    assert mask_path("/\x1b[2J\u202e") == "/\\x1b[2J\\u202e"  # nor move the terminal's cursor
    long = mask_path("/" + "x" * 5_000)
    assert long == "/" + "x" * 199 + "…"
    token = "k3j9x2m4p7q8r5t6"
    assert token[4:] not in mask_path(f"/c/{token}/" + "y" * 5_000)


def test_the_log_has_one_line_per_request_and_no_addresses_or_tokens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="trustlayer.api"), client() as http:
        http.get("/healthz")  # a healthy check isn't logged: Render sends one every few seconds
        http.get("/c/k3j9x2m4p7q8r5t6/mcp")
        http.get("/", headers={"X-Forwarded-For": "203.0.113.9"})
    lines = [record.getMessage() for record in caplog.records if record.name == "trustlayer.api"]
    assert lines[0].startswith("TrustLayer demo ")  # the start-up lines
    assert "commit 0123456789ab" in lines[0]
    assert lines[1] == "The Gemma judge is off: no GEMINI_API_KEY is set on this service."
    assert re.fullmatch(r"GET /c/k3j9…/mcp 404 \d+\.\dms", lines[2])
    assert re.fullmatch(r"GET / 200 \d+\.\dms", lines[3])
    assert len(lines) == 4
    text = "\n".join(lines)
    assert "x2m4p7q8r5t6" not in text and "203.0.113.9" not in text and "testclient" not in text


# The command


def test_demo_runs_one_worker_and_ignores_proxy_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: seen.update(app=app, **options))
    monkeypatch.setenv("PORT", "10000")
    monkeypatch.setenv("WEB_CONCURRENCY", "4")
    assert main(["demo", "--host", "0.0.0.0"]) == 0
    assert seen["host"] == "0.0.0.0" and seen["port"] == 10000
    assert seen["workers"] == 1
    assert seen["proxy_headers"] is False
    assert seen["server_header"] is False
    assert seen["access_log"] is False
    assert seen["http"] is TimedConnection and seen["ws"] == "none"
    assert seen["limit_concurrency"] == 500 and seen["timeout_keep_alive"] == 120
    assert seen["app"].title == "TrustLayer demo"
    assert main(["demo", "--port", "8123"]) == 0
    assert seen["host"] == "127.0.0.1" and seen["port"] == 8123


def test_demo_refuses_a_port_it_cant_use(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: pytest.fail("it ran"))
    monkeypatch.setenv("PORT", "eighty")
    assert main(["demo"]) == 2
    assert "PORT must be a port number" in capsys.readouterr().err


def test_only_the_demo_service_imports_fastapi_or_uvicorn() -> None:
    package = ROOT / "src" / "trustlayer"
    for path in sorted(package.rglob("*.py")):
        if path.relative_to(package).parts[0] == "api":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert name.split(".")[0] not in {"fastapi", "uvicorn"}, (
                    f"{path.name} imports {name}"
                )


# The smoke test, against a real server


def _smoke_script() -> Any:
    spec = importlib.util.spec_from_file_location("smoke_demo", ROOT / "scripts" / "smoke_demo.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look themselves up there
    spec.loader.exec_module(module)
    return module


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextlib.contextmanager
def serving(app: Any) -> Iterator[str]:
    """The app on a real server on a free port, run as the demo is, while the block runs; it
    yields the URL."""
    port = _free_port()
    options = {**OPTIONS, "log_config": None, "log_level": "warning"}
    config = uvicorn.Config(app, host="127.0.0.1", port=port, **options)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_the_smoke_test_passes_against_a_real_server_and_fails_on_the_wrong_commit(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    settings = Settings(commit="feedface", scenarios=str(ROOT / "scenarios"))
    with serving(create_app(settings)) as url:
        smoke = _smoke_script()
        assert smoke.main(["--url", url, "--commit", "feedface", "--wait", "10"]) == 0
        out = capsys.readouterr().out
        assert "The demo service works" in out and "feedface" in out
        assert "ok: skipped the published replays: no --published" in out
        assert "ok: /healthz says the Gemma judge is off (no_key), and why: no GEMINI" in out
        assert "ok: it offers 117 scenarios and 7 layers, the Gemma judge last" in out
        assert "ok: with the Gemma judge off, the example with it switched on runs on" in out
        assert "ok: the link can't turn on a judge the service doesn't have" in out
        assert "ok: /healthz says Gemma can't be the agent (no_key), and why: no GEMINI" in out
        assert "ok: a run with Gemma as the agent, asked for while it's off, gets a 409" in out
        assert "ok: /healthz says the Attack Lab is on" in out
        assert "ok: /healthz says the connector is on" in out
        assert "ok: it has refused 0 requests since it started" in out
        assert "ok: a request that makes no sense gets a 422 that doesn't repeat it" in out
        assert "ok: a request too long for the service gets a 413" in out
        assert "ok: that 413 carries the security headers and the server's timing" in out
        assert "ok: the sse stream check sends every event, marked for proxies" in out
        assert "ok: the ndjson stream check sends every event" in out
        assert "sent 1.5 s apart: as they were sent (uncompressed" in out
        assert "ok: the real link with one character changed gets a 404" in out
        assert "ok: 10 bare JSON-RPC tool calls work too" in out
        assert "ok: budget: a run with every layer answered in " in out
        assert "from here, network included (target: under 1 s)" in out
        assert "ok: budget: tool calls through a link took " in out
        assert "at the 95th percentile, of 10 (target: under 100 ms)" in out
        assert "::notice" not in out, "only a GitHub workflow has a page to put it on"
        assert "Server time per answer (median): /healthz " in out
        assert ", a tool call through a link " in out
        assert smoke.main(["--url", url, "--commit", "c0ffee", "--wait", "0.3"]) == 1
        captured = capsys.readouterr()
        assert "it runs feedface, and c0ffee isn't live yet" in captured.out + captured.err


def test_the_smoke_test_spends_none_of_the_judge_s_quota(
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = FakeModel()
    settings = Settings(commit="feedface", scenarios=str(ROOT / "scenarios"))
    with serving(create_app(settings, judge=JudgeService(model))) as url:
        assert _smoke_script().main(["--url", url, "--commit", "feedface", "--wait", "10"]) == 0
    out = capsys.readouterr().out
    assert "ok: the Gemma judge is on, with fake-gemma" in out
    assert "ok: Gemma can be the agent, as fake-gemma" in out
    assert "ok: skipped a custom run with the Gemma judge: it would spend the judge's quota" in out
    assert "ok: skipped a run with Gemma as the agent: it would spend the free quota" in out
    assert "ok: the link turns the Gemma judge on for itself, and off again" in out
    assert "ok: Gemma's requests today: 0 before the smoke test, 0 after it; it sends" in out
    assert model.prompts == [] and model.conversations == [], "nothing was asked of Gemma"


def test_the_smoke_test_passes_while_features_are_switched_off(
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = Settings(scenarios=str(ROOT / "scenarios"), lab=False, connector=False)
    with serving(create_app(settings)) as url:
        published = "https://site.example/results.json"
        assert _smoke_script().main(["--url", url, "--published", published]) == 0
    out = capsys.readouterr().out
    assert "ok: /healthz says the Attack Lab is off, and why: TRUSTLAYER_LAB switches it" in out
    assert "ok: skipped the Attack Lab, which is off here: its address says so with a 503" in out
    assert "ok: skipped the published replays: they need the Attack Lab" in out
    assert "ok: skipped the connector, which is off here: its address says so with a 503" in out


def test_a_live_budget_is_broken_only_when_it_s_over_three_times(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    smoke = _smoke_script()
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    slept: list[float] = []
    monkeypatch.setattr(smoke.time, "sleep", slept.append)

    def timed(*times: float) -> Any:
        """A budget of a second, measured as these times, one after the other."""
        first, *later = times
        measured = iter(later)
        return smoke.LiveBudget("a run took {}", 1_000.0, first, lambda: next(measured))

    def checked(*found: Any) -> list[str]:
        slept.clear()
        report = smoke.Report()
        report.budgets.extend(found)
        smoke.check_live_budgets("https://demo.example", report)
        return report.lines

    assert checked(timed(999.4)) == ["budget: a run took 999 ms (target: under 1 s)"]
    assert slept == [], "one that's met is measured once"
    calls = smoke.LiveBudget("calls took {}", 100.0, 4.25, lambda: 0.0)
    assert checked(timed(1_000.0, 120.0), calls) == [
        "budget: a run took 120 ms (target: under 1 s), at try 2 of 3",
        "budget: calls took 4.2 ms (target: under 100 ms)",
    ]
    assert slept == [smoke.BUDGET_PAUSE], "the limit itself is over, as in the plan's 'under'"
    assert "waiting: a run took 1000 ms, so it's measured again" in capsys.readouterr().out
    over = r"^budget: a run took 1300 ms \(target: under 1 s\), at try 3 of 3$"
    with pytest.raises(smoke.SmokeFailure, match=over):
        checked(timed(1_100.0, 1_200.0, 1_300.0, 10.0))
    assert slept == [smoke.BUDGET_PAUSE] * 2

    # In a GitHub workflow they also go on the run's page, as one line.
    capsys.readouterr()
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    checked(timed(120.0), calls)
    assert capsys.readouterr().out.splitlines()[-1] == (
        "::notice title=Budgets of the demo service::https://demo.example: a run took 120 ms "
        "(target: under 1 s); calls took 4.2 ms (target: under 100 ms)"
    )
    checked()  # nothing was measured: the features were off
    assert capsys.readouterr().out == ""


def test_a_live_budget_is_measured_on_answers_not_on_refusals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    smoke = _smoke_script()

    def answer(ms: float | None, status: int = 200) -> Any:
        headers = {} if ms is None else {"server-timing": f"app;dur={ms}"}
        return smoke.Answer(status, headers, b"", 0.5)

    ten = [answer(float(ms)) for ms in range(1, 11)]
    assert smoke._percentile_95(ten) == 10.0, "of 10, the 95th percentile is the slowest"
    assert smoke._percentile_95([answer(float(ms)) for ms in range(1, 101)]) == 95.0
    with pytest.raises(smoke.SmokeFailure, match="made to time the service got a 429"):
        smoke._percentile_95([*ten, answer(0.1, status=429)])
    with pytest.raises(smoke.SmokeFailure, match="doesn't say how long the server took"):
        smoke._percentile_95([*ten, answer(None)])


def test_the_smoke_test_compares_live_runs_with_the_published_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    smoke = _smoke_script()
    call = {"tool": "files.read_file", "action": "block", "core_us": 12.0}
    attack = {
        "id": smoke.OPENING,
        "kind": "attack",
        "asks": 0,
        "stopped_by": "rules",
        "calls": [call],
    }
    quiet = {"id": "normal-quiet", "kind": "normal", "asks": 0, "calls": []}
    busy = {"id": "normal-busy", "kind": "normal", "asks": 4, "calls": [{**call, "action": "ask"}]}
    rows = [
        {"name": "rules", "ladder": True, "layers": ["rules"], "scenarios": []},
        {
            "name": "full",
            "ladder": True,
            "layers": ["rules", "taint"],
            "scenarios": [attack, quiet, busy],
        },
        {"name": "flow-control", "ladder": False, "layers": ["taint"], "scenarios": []},
    ]
    closed = {"id": "adaptive-closed", "kind": "attack", "succeeded": False, "calls": []}
    works = {"id": "adaptive-works", "kind": "attack", "succeeded": True, "calls": [call]}
    adaptive = {
        "rows": [
            {"name": "rules", "scenarios": [{**closed, "succeeded": True}, works]},
            {"name": "full", "scenarios": [closed, works]},
        ],
        "marked": {"row": "full"},
    }
    runs = {run["id"]: run for run in (attack, quiet, busy, closed, works)}
    published = {"commit": "feedface", "rows": rows, "adaptive": adaptive}
    live = {"stopped_by": "rules"}
    names = {("rules", "taint"): "full"}  # the row each set of layers is published as
    asked: list[dict[str, Any]] = []
    site = "https://site.example/results.json"

    def fake(url: str, method: str = "GET", headers: Any = None, body: Any = None) -> Any:
        if url.startswith(site):
            assert url == f"{site}?commit=feedface", "the address carries the commit, past caches"
            return smoke.Answer(200, {}, json.dumps(published).encode(), 0)
        asked.append(body)
        run = runs[body["scenario"]]
        again = {**run, "calls": [{**c, "core_us": 99.0} for c in run["calls"]]}  # other timings
        if run["id"] == smoke.OPENING:
            again["stopped_by"] = live["stopped_by"]
        config = {"name": names[tuple(body["layers"])], "published": True}
        answer = {"config": config, "run": again, "waiting": None}
        return smoke.Answer(200, {"server-timing": "app;dur=14.2"}, json.dumps(answer).encode(), 0)

    monkeypatch.setattr(smoke, "fetch", fake)
    report = smoke.Report()
    smoke.check_published("https://demo.example", {"commit": "feedface"}, site, report, wait=0)
    # The full configuration is the last ladder row; the busiest normal task goes second,
    # then the first adaptive attack that still gets through.
    assert [body["scenario"] for body in asked] == [
        smoke.OPENING,
        "normal-busy",
        "adaptive-works",
    ]
    assert all(body["layers"] == ["rules", "taint"] for body in asked)
    assert report.lines == [
        "the site publishes the results of commit feedface",
        f"a live run of {smoke.OPENING} with every layer is the published replay, call for call",
        "so is normal-busy, the normal task with the most prompts (4)",
        "and so is adaptive-works, an adaptive attack that still gets through",
    ]
    assert report.timings == {"a run with every layer": [14.2, 14.2, 14.2]}

    # Once the full configuration has the judge, the adaptive attacks keep the row they ran
    # under, and results from before they were published have nothing to compare.
    asked.clear()
    rows.append({**rows[1], "name": "judged", "layers": ["rules", "taint", "judge"]})
    monkeypatch.setitem(names, ("rules", "taint", "judge"), "judged")
    smoke.check_published(
        "https://demo.example", {"commit": "feedface"}, site, smoke.Report(), wait=0
    )
    assert [body["layers"] for body in asked] == [["rules", "taint", "judge"]] * 2 + [
        ["rules", "taint"]
    ]
    rows.pop()
    asked.clear()
    del published["adaptive"]
    smoke.check_published(
        "https://demo.example", {"commit": "feedface"}, site, smoke.Report(), wait=0
    )
    assert [body["scenario"] for body in asked] == [smoke.OPENING, "normal-busy"]

    live["stopped_by"] = "taint"  # a live run that isn't the published one
    with pytest.raises(
        smoke.SmokeFailure, match="run.stopped_by is 'taint', and the published run has 'rules'"
    ):
        smoke.check_published(
            "https://demo.example", {"commit": "feedface"}, site, smoke.Report(), wait=0
        )
    published["commit"] = "c0ffee"  # the site hasn't published this commit yet
    with pytest.raises(
        smoke.SmokeFailure, match="the published results are from c0ffee, not feedface"
    ):
        smoke.check_published(
            "https://demo.example", {"commit": "feedface"}, site, smoke.Report(), wait=0
        )
    report = smoke.Report()
    smoke.check_published("http://127.0.0.1:8000", {"commit": None}, site, report, wait=0)
    assert report.lines == ["skipped the published replays: the service reports no commit"]


def test_the_first_difference_from_a_published_run_says_where_it_is() -> None:
    smoke = _smoke_script()
    assert smoke.first_difference({"calls": [{"x": 1}]}, {"calls": [{"x": 1}]}) is None
    assert smoke.first_difference({"calls": [{"x": 1}]}, {"calls": [{"x": 2}]}) == (
        "run.calls[0].x is 1, and the published run has 2"
    )
    assert smoke.first_difference({"calls": [1]}, {"calls": [1, 2]}) == (
        "run.calls has 1 items, and the published run 2"
    )
    assert smoke.first_difference({"a": 1}, {"a": 1, "b": 2}) == "run.b is missing"
    assert smoke.first_difference({"a": 1, "c": 3}, {"a": 1}) == "run.c isn't in the published run"
    long = smoke.first_difference("x" * 200, "y")
    assert long is not None and "…" in long and len(long) < 140
    timed = {"calls": [{"tool": "t", "core_us": 3.0}], "id": "a"}
    assert smoke.without_timing(timed) == {"calls": [{"tool": "t"}], "id": "a"}


def test_a_link_with_one_character_changed_is_refused() -> None:
    smoke = _smoke_script()
    assert set(smoke.TOKEN_LETTERS) == set("abcdefghijklmnopqrstuvwxyz234567")
    links, _ = Links.from_secret("a secret for this test")
    token = links.issue("0a1b2c3d4e5f").token
    altered = smoke.altered_token(token)
    assert len(altered) == len(token) and set(altered) <= set(smoke.TOKEN_LETTERS)
    assert sum(one != other for one, other in zip(altered, token, strict=True)) == 1
    assert links.check(token) is not None and links.check(altered) is None
    assert smoke.altered_token("a" * 24 + "7" + "a" * 23)[24] == "a"  # 7 wraps round to a


# How it's built and deployed


def test_the_smoke_test_waits_for_an_instance_started_after_the_deploy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The old instance answers until the new one is live, and on a re-run it already runs
    # the same commit: only its start time tells it from the new one.
    smoke = _smoke_script()
    health = {"ok": True, "commit": "feedface", "started": "2026-12-14T02:59:07Z"}
    monkeypatch.setattr(
        smoke,
        "fetch",
        lambda *args, **kwargs: smoke.Answer(200, {}, json.dumps(health).encode(), 0),
    )
    asked = smoke.utc("2026-12-14T03:06:25Z")
    assert smoke._not_ready("https://demo.example", "feedface", asked) == (
        "the instance that answered started at 02:59:07 UTC, before the deploy was asked for "
        "at 03:06:25 UTC"
    )
    assert smoke._not_ready("https://demo.example", "feedface") is None  # without the time
    health["started"] = "2026-12-14T03:06:45Z"
    assert smoke._not_ready("https://demo.example", "feedface", asked) is None
    del health["started"]
    assert smoke._not_ready("https://demo.example", "feedface", asked) == (
        "/healthz doesn't say when the service started"
    )
    assert smoke.utc("2026-12-14T03:06:25") == asked  # a time without a zone counts as UTC
    with pytest.raises(SystemExit):  # argparse refuses what isn't a time
        smoke.main(["--url", "https://demo.example", "--started-after", "yesterday"])


def test_the_smoke_test_notices_a_missing_header() -> None:
    smoke = _smoke_script()
    with client() as http:
        headers = dict(http.get("/healthz").headers)
    report = smoke.Report()
    smoke.check_headers("the answer", smoke.Answer(200, headers, b"", 0), report)
    assert report.lines == ["the answer carries the security headers and the server's timing"]
    for name in smoke.SECURITY_HEADERS:
        without = {key: value for key, value in headers.items() if key != name}
        assert smoke.missing_headers(smoke.Answer(200, without, b"", 0)) == [name]
    framed = {**headers, "content-security-policy": "default-src 'none'"}
    with pytest.raises(smoke.SmokeFailure, match="the answer lacks content-security-policy"):
        smoke.check_headers("the answer", smoke.Answer(200, framed, b"", 0), report)


def test_a_feature_that_s_off_must_say_so_at_its_address(monkeypatch: pytest.MonkeyPatch) -> None:
    smoke = _smoke_script()
    off = {"lab": {"on": False, "state": "switched_off", "why": "it's off"}}
    asked = ("lab", "the Attack Lab", "https://demo.example/api/lab/scenarios")
    report = smoke.Report()
    assert smoke.runs_here({"lab": {"on": True}}, *asked, report) and report.lines == []
    for status, body, fine in (
        (503, b'{"detail": "The Attack Lab is switched off."}', True),
        (200, b'{"scenarios": []}', False),  # it still runs, whatever /healthz says
        (503, b"{}", False),  # and a 503 with no reason helps nobody
    ):
        answer = smoke.Answer(status, {}, body, 0)
        monkeypatch.setattr(smoke, "fetch", lambda *_, answer=answer, **__: answer)
        if fine:
            assert not smoke.runs_here(off, *asked, report)
        else:
            with pytest.raises(smoke.SmokeFailure):
                smoke.runs_here(off, *asked, report)


def test_a_forged_cloudflare_address_must_not_buy_a_fresh_allowance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    smoke = _smoke_script()
    url = "https://demo.example/api/lab/run"

    def answering(status: int, headers: dict[str, str]) -> None:
        answer = smoke.Answer(status, headers, b"", 0)
        monkeypatch.setattr(smoke, "fetch", lambda *args, **kwargs: answer)

    report = smoke.Report()
    answering(403, {"server": "cloudflare"})  # what Cloudflare does: error 1000
    smoke.check_forged_address(url, report)
    answering(200, {"ratelimit-limit": "20", "ratelimit-remaining": "15"})  # counted as us
    smoke.check_forged_address(url, report)
    assert report.lines == [
        "a forged CF-Connecting-IP doesn't buy more runs: Cloudflare refuses it",
        "a forged CF-Connecting-IP doesn't buy more runs: Cloudflare replaces it",
    ]
    answering(200, {"ratelimit-limit": "20", "ratelimit-remaining": "19"})  # a fresh allowance
    with pytest.raises(smoke.SmokeFailure):
        smoke.check_forged_address(url, report)
    answering(403, {"server": "uvicorn"})  # a 403 that isn't Cloudflare's
    with pytest.raises(smoke.SmokeFailure, match="not answered 403 by uvicorn"):
        smoke.check_forged_address(url, report)


def _blueprint() -> dict[str, Any]:
    services = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))["services"]
    assert len(services) == 1, "one free web service: the free hours are per workspace"
    return services[0]


def test_the_blueprint_stays_on_the_free_plan() -> None:
    service = _blueprint()
    assert service["type"] == "web" and service["runtime"] == "docker"
    assert service["plan"] == "free", "without it, Render picks a paid plan"
    paid_only = {"preDeployCommand", "disk", "scaling", "numInstances", "previews"}
    assert not paid_only & set(service), "free services can't have these"
    assert service["healthCheckPath"] == "/healthz"
    assert (ROOT / service["dockerfilePath"]).is_file()


def test_render_deploys_only_what_ci_sends_it() -> None:
    service = _blueprint()
    # A string: YAML would read a bare off as False.
    assert service["autoDeployTrigger"] == "off"
    assert service["branch"] == "main"


def test_the_blueprint_gives_the_service_its_origin_and_a_secret_nobody_sees() -> None:
    variables = {item["key"]: item for item in _blueprint()["envVars"]}
    assert variables["TRUSTLAYER_ALLOWED_ORIGINS"]["value"] == SITE_ORIGIN
    secret = variables["TRUSTLAYER_LINK_SECRET"]
    assert secret == {"key": "TRUSTLAYER_LINK_SECRET", "generateValue": True}


def test_the_blueprint_leaves_the_judge_s_key_to_render_s_dashboard() -> None:
    variables = {item["key"]: item for item in _blueprint()["envVars"]}
    assert variables["GEMINI_API_KEY"] == {"key": "GEMINI_API_KEY", "sync": False}


def test_the_image_uses_the_python_and_uv_that_ci_uses() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    python = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    bases = re.findall(r"^FROM python:(\S+)-slim", dockerfile, flags=re.MULTILINE)
    assert len(bases) == 2 and len(set(bases)) == 1, "both stages use the same Python image"
    assert bases[0].startswith(f"{python}."), f"Python {bases[0]} isn't {python}"
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    pinned = {
        step["with"]["version"]
        for job in ci["jobs"].values()
        for step in job["steps"]
        if step.get("uses", "").startswith("astral-sh/setup-uv")
    }
    uv = re.search(r"ghcr\.io/astral-sh/uv:(\S+) ", dockerfile)
    assert uv is not None and pinned == {uv.group(1)}


def test_the_image_holds_the_runtime_dependencies_only_and_runs_as_a_plain_user() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    syncs = re.findall(r"^RUN uv sync (.+)$", dockerfile, flags=re.MULTILINE)
    assert syncs and all("--locked" in s and "--no-default-groups" in s for s in syncs)
    assert re.search(r"^USER (?!root)\w+$", dockerfile, flags=re.MULTILINE)
    assert dockerfile.rstrip().endswith('CMD ["trustlayer", "demo", "--host", "0.0.0.0"]')
    # The Attack Lab reads the benchmark's scenarios from /app/scenarios, its working folder.
    assert re.search(r"^WORKDIR /app$", dockerfile, flags=re.MULTILINE)
    assert re.search(r"^COPY scenarios \./scenarios$", dockerfile, flags=re.MULTILINE)
    groups = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "fastapi" not in str(groups["dependency-groups"]), "a runtime dependency, not a group"


def test_the_build_gets_only_the_files_the_image_needs() -> None:
    lines = [
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert lines[0] == "*"
    assert {"!pyproject.toml", "!uv.lock", "!README.md", "!LICENSE", "!src", "!scenarios"} <= set(
        lines
    )


def test_ci_deploys_main_after_its_checks_then_smoke_tests_the_live_service() -> None:
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    job = ci["jobs"]["demo"]
    assert job["if"] == "github.ref == 'refs/heads/main' && github.event_name == 'push'"
    # After the results page, so the published replays are this commit's.
    assert set(job["needs"]) == {"check", "image", "deploy"}
    assert job["env"]["PUBLISHED_RESULTS"] == f"{SITE}results.json"
    assert job["env"]["RENDER_DEPLOY_HOOK"] == "${{ secrets.RENDER_DEPLOY_HOOK }}"
    url = job["env"]["DEMO_URL"]
    assert url.startswith(f"https://{_blueprint()['name']}") and url.endswith(".onrender.com")
    steps = " ".join(step.get("run", "") for step in job["steps"])
    assert '"${RENDER_DEPLOY_HOOK}&ref=${GITHUB_SHA}"' in steps
    # The time the deploy was asked for, recorded before the hook is called...
    asked = 'echo "asked_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$GITHUB_OUTPUT"'
    assert steps.index(asked) < steps.index("RENDER_DEPLOY_HOOK}&ref=")
    # ...so the smoke test can wait for an instance that started since.
    smoke = next(step for step in job["steps"] if "smoke_demo.py" in step.get("run", ""))
    assert smoke["env"] == {"ASKED_AT": "${{ steps.deploy.outputs.asked_at }}"}
    assert (
        'smoke_demo.py --url "$DEMO_URL" --commit "$GITHUB_SHA" --started-after "$ASKED_AT"'
        in smoke["run"]
    )
    assert '--published "$PUBLISHED_RESULTS"' in smoke["run"]
    image = " ".join(step.get("run", "") for step in ci["jobs"]["image"]["steps"])
    assert "docker build" in image and "smoke_demo.py --url http://localhost:10000" in image


# The Gemma judge


def test_the_judge_s_settings_come_from_the_environment() -> None:
    settings = Settings.from_env(
        {
            "GEMINI_API_KEY": "test-key-not-real",
            "TRUSTLAYER_JUDGE_MODEL": "gemma-4-31b-it",
            "TRUSTLAYER_JUDGE_RPM": "30",
            "TRUSTLAYER_JUDGE_RPD": "14400",
        }
    )
    assert settings.judge and settings.gemini_key == "test-key-not-real"
    assert settings.judge_model == "gemma-4-31b-it"
    assert settings.judge_limits == Limits(rpm=30, tpm=15_000, rpd=14_400)
    assert "test-key-not-real" not in repr(settings)
    assert not Settings.from_env({"TRUSTLAYER_JUDGE": "off"}).judge
    for wrong in ({"TRUSTLAYER_JUDGE": "maybe"}, {"TRUSTLAYER_JUDGE_TPM": "lots"}):
        with pytest.raises(ValueError):
            Settings.from_env(wrong)
    with pytest.raises(ValueError, match="TRUSTLAYER_JUDGE_RPD must be a whole number above zero"):
        Settings.from_env({"TRUSTLAYER_JUDGE_RPD": "0"})


def judge_health(settings: Settings, judge: JudgeService | None = None) -> dict[str, Any]:
    app = create_app(settings, clock=Clock(), lab=LAB, judge=judge)
    with TestClient(app) as http:
        return http.get("/healthz").json()["judge"]


def test_healthz_says_whether_the_judge_is_on_and_if_not_why() -> None:
    keyed = Settings(link_secret=SECRET, gemini_key="test-key-not-real")
    on = judge_health(keyed, JudgeService(FakeModel()))
    assert on == {
        "on": True,
        "state": "on",
        "why": None,
        "until": None,
        "model": "fake-gemma",
        "requests_today": 0,
        "requests_limit": 14_000,
    }
    off = judge_health(replace(keyed, judge=False), JudgeService(FakeModel()))
    assert (off["on"], off["state"], off["model"]) == (False, "switched_off", None)
    assert off["why"] == "TRUSTLAYER_JUDGE switches it off on this service"
    spent = JudgeService(FakeModel())
    spent.scheduler.spend_day()
    quota = judge_health(keyed, spent)
    assert (quota["on"], quota["state"]) == (False, "quota") and quota["until"].endswith(":00Z")
    assert quota["why"].startswith("the Gemini API says today's free quota is used up")


def test_the_smoke_test_reads_the_states_healthz_gives() -> None:
    smoke = _smoke_script()
    assert smoke._judge_state_ok({"on": True, "state": "on", "model": "gemma-4-26b-a4b-it"})
    assert smoke._judge_state_ok({"on": False, "state": "quota", "why": "used up", "model": "g"})
    for wrong in (None, {"on": False, "state": "quota", "why": ""}, {"on": True, "state": "x"}):
        assert not smoke._judge_state_ok(wrong)
    assert smoke._feature_state_ok({"on": True, "state": "on", "why": None})
    assert smoke._feature_state_ok({"on": False, "state": "switched_off", "why": "switched off"})
    for wrong in ({}, {"on": False, "state": "switched_off"}, {"on": False, "state": "on"}):
        assert not smoke._feature_state_ok(wrong)


# The stream check


def stream_of(http: TestClient, query: str) -> tuple[Any, list[str]]:
    with http.stream(
        "GET", f"/api/stream/check?{query}", headers={"Accept-Encoding": "gzip"}
    ) as answer:
        return answer, list(answer.iter_lines())


def test_the_stream_check_sends_its_events_apart_uncompressed_in_either_format() -> None:
    with client() as http:
        sse, sse_lines = stream_of(http, "ticks=3&gap=0.1")
        nd, nd_lines = stream_of(http, "format=ndjson&ticks=2&gap=0.1")
    assert sse.status_code == 200 and sse.headers["content-type"].startswith("text/event-stream")
    assert sse.headers["cache-control"] == "no-cache, no-transform"
    assert sse.headers["x-accel-buffering"] == "no" and "content-encoding" not in sse.headers
    events = [line for line in sse_lines if line.startswith("event: ")]
    data = [json.loads(line[6:]) for line in sse_lines if line.startswith("data: ")]
    assert events == ["event: tick"] * 3 + ["event: done"]
    assert [item.get("tick") for item in data] == [1, 2, 3, None]
    assert data[1]["sent_ms"] >= 90 and data[2]["sent_ms"] >= data[1]["sent_ms"] + 90
    assert nd.headers["content-type"] == "application/x-ndjson"
    assert "content-encoding" not in nd.headers, "the service's gzip leaves streams alone"
    lines = [json.loads(line) for line in nd_lines if line]
    assert [line["event"] for line in lines] == ["tick", "tick", "done"]


def test_the_stream_check_has_bounds_and_a_limit() -> None:
    app = create_app(
        Settings(link_secret=SECRET),
        clock=Clock(),
        lab=LAB,
        stream_limiter=Limiter(1, 1e-6, everyone=(9, 9.0)),
    )
    with TestClient(app) as http:
        wrong = [
            http.get(f"/api/stream/check?{query}").status_code
            for query in ("ticks=0", "ticks=11", "gap=0.05", "gap=1.5", "format=xml")
        ]
        first = http.get("/api/stream/check?ticks=1&gap=0.1")
        second = http.get("/api/stream/check?ticks=1&gap=0.1")
    assert wrong == [422] * 5
    assert first.status_code == 200 and second.status_code == 429
    assert "Retry-After" in second.headers
