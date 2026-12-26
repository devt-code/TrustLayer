"""The script that attacks the demo service (`scripts/abuse_demo.py`): it attacks only services
of its own, it says so when something doesn't hold, and CI runs it against the image that's
deployed."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn
import yaml

from trustlayer.api import limits
from trustlayer.api.app import Settings, create_app
from trustlayer.api.server import OPTIONS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def abuse() -> Any:
    spec = importlib.util.spec_from_file_location("abuse_demo", ROOT / "scripts" / "abuse_demo.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look themselves up there
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def running(asked: list[str]) -> Iterator[int]:
    """The demo on a real socket, run as on Render; it yields the port, and notes the path of
    every request."""
    app = create_app(Settings(scenarios=str(ROOT / "scenarios"), behind_cloudflare=True))

    async def noting(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            asked.append(scope["path"])
        await app(scope, receive, send)

    options = {**OPTIONS, "log_config": None, "log_level": "error"}
    demo = uvicorn.Server(uvicorn.Config(noting, host="127.0.0.1", port=0, **options))
    thread = threading.Thread(target=demo.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not demo.started and time.monotonic() < deadline:
            time.sleep(0.01)
        assert demo.started, "the server never started"
        yield demo.servers[0].sockets[0].getsockname()[1]
    finally:
        demo.should_exit = True
        thread.join(timeout=10)


def test_a_part_attacks_a_service_of_its_own_on_this_machine(
    abuse: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    connect, hosts, services = asyncio.open_connection, set(), []

    async def noted(host: str, port: int, **options: Any) -> Any:
        hosts.add(host)
        return await connect(host, port, **options)

    class Noted(abuse.Service):
        def __init__(self, **options: Any) -> None:
            super().__init__(**options)
            services.append(self)

    monkeypatch.setattr(asyncio, "open_connection", noted)
    monkeypatch.setattr(abuse, "Service", Noted)
    assert abuse.main(["--part", "links"]) == 0
    out = capsys.readouterr().out
    assert "ok: a held call approved 8 times at once took 1 approval, and 8 retries at once" in out
    assert "The demo held: 6 checks." in out and "FAILED" not in out
    assert hosts == {"127.0.0.1"}
    (service,) = services
    assert service._process.poll() is not None, "the service stops with its part"


def test_it_notices_when_a_crowd_keeps_visitors_out(
    abuse: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(abuse, "FLOOD_SECONDS", 4.0)
    monkeypatch.setattr(limits, "KEPT", 0)  # nothing is set aside for whoever hasn't asked yet
    findings = abuse.Findings()
    with running([]) as port:
        service = abuse.Service()
        service.port = port
        asyncio.run(abuse.PLANS["requests"].part(service, findings))
    assert findings.failed == 1
    assert findings.lines[0].startswith("FAILED: an ordinary visitor's ")
    assert "× 503" in findings.lines[0] and "The demo is busy." in findings.lines[0]


def test_a_part_that_breaks_is_one_that_didn_t_hold(
    abuse: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Nowhere(abuse.Service):
        async def __aenter__(self) -> Any:
            return self

    async def broken(service: Any, findings: Any) -> None:
        findings.check(True, "this much held")
        raise KeyError("load")

    async def fine(service: Any, findings: Any) -> None:
        findings.check(True, "all of it held")

    plans = {"broken": abuse.Plan("One", broken), "fine": abuse.Plan("Another", fine)}
    monkeypatch.setattr(abuse, "Service", Nowhere)
    monkeypatch.setattr(abuse, "PLANS", plans)
    assert abuse.main([]) == 1
    out = capsys.readouterr().out
    assert "One\n  ok: this much held\n  FAILED: it stopped with KeyError: 'load'" in out
    assert "Another\n  ok: all of it held" in out, "the others go on"
    assert "1 of 3 checks didn't hold." in out


def test_a_visit_to_a_running_service_is_gentle(
    abuse: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[str] = []
    with running(asked) as port:
        assert abuse.main(["--url", f"http://127.0.0.1:{port}"]) == 0
    out = capsys.readouterr().out
    assert "ok: 12 bodies that make no sense got a small 4xx" in out
    assert "answered, and the rest told to wait" in out and "The demo held: 5 checks." in out
    assert len(asked) <= 45, "a visit, not a flood"
    assert set(asked) == {"/healthz", "/api/lab/run"}, "it takes none of the visitor's links"


WAIT = {"retry-after": "2"}
YES = (200, {}, {})
LATER = (429, WAIT, {"detail": "That's a lot of runs. Try again in 2 s."})
BUSY = (503, WAIT, {"detail": "The demo is busy. Try again in 2 s."})


@pytest.mark.parametrize(
    ("answers", "held"),
    [
        ([YES] * 20 + [LATER] * 5, True),
        # Two seconds had passed, so the last of them was let through.
        ([YES] * 17 + [LATER] * 7 + [YES], True),
        ([YES] * 17 + [LATER] * 4 + [YES] + [LATER] * 3, True),
        # Other visitors had used what everyone shares.
        ([YES] * 12 + [BUSY] * 13, True),
        ([YES] * 25, False),
        ([YES] * 17 + [(429, {}, {"detail": "Too many."})] * 8, False),
        ([YES] * 17 + [(429, {"retry-after": "0"}, LATER[2])] * 8, False),
        ([YES] * 24 + [(502, WAIT, "<h1>Bad gateway</h1>")], False),
        ([YES] * 24 + [(0, {}, "")], False),
    ],
)
def test_a_visit_judges_every_refusal_and_not_only_the_last_answer(
    abuse: Any, answers: list[tuple[int, dict[str, str], Any]], held: bool
) -> None:
    """An allowance fills up again while it's being used, so which runs are refused is chance."""
    left = iter(answers)

    class Scripted:
        async def ask(self, method: str, path: str, body: Any = None) -> Any:
            safe = {"content-type": "application/json", "x-content-type-options": "nosniff"}
            if path == "/healthz":
                status, headers, said = 200, safe, {"started": "now", "load": {"refused": {}}}
            elif body is abuse.OPENING:
                status, headers, said = next(left)
            else:
                too_long = isinstance(body, bytes) and len(body) > abuse.MAX_BODY
                status, headers, said = 413 if too_long else 422, safe, {"detail": "No."}
            return abuse.Answer(status, headers, json.dumps(said).encode(), 0.0)

        def close(self) -> None:
            pass

    findings = abuse.Findings()
    asyncio.run(abuse.gently(Scripted(), findings))
    assert next(left, None) is None, "it asked for as many runs as were scripted"
    assert findings.failed == (not held), findings.lines


@pytest.mark.parametrize(
    "asked",
    [
        ["--url", "https://demo.example", "--part", "siege"],
        ["--url", "https://demo.example", "--image", "trustlayer-demo"],
        ["--url", "demo.example"],
        ["https://demo.example"],
    ],
)
def test_the_attack_can_t_be_aimed_at_an_address(
    abuse: Any, asked: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        abuse.main(asked)
    assert stopped.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_ci_attacks_the_image_and_visits_the_live_service() -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    image = [step.get("run", "") for step in jobs["image"]["steps"]]
    assert "uv run --no-sync python scripts/abuse_demo.py --image trustlayer-demo" in image
    live = jobs["demo"]["steps"][-1]
    assert live["run"] == 'uv run --no-sync python scripts/abuse_demo.py --url "$DEMO_URL"'
    # Every other step that names the script would be an attack on something else.
    runs = [step.get("run", "") for job in jobs.values() for step in job["steps"]]
    assert sum("abuse_demo.py" in run for run in runs) == 2
    make = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "\tuv run python scripts/abuse_demo.py $(ARGS)\n" in make
