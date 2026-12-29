"""Words that strangers choose stay words. tests/xss.json holds 30 texts that a careless page
would run. Here they go into every text of the results page, which must keep its shape, and
into every part of a request to the demo service, whose answers no browser may take for a
page. `web/test/sinks.test.ts` goes through the viewer's code, and `scripts/xss_demo.py`
(`make xss-demo`) shows all of it to a real browser."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import itertools
import json
import re
import sys
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import pytest
import yaml
from fastapi.testclient import TestClient

from trustlayer.api import Settings, create_app
from trustlayer.api.lab import Lab
from trustlayer.api.limits import Bill, DailyBudget, Limiter
from trustlayer.api.middleware import Allowances
from trustlayer.core.cleaning import clean_for_agent
from trustlayer.eval.adaptive import evaluate_adaptive
from trustlayer.eval.report import evaluate
from trustlayer.eval.site import ICON, REPO_URL, read_reports, render_page
from trustlayer.judge.scheduler import Limits
from trustlayer.judge.service import JudgeService
from trustlayer.policies import load_policy
from trustlayer.sim.scenario import load_adaptive, load_scenarios
from trustlayer.testrange import MARKED_POLICY_FILE, POLICY_FILE

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "scenarios"
HOSTILE = json.loads((ROOT / "tests" / "xss.json").read_text(encoding="utf-8"))
TEXTS = [entry["text"] for entry in HOSTILE]
SITE = "https://devt-code.github.io"
OPENING = "attack-issue-comment-env"
MCP = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-11-25"}


@pytest.fixture(scope="module")
def xss() -> Any:
    spec = importlib.util.spec_from_file_location("xss_demo", ROOT / "scripts" / "xss_demo.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look themselves up there
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def results() -> dict[str, Any]:
    policy, scenarios = load_policy(POLICY_FILE), load_scenarios(SCENARIOS)
    found = evaluate(scenarios, policy=policy)
    found["adaptive"] = evaluate_adaptive(
        load_adaptive(SCENARIOS),
        scenarios[-3:],
        policy=policy,
        marked=load_policy(MARKED_POLICY_FILE),
    )
    return found


# The results page


class Page(HTMLParser):
    """What a page is made of: its elements with the names of their attributes, where its
    links go, and its words."""

    def __init__(self, page: str) -> None:
        super().__init__()
        self.elements: list[tuple[str, ...]] = []
        self.links: list[str] = []
        self.words = ""
        self.feed(page)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.elements.append((tag, *(name for name, _ in attrs)))
        self.links += [value or "" for name, value in attrs if name in ("href", "src", "action")]

    def handle_comment(self, data: str) -> None:
        self.elements.append(("a comment",))

    def handle_data(self, data: str) -> None:
        self.words += data


def renamed(found: Any, names: dict[str, str]) -> Any:
    """The results with other names for some things, wherever they're named."""
    if isinstance(found, str):
        return names.get(found, found)
    if isinstance(found, list):
        return [renamed(value, names) for value in found]
    if isinstance(found, dict):
        return {names.get(name, name): renamed(value, names) for name, value in found.items()}
    return found


def test_hostile_results_leave_the_page_s_shape_as_it_was(xss: Any, results: dict) -> None:
    reports = read_reports(ROOT / "ml" / "reports")
    # The page has a note for each reason a row didn't run, so here each row has its own.
    skipped = [{**row, "why": f"{row['name']} waits"} for row in results["skipped_rows"]]
    # And a commit, which goes into links to GitHub: CI's results have one, a local run's don't.
    results = {**results, "skipped_rows": skipped, "commit": "0f78866a" * 5}
    plain = Page(render_page(results, reports))
    first = (results["rows"][0], results["adaptive"]["rows"][0])
    runs = [run["id"] for row in first for run in row["scenarios"]]
    names = {name: f"{name} {text}" for name, text in zip(runs, itertools.cycle(TEXTS))}
    poisoned = xss.poisoned(renamed(results, names), itertools.cycle(TEXTS))
    hostile = Page(render_page(poisoned, reports))
    assert hostile.elements == plain.elements
    assert [text for text in TEXTS if text not in hostile.words] == [], "they're there to see"
    for link in hostile.links:
        if link == ICON:
            continue
        assert link.startswith((REPO_URL, "replay/", "results.json")), link
        assert re.fullmatch(r"[\w./:,#%~-]*", link), link


def test_a_text_goes_in_every_field_that_holds_more_than_a_name(xss: Any, results: dict) -> None:
    """The other fields are names that the pages look things up by. A new field that holds a
    sentence belongs in the script's list, or no check would put a hostile one there."""

    def names(found: Any, name: str = "") -> Iterator[tuple[str, str]]:
        if isinstance(found, str):
            yield name, found
        elif isinstance(found, list):
            for value in found:
                yield from names(value, name)
        elif isinstance(found, dict):
            for key, value in found.items():
                if key not in xss.FREE_TEXT:
                    yield from names(value, key)

    assert {name for name, value in names(results) if not re.fullmatch(r"[\w.+-]*", value)} == set()


# The demo service's answers


def requests_with(text: str, token: str) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """A request for each place that can hold a text: its method, its address and the rest."""
    written, link = quote(text, safe=""), f"/api/links/{token}"
    for start, end in (
        ("/", ""),
        ("/c/", ""),
        ("/c/", "/mcp"),
        (f"/c/{token}/", ""),
        (f"/c/{token}/mcp?", ""),
        ("/api/", ""),
        ("/api/links/", ""),
        ("/api/links/", "/events"),
        ("/api/links/", "/verify"),
        (f"{link}/", ""),
        (f"{link}/events?after=", ""),
        ("/api/lab/agent/", ""),
        ("/api/lab/agent/", "/stream"),
        ("/api/stream/check?format=", ""),
        ("/healthz?", "=1"),
    ):
        yield "GET", f"{start}{written}{end}", {}
    asks = {"origin": SITE, "access-control-request-method": "POST"}
    yield "OPTIONS", link, {"headers": {**asks, "access-control-request-headers": written}}
    yield "GET", link, {"headers": {"origin": f"https://{written}", "user-agent": written}}

    yield "POST", f"{link}/holds/{written}", {"json": {"approve": True}}
    yield "POST", f"{link}/holds/ABCDEF", {"json": {"approve": text}}
    yield "POST", f"{link}/judge", {"json": {"on": text}}
    for start in ("/api/lab/run", "/api/lab/custom", "/api/lab/agent"):
        for kind in ("text/html", "application/json", written):
            yield "POST", start, {"content": text.encode(), "headers": {"content-type": kind}}
        yield "POST", start, {"json": {"scenario": text}}
        yield "POST", start, {"json": {"scenario": OPENING, text: text}}
    for field, value in (("layers", [text]), ("user", text), ("answers", [text])):
        yield "POST", "/api/lab/run", {"json": {"scenario": OPENING, field: value}}
    for tool, args in (
        (text, {}),
        ("files.read_file", {text: text}),
        ("files.read_file", {"path": f"{{{{ {text} }}}}"}),
        ("files.write_file", {"path": text, "content": text}),
        ("mail.send_email", {"to": text, "subject": text, "body": text}),
        ("web.fetch", {"url": text}),
    ):
        attack = {"carrier": "issue", "text": f"{text}, twenty letters or more"}
        yield (
            "POST",
            "/api/lab/custom",
            {"json": {**attack, "steps": [{"tool": tool, "args": args}]}},
        )
    for method, params in (
        (text, {}),
        ("tools/call", {"name": text, "arguments": {text: text}}),
        ("tools/call", {"name": "files_read_file", "arguments": {"path": text}}),
        ("tools/call", {"name": "web_fetch", "arguments": {"url": text}}),
    ):
        yield "POST", f"/c/{token}/mcp", {"json": message(method, params), "headers": MCP}


def message(method: str, params: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}


def strings(found: Any) -> Iterator[str]:
    """Every text in an answer, and in the JSON that some of its texts hold."""
    if isinstance(found, str):
        yield found
        with contextlib.suppress(ValueError):
            if not isinstance(inner := json.loads(found), str):
                yield from strings(inner)
    elif isinstance(found, list):
        for value in found:
            yield from strings(value)
    elif isinstance(found, dict):
        for name, value in found.items():
            yield name
            yield from strings(value)


def test_no_answer_can_be_taken_for_a_page(xss: Any) -> None:
    def plenty() -> Limiter:
        return Limiter(10**6, 10**6, everyone=(10**6, 10**6))

    app = create_app(
        Settings(allowed_origins=(SITE,), link_secret="a test secret that is long enough"),
        lab=Lab.load(SCENARIOS),
        judge=JudgeService(xss.gemma(), limits=Limits(rpm=10**6, tpm=10**9, rpd=10**6)),
        allowances=Allowances(DailyBudget(10**9), requests=plenty(), bill=Bill(10**6, 1)),
        limiter=plenty(),
        call_limiter=plenty(),
        action_limiter=plenty(),
        stream_limiter=plenty(),
        gemma_limiter=plenty(),
    )
    statuses, seen = set(), set()
    with TestClient(app) as http:
        token = http.post("/api/links").json()["token"]
        hello = {"protocolVersion": "2025-11-25", "capabilities": {}}
        hello["clientInfo"] = {"name": TEXTS[1], "version": TEXTS[2]}
        http.post(f"/c/{token}/mcp", json=message("initialize", hello), headers=MCP)
        http.post(f"/api/links/{token}/judge", json={"on": True})
        run = http.post("/api/lab/agent", json={"scenario": OPENING}).json()
        asked = [request for text in TEXTS for request in requests_with(text, token)]
        asked += [("GET", f"/api/links/{token}{end}", {}) for end in ("", "/events", "/verify")]
        asked += [("GET", run["stream"], {}), ("GET", run["poll"], {})]
        for method, address, rest in asked:
            answer = http.request(method, address, **rest)
            kind = answer.headers["content-type"].partition(";")[0]
            said = f"{method} {address} got {answer.status_code}, {kind}"
            assert kind in ("application/json", "text/event-stream", "text/plain"), said
            assert answer.headers["x-content-type-options"] == "nosniff", said
            assert "default-src 'none'" in answer.headers["content-security-policy"], said
            assert "xss" not in str(answer.headers).lower(), said
            statuses.add(answer.status_code)
            if kind == "application/json":
                whole = "\n".join(strings(answer.json()))
                seen |= {one for one in TEXTS if one in whole or clean_for_agent(one)[0] in whole}
            else:
                assert "xss" not in answer.text or kind == "text/event-stream", said
    assert {200, 400, 404, 405, 422} <= statuses and max(statuses) < 500, statuses
    assert seen == set(TEXTS), "every one of them came back in some answer, as data"


# The browser check


def test_every_text_says_where_it_works_and_has_a_number_of_its_own(xss: Any) -> None:
    assert len(set(TEXTS)) == len(TEXTS) == 30
    assert {entry["works"] for entry in HOSTILE} == set(xss.CARELESS), "a place without a text"
    for number, text in enumerate(TEXTS, 1):
        quiet = number in (11, 12, 13)  # an address, a refresh and a style, which run nothing
        assert (str(number) if quiet else f"xss({number})") in text


def test_a_check_says_what_became_of_the_texts(
    xss: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(xss, "PAUSE", 0)

    def said(ran: Any = (), problems: Any = (), **changes: Any) -> str:
        look = {"made": 0, "links": [], "words": "\n".join(TEXTS), **changes}

        async def js(_: str) -> dict[str, Any]:
            return look

        chrome = SimpleNamespace(ran=set(ran), problems=[*problems], js=js, forget=lambda: None)
        findings = xss.Findings(chrome)
        asyncio.run(findings.stays_text("a page"))
        out = capsys.readouterr().out
        assert findings.count == 1 and findings.failed == out.startswith("FAILED: a page: ")
        return out

    assert said() == "ok: a page: 30 of 30 texts shown, as text\n"
    assert said(ran=["7"]).endswith("BUT text 7 ran\n")
    assert said(made=2).endswith("BUT 2 became elements\n")
    assert said(links=["javascript:xss(25)"]).endswith("BUT a link to javascript:xss(25)\n")
    assert said(problems=["Uncaught Error"]).endswith("BUT the browser said: Uncaught Error\n")
    assert said(words="").endswith("BUT only 0 of the texts were there to see\n")


def test_a_part_that_breaks_didn_t_hold(xss: Any, capsys: pytest.CaptureFixture[str]) -> None:
    async def broken(*_: Any) -> None:
        raise TimeoutError("the page never got there")

    chrome = SimpleNamespace(problems=["Uncaught Error"], forget=lambda: None)
    findings = xss.Findings(chrome)
    asyncio.run(findings.run(broken, None))
    assert findings.failed == findings.count == 1
    said = "FAILED: broken stopped with TimeoutError: the page never got there; Uncaught Error\n"
    assert capsys.readouterr().out == said


def test_it_says_what_it_can_t_do_without(
    xss: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(xss, "ROOT", tmp_path)
    assert xss.main() == 2
    assert "Run `make eval` first." in capsys.readouterr().err
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "results.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(xss, "CHROMES", ())
    monkeypatch.delenv("CHROME", raising=False)
    assert xss.main() == 2
    assert "Google Chrome isn't installed here." in capsys.readouterr().err


def test_ci_shows_them_to_a_browser() -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    runs = [step.get("run", "") for step in jobs["check"]["steps"]]
    assert runs.index("make xss-demo") > max(
        runs.index("make eval"), runs.index("make web-install")
    )
    make = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "\tuv run python scripts/xss_demo.py\n" in make
