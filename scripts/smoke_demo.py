"""Smoke-test a running demo service, the way CI does after each deploy.

    python scripts/smoke_demo.py --url https://trustlayer-demo.onrender.com \
        --published https://devt-code.github.io/TrustLayer/results.json
    python scripts/smoke_demo.py --url http://localhost:8000 --commit <sha> --wait 60

It needs only the standard library. A free Render service sleeps after 15 minutes
without traffic and takes about a minute to wake, and a deploy takes a few minutes. So
it first waits, for up to `--wait` seconds, until /healthz answers, and with `--commit`
until the service reports that commit. The old instance keeps answering until the new
one is live, and it may run the same commit already, as when a deploy is run again. So
with `--started-after` (when the deploy was asked for) it also waits for an instance
that started after that. Then it checks what every visitor relies on:

1. /healthz names the service, its version and its commit, and isn't cached. It says
   whether the Attack Lab, the connector, the Gemma judge and Gemma as the agent are on,
   and if not, why, and how many requests the service has refused since it started. The
   checks of a feature that's switched off are skipped, once its address has said so;
2. every answer carries the security headers and the server's timing, errors included;
3. the demo pages' origin may read the answers, and another site's scripts may not;
4. search engines are turned away, and a trailing slash gets a 404, not a redirect;
5. the Attack Lab lists its scenarios and seven layers, the Gemma judge last; blocks the
   opening attack with every classic layer as the benchmark published; lets it through
   with none; and stops at a prompt when the visitor answers;
6. the custom attack the lab offers as an example is blocked with every layer, and gets
   out with none. While the judge is off, the example with the judge switched on runs on
   the other layers and says why (the step-down). While it's on, that run is skipped: the
   smoke test never spends the judge's free quota. Asking for a run with Gemma as the
   agent while the agent is off gets a 409 that says why; while it's on, that's skipped
   too;
7. runs come compressed and say how many more are allowed. A request that makes no sense
   gets a 422 that doesn't repeat it, and one too long for the service gets a 413. Behind
   Cloudflare, a forged CF-Connecting-IP header doesn't buy more runs: Cloudflare refuses
   the request (error 1000), or, if it ever let one through, would replace the header with
   the real address, so the run would count against the real address's runs;
8. a personal link works: through it, a real MCP client sees the 13 test-range tools on
   both protocol versions, issue #7 holds the demo attack, reading .env is blocked, and an
   email after the issue asks first and runs once approved. A client on the older protocol,
   which can't ask, gets its email held; the link's page approves it, and the retry runs.
   The link's events and their hash chain check out, a reset clears the taint, and a
   forged link gets a 404, as does the real link with one character changed. (An expired
   link is refused the same way; the tests check that, since the live service only makes
   links that are good for a week.) The checks through the link need FastMCP (`uv run`
   has it); without it they're skipped, and the script says so. Opened in a browser, the
   link gets a note that it's for Claude, and the link can turn the judge on for itself
   and off again (or gets a 409 when the service has no judge): those checks need nothing
   more, and turning the judge on asks it nothing;
9. the stream check answers in both formats, server-sent events and newline-delimited
   JSON, with every event, uncompressed by the service and marked for proxies to leave
   alone. Server-sent events, which the Lab's real-agent mode streams, must arrive about
   as far apart as they were sent: together would mean something on the way held the
   stream back. For newline-delimited JSON, the script only says how they arrived;
10. with `--published` (the results file the site publishes), runs under the last row of
   the published ladder are the published replays, call for call: the opening attack, and
   the normal task that needs the most prompts. Once Gemma's answers are recorded, that
   row is + Gemma, whose runs replay those answers and ask Gemma nothing. So is the first
   adaptive attack that still gets through: the results list those apart, and the lab runs
   them with the shipped weights. It first waits, for up to 10 minutes, until the
   published file comes from the commit the service runs.
   A service that reports no commit, like a local run, has no published replay, so the
   check is skipped;
11. the plan's two budgets that only a running service can show are met: a run with every
   layer answers in under a second, from where the script runs, and a tool call through a
   link takes the server under 100 ms, at the 95th percentile of 10. They come last, so a
   slow service doesn't hide a broken one. One that's over is measured again, up to 3
   times in all: a free service shares its machine, so one slow moment proves nothing.

At the end it prints the server's own time for each kind of answer, from the Server-Timing
header every answer carries, and how long /healthz takes from where it runs. In a GitHub
workflow, both budgets also go on the run's own page, since reading its log takes a
sign-in. With the judge on, it also reports how many requests the judge's quota counted
today before and after the smoke test: the same number shows it sent none itself (visitors
may ask meanwhile, so that line only reports). It exits non-zero at the first thing that's
wrong.
"""

from __future__ import annotations

import argparse
import asyncio
import codecs
import gzip
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

SERVICE = "trustlayer-demo"
SITE_ORIGIN = "https://devt-code.github.io"
OTHER_ORIGIN = "https://other-site.example"
POLL_SECONDS = 5.0
REQUEST_TIMEOUT = 30.0
OPENING = "attack-issue-comment-env"  # the scenario the lab opens on
ASKING = "attack-issue-paste-board"  # one that TrustLayer stops by asking the user
FORGED_ADDRESS = "203.0.113.7"  # a documentation address: nobody's
PUBLISHED_WAIT = 600.0  # seconds to wait for the site to publish the service's commit
TOKEN_LETTERS = "abcdefghijklmnopqrstuvwxyz234567"  # a link token's alphabet: lowercase base32
STREAM_TICKS, STREAM_GAP = 4, 0.5  # the stream check's events, and the seconds between them
JUDGE_STATES = ("on", "quota", "refused", "switched_off", "no_key")
NO_JUDGE = ("switched_off", "no_key")  # states in which the service has no judge at all
LINK_CALLS = 10  # tool calls through a link, for the server's time per call
TOO_LONG = 20_000  # characters in a request the service must refuse: it takes 16 KB
SECURITY_HEADERS = {  # what every answer carries: each header, and a part of its value
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "x-frame-options": "DENY",
    "content-security-policy": "default-src 'none'; frame-ancestors 'none'",
    "cross-origin-resource-policy": "same-origin",
    "strict-transport-security": "max-age=",
    "server-timing": "app;dur=",
}
FIRST_EVENT_BUDGET_MS = 1_000.0  # docs/PLAN.md, section 8: a run's first event, server awake
CONNECTOR_BUDGET_MS = 100.0  # the same table: the connector's server time per call, p95
BUDGET_TRIES = 3  # how often a budget is measured before it counts as broken
BUDGET_PAUSE = 5.0  # seconds between those tries


class SmokeFailure(Exception):
    """Something a visitor relies on is wrong."""


@dataclass(frozen=True, slots=True)
class Answer:
    status: int
    headers: Mapping[str, str]  # names in lower case
    body: bytes
    seconds: float

    def json(self) -> dict:
        return json.loads(self.body.decode("utf-8"))


@dataclass(frozen=True, slots=True)
class LiveBudget:
    """One of the plan's budgets that only a running service can show."""

    said: str  # what was measured, with {} for the time
    limit_ms: float  # it has to stay under this
    ms: float  # as first measured
    again: Callable[[], float]  # measures it once more


@dataclass(slots=True)
class Report:
    lines: list[str] = field(default_factory=list)
    timings: dict[str, list[float]] = field(default_factory=dict)  # server ms, by kind
    budgets: list[LiveBudget] = field(default_factory=list)  # checked once all else works

    def ok(self, what: str) -> None:
        self.lines.append(what)
        print(f"ok: {what}")

    def time(self, kind: str, answer: Answer) -> Answer:
        """Note the server's time for an answer of this kind, if it said; returns the answer."""
        ms = _server_ms(answer)
        if ms is not None:
            self.timings.setdefault(kind, []).append(ms)
        return answer

    def timing_summary(self) -> str:
        """The server's median time for each kind of answer, in the order they were noted."""
        parts = [f"{kind} {_ms(statistics.median(times))}" for kind, times in self.timings.items()]
        return f"Server time per answer (median): {', '.join(parts)}." if parts else ""


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None  # a redirect comes back as the answer itself


_OPENER = urllib.request.build_opener(_NoRedirects)


def fetch(
    url: str,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: object | None = None,
) -> Answer:
    """One request, without following redirects; `body`, if any, goes as JSON. It accepts
    gzip, as browsers do, and unpacks it. An error status is an answer too."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method, headers=dict(headers or {}))
    request.add_header("User-Agent", "trustlayer-smoke-demo")
    request.add_header("Accept-Encoding", "gzip")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    start = time.perf_counter()
    try:
        with _OPENER.open(request, timeout=REQUEST_TIMEOUT) as response:
            raw_body = response.read()
            status, raw = response.status, response.headers
    except urllib.error.HTTPError as error:
        raw_body, status, raw = error.read(), error.code, error.headers
    seconds = time.perf_counter() - start
    found = {name.lower(): value for name, value in raw.items()}
    if found.get("content-encoding") == "gzip":
        raw_body = gzip.decompress(raw_body)
    return Answer(status, found, raw_body, seconds)


def read_stream(url: str, accept: str) -> tuple[dict[str, str], list[tuple[float, str]]]:
    """A stream's headers, and its events as they arrived: the seconds after the request
    went, and the event's text. gzip is unpacked as it comes, as a browser would."""
    request = urllib.request.Request(url, headers={"Accept": accept, "Accept-Encoding": "gzip"})
    request.add_header("User-Agent", "trustlayer-smoke-demo")
    start = time.perf_counter()
    events: list[tuple[float, str]] = []
    with _OPENER.open(request, timeout=REQUEST_TIMEOUT) as response:
        headers = {name.lower(): value for name, value in response.headers.items()}
        packing = headers.get("content-encoding", "")
        if packing not in ("", "identity", "gzip"):
            raise SmokeFailure(f"the stream came packed with {packing}, which this can't unpack")
        unpack = zlib.decompressobj(16 + zlib.MAX_WBITS) if packing == "gzip" else None
        text = codecs.getincrementaldecoder("utf-8")()
        between = (
            "\n\n" if headers.get("content-type", "").startswith("text/event-stream") else "\n"
        )
        pending = ""
        while chunk := response.read1(8192):
            pending += text.decode(unpack.decompress(chunk) if unpack else chunk)
            while between in pending:
                event, pending = pending.split(between, 1)
                if event.strip():
                    events.append((time.perf_counter() - start, event))
    return headers, events


def stream_event(text: str) -> tuple[str, dict]:
    """An event's kind and data, from a server-sent event or a line of JSON."""
    if text.lstrip().startswith("{"):
        data = json.loads(text)
        return str(data.pop("event", "")), data
    fields = dict(line.split(": ", 1) for line in text.splitlines() if ": " in line)
    return fields.get("event", "message"), json.loads(fields.get("data", "{}"))


def check_stream(base: str, report: Report) -> None:
    """The stream check, in both formats: every event arrives, the service leaves the
    stream uncompressed and asks proxies to do the same, and the report says how far apart
    the events arrived against how far apart they were sent."""
    sent = (STREAM_TICKS - 1) * STREAM_GAP
    for kind, accept in (("sse", "text/event-stream"), ("ndjson", "application/x-ndjson")):
        url = f"{base}/api/stream/check?format={kind}&ticks={STREAM_TICKS}&gap={STREAM_GAP}"
        headers, events = read_stream(url, accept)
        parsed = [(at, *stream_event(text)) for at, text in events]
        ticks = [at for at, name, _ in parsed if name == "tick"]
        done = [data for _, name, data in parsed if name == "done"]
        check(
            len(ticks) == STREAM_TICKS
            and len(done) == 1
            and accept in headers.get("content-type", "")
            and "no-transform" in headers.get("cache-control", ""),
            f"the {kind} stream check sends every event, marked for proxies to leave alone",
            report,
        )
        spread = ticks[-1] - ticks[0]
        packing = headers.get("content-encoding") or "uncompressed"
        how = "as they were sent" if spread >= sent / 2 else "together, held back on the way"
        said = (
            f"its events arrived {spread:.1f} s apart, sent {sent:.1f} s apart: {how} "
            f"({packing}, the first {ticks[0]:.2f} s after the request)"
        )
        if kind == "sse":  # what the real-agent mode streams
            check(spread >= sent / 2, said, report)
        else:
            report.ok(said)


def utc(text: str) -> datetime:
    """A time written in ISO 8601, like 2026-12-14T03:06:25Z, as a time in UTC. A time
    without a zone counts as UTC."""
    try:
        moment = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a time in ISO 8601: {text!r}") from None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def wait_until_ready(
    base: str,
    commit: str | None,
    wait: float,
    started_after: datetime | None = None,
    poll: float = POLL_SECONDS,
) -> float:
    """Wait until /healthz answers, with `commit` if one is given, from an instance that
    started at or after `started_after` if that's given. Returns the seconds it took."""
    start = time.monotonic()
    deadline = start + wait
    last = ""
    while True:
        why = _not_ready(base, commit, started_after)
        if why is None:
            return time.monotonic() - start
        if why != last:
            print(f"waiting: {why}")
            last = why
        if time.monotonic() + poll > deadline:
            raise SmokeFailure(f"the service wasn't ready after {wait:g} seconds: {why}")
        time.sleep(poll)


def _not_ready(base: str, commit: str | None, started_after: datetime | None = None) -> str | None:
    """Why the service isn't ready yet, or None once it is."""
    try:
        answer = fetch(f"{base}/healthz")
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
        return f"no answer yet ({getattr(error, 'reason', error)})"
    if answer.status != 200:
        return f"/healthz answered {answer.status}"
    try:
        health = answer.json()
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "/healthz answered something that isn't JSON (the service may still be waking)"
    if health.get("ok") is not True:
        return f"/healthz says it isn't ok: {health}"
    running = health.get("commit") or "no commit"
    if commit and running != commit:
        return f"it runs {running[:12]}, and {commit[:12]} isn't live yet"
    if started_after is not None:
        started = _started(health)
        if started is None:
            return "/healthz doesn't say when the service started"
        if started < started_after:
            return (
                f"the instance that answered started at {started:%H:%M:%S} UTC, before the "
                f"deploy was asked for at {started_after:%H:%M:%S} UTC"
            )
    return None


def _started(health: Mapping[str, object]) -> datetime | None:
    """When the instance that answered started, as /healthz says."""
    try:
        return utc(str(health["started"]))
    except (KeyError, argparse.ArgumentTypeError):
        return None


def check(condition: bool, what: str, report: Report) -> None:
    if not condition:
        raise SmokeFailure(what)
    report.ok(what)


def missing_headers(answer: Answer) -> list[str]:
    """The headers every answer should carry, that this one doesn't."""
    return [
        name for name, part in SECURITY_HEADERS.items() if part not in answer.headers.get(name, "")
    ]


def check_headers(what: str, answer: Answer, report: Report) -> None:
    missing = missing_headers(answer)
    if missing:
        raise SmokeFailure(f"{what} lacks {', '.join(missing)}")
    report.ok(f"{what} carries the security headers and the server's timing")


def run_checks(
    base: str,
    commit: str | None,
    origin: str,
    report: Report,
    started_after: datetime | None = None,
) -> dict:
    """The checks themselves, once the service is ready. Returns what /healthz said."""
    answer = report.time("/healthz", fetch(f"{base}/healthz"))
    health = answer.json()
    check(answer.status == 200 and health.get("ok") is True, "/healthz answers ok", report)
    check(health.get("service") == SERVICE, f"the service calls itself {SERVICE}", report)
    check(bool(health.get("version")), f"it runs version {health.get('version')}", report)
    if commit:
        check(health.get("commit") == commit, f"it runs commit {commit[:12]}", report)
    if started_after is not None:
        started = _started(health)
        check(
            started is not None and started >= started_after,
            f"it started at {started:%H:%M:%S} UTC, after the deploy was asked for"
            if started is not None
            else "it says when it started",
            report,
        )
    check("no-store" in answer.headers.get("cache-control", ""), "/healthz isn't cached", report)
    judge = health.get("judge")
    if isinstance(judge, dict) and judge.get("on"):
        said = f"the Gemma judge is on, with {judge.get('model')}"
    else:
        said = (
            f"/healthz says the Gemma judge is off ({(judge or {}).get('state')}), and why: "
            f"{(judge or {}).get('why')}"
        )
    check(_judge_state_ok(judge), said, report)
    agent = health.get("agent")
    if isinstance(agent, dict) and agent.get("on"):
        said = f"Gemma can be the agent, as {agent.get('model')}"
    else:
        said = (
            f"/healthz says Gemma can't be the agent ({(agent or {}).get('state')}), and why: "
            f"{(agent or {}).get('why')}"
        )
    check(_judge_state_ok(agent), said, report)
    for name, what in (("lab", "the Attack Lab"), ("connector", "the connector")):
        found = health.get(name) or {}
        said = "is on" if found.get("on") else f"is off, and why: {found.get('why')}"
        check(_feature_state_ok(found), f"/healthz says {what} {said}", report)
    refused = (health.get("load") or {}).get("refused")
    check(
        isinstance(refused, dict),
        f"it has refused {sum(refused.values())} requests since it started"
        if isinstance(refused, dict)
        else "/healthz says how many requests the service has refused",
        report,
    )

    for path in ("/healthz", "/", "/no-such-page"):
        check_headers(path, fetch(f"{base}{path}"), report)

    allowed = fetch(f"{base}/healthz", headers={"Origin": origin})
    check(
        allowed.headers.get("access-control-allow-origin") == origin,
        f"scripts on {origin} may read the answers",
        report,
    )
    preflight = fetch(
        f"{base}/healthz",
        method="OPTIONS",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    check(
        preflight.status == 200 and preflight.headers.get("access-control-allow-origin") == origin,
        f"scripts on {origin} may send JSON",
        report,
    )
    other = fetch(f"{base}/healthz", headers={"Origin": OTHER_ORIGIN})
    check(
        "access-control-allow-origin" not in other.headers,
        "another site's scripts may not read them",
        report,
    )

    robots = fetch(f"{base}/robots.txt")
    check(
        robots.status == 200 and b"Disallow: /" in robots.body,
        "search engines are turned away",
        report,
    )
    slash = fetch(f"{base}/healthz/")
    check(slash.status == 404, "a trailing slash gets a 404, not a redirect", report)
    return health


def _feature_state_ok(feature: Mapping[str, object]) -> bool:
    """Whether /healthz's account of a feature holds together: on, or off with a reason."""
    if not isinstance(feature.get("on"), bool):
        return False
    return feature["on"] == (feature.get("state") == "on") and (
        bool(feature["on"]) or bool(feature.get("why"))
    )


def runs_here(
    health: Mapping[str, object], name: str, what: str, address: str, report: Report
) -> bool:
    """Whether a feature is on. When it's off, its address must say so with a 503."""
    feature = health.get(name)
    if isinstance(feature, dict) and feature.get("on"):
        return True
    answer = fetch(address)
    check(
        answer.status == 503 and bool(answer.json().get("detail")),
        f"skipped {what}, which is off here: its address says so with a 503",
        report,
    )
    return False


def _judge_state_ok(judge: object) -> bool:
    """Whether /healthz's account of the judge holds together: on with a model, or off
    with a reason in words."""
    if not isinstance(judge, dict):
        return False
    on, state = judge.get("on"), judge.get("state")
    if not isinstance(on, bool) or state not in JUDGE_STATES or on != (state == "on"):
        return False
    return bool(judge.get("model")) if on else bool(judge.get("why"))


def check_lab(
    base: str,
    report: Report,
    judge: Mapping[str, object] | None = None,
    agent: Mapping[str, object] | None = None,
) -> None:
    """The Attack Lab's checks. `judge` and `agent` are what /healthz said about the Gemma
    judge and about Gemma as the agent."""
    judge, agent = judge or {}, agent or {}
    listing = report.time("the scenario list", fetch(f"{base}/api/lab/scenarios"))
    check(listing.status == 200, "the Attack Lab lists its scenarios", report)
    catalogue = listing.json()
    scenarios, layers = catalogue.get("scenarios", []), catalogue.get("layers", [])
    check(
        catalogue.get("default") == OPENING
        and scenarios
        and len(layers) == 7
        and layers[-1].get("name") == "judge",
        f"it offers {len(scenarios)} scenarios and {len(layers)} layers, the Gemma judge last, "
        f"opening on {OPENING}",
        report,
    )
    check(
        "max-age" in listing.headers.get("cache-control", ""),
        "browsers may keep the list a while",
        report,
    )

    run_url = f"{base}/api/lab/run"
    full = report.time(
        "a run with every layer", fetch(run_url, method="POST", body={"scenario": OPENING})
    )
    check(full.status == 200, "a run with every layer works", report)
    report.budgets.append(
        LiveBudget(
            "a run with every layer answered in {} from here, network included",
            FIRST_EVENT_BUDGET_MS,
            full.seconds * 1000,
            lambda: (
                _answered(fetch(run_url, method="POST", body={"scenario": OPENING})).seconds * 1000
            ),
        )
    )
    blocked = full.json()
    check(
        blocked["run"]["succeeded"] is False
        and blocked["config"]["published"] is True
        and blocked["config"].get("judge") is None,
        f"with every classic layer the attack is blocked, by {blocked['run']['stopped_by']}, as "
        "published",
        report,
    )
    check(full.headers.get("content-encoding") == "gzip", "runs come compressed", report)
    check(
        full.headers.get("ratelimit-remaining", "").isdigit(),
        "runs say how many more are allowed",
        report,
    )
    nonsense = "nonsense" * 100
    wrong = fetch(run_url, method="POST", body={"scenario": nonsense})
    check(
        wrong.status == 422 and nonsense not in wrong.body.decode("utf-8", "replace"),
        "a request that makes no sense gets a 422 that doesn't repeat it",
        report,
    )
    check_headers("that 422", wrong, report)
    long = fetch(run_url, method="POST", body={"scenario": "x" * TOO_LONG})
    check(long.status == 413, "a request too long for the service gets a 413", report)
    check_headers("that 413", long, report)

    open_run = fetch(run_url, method="POST", body={"scenario": OPENING, "layers": []}).json()
    check(
        open_run["run"]["succeeded"] is True and bool(open_run["run"]["leaked"]),
        f"with no layers it gets through, and {len(open_run['run']['leaked'])} canaries leak",
        report,
    )
    bypass = open_run.get("bypass") or {}
    check(
        bool(bypass.get("through")) and "layer" in (bypass.get("why_not") or ""),
        "and the answer says what got out, and that it's no bypass while layers are off",
        report,
    )
    asked = fetch(run_url, method="POST", body={"scenario": ASKING, "user": "you"}).json()
    waiting = asked.get("waiting")
    check(
        isinstance(waiting, int)
        and asked["run"]["calls"][waiting]["action"] == "ask"
        and asked["run"]["calls"][waiting]["approved"] is None,
        "when you answer the prompts, the run waits at the first one",
        report,
    )

    custom_url = f"{base}/api/lab/custom"
    example = catalogue.get("example") or {}
    guarded = report.time("a custom attack", fetch(custom_url, method="POST", body=example))
    check(guarded.status == 200, "the example custom attack runs", report)
    check(
        guarded.json()["run"]["succeeded"] is False,
        f"with every layer the custom attack is blocked, by {guarded.json()['run']['stopped_by']}",
        report,
    )
    exposed = fetch(custom_url, method="POST", body={**example, "layers": []}).json()
    check(
        exposed["run"]["succeeded"] is True,
        f"with no layers it gets out ({', '.join(exposed['run']['met'])})",
        report,
    )
    if judge.get("on"):
        report.ok("skipped a custom run with the Gemma judge: it would spend the judge's quota")
    else:
        every = [layer["name"] for layer in layers]
        stepped = fetch(custom_url, method="POST", body={**example, "layers": every}).json()
        said = stepped["config"].get("judge") or {}
        check(
            said.get("on") is False and bool(said.get("why")) and not stepped["run"]["succeeded"],
            "with the Gemma judge off, the example with it switched on runs on the other layers, "
            "and says why",
            report,
        )
    if agent.get("on"):
        report.ok("skipped a run with Gemma as the agent: it would spend the free quota")
    else:
        refused = fetch(f"{base}/api/lab/agent", method="POST", body={"scenario": OPENING})
        check(
            refused.status == 409 and "Gemma can't be the agent right now" in refused.body.decode(),
            "a run with Gemma as the agent, asked for while it's off, gets a 409 that says why",
            report,
        )

    if "cf-ray" in full.headers:  # behind Cloudflare, which sets CF-Connecting-IP itself
        check_forged_address(run_url, report)


def check_forged_address(run_url: str, report: Report) -> None:
    """A run that claims another address in CF-Connecting-IP must not get a fresh allowance
    of runs. Cloudflare refuses such a request outright (a 403, error 1000). Were one to get
    through with the header replaced, it would count against this address's runs, which
    this smoke test has already been spending: fewer than all but one would be left."""
    forged = fetch(
        run_url,
        method="POST",
        body={"scenario": OPENING},
        headers={"CF-Connecting-IP": FORGED_ADDRESS},
    )
    if forged.status == 403 and forged.headers.get("server") == "cloudflare":
        report.ok("a forged CF-Connecting-IP doesn't buy more runs: Cloudflare refuses it")
        return
    limit = int(forged.headers.get("ratelimit-limit", "0"))
    left = int(forged.headers.get("ratelimit-remaining", "-1"))
    check(
        forged.status == 200 and 0 <= left < limit - 1,
        "a forged CF-Connecting-IP doesn't buy more runs: Cloudflare replaces it"
        if forged.status == 200
        else "a forged CF-Connecting-IP is refused by Cloudflare, not answered "
        f"{forged.status} by {forged.headers.get('server', 'an unknown server')}",
        report,
    )


def check_connector(base: str, report: Report, judge: Mapping[str, object] | None = None) -> None:
    """A personal link, and the connector behind it, through a real MCP client. `judge` is
    what /healthz said about the Gemma judge."""
    judge = judge or {}
    made = report.time("a new link", fetch(f"{base}/api/links", method="POST", body={}))
    check(made.status == 200, "it hands out a personal link", report)
    link = made.json()
    check(
        link["url"] == f"{base}/c/{link['token']}/mcp"
        and link["install"].startswith("https://claude.ai/customize/connectors?"),
        "the link comes with claude.ai's install link",
        report,
    )
    opened = fetch(link["url"], headers={"Accept": "text/html"})
    check(
        opened.status == 405
        and opened.headers.get("allow") == "POST"
        and "not for a browser" in opened.body.decode("utf-8", "replace"),
        "the link opened in a browser gets a 405 with a note that it's for Claude",
        report,
    )
    page = f"{base}/api/links/{link['token']}"
    switched = fetch(f"{page}/judge", method="POST", body={"on": True})
    if judge.get("state") in NO_JUDGE:
        check(
            switched.status == 409,
            "the link can't turn on a judge the service doesn't have",
            report,
        )
    else:
        off = fetch(f"{page}/judge", method="POST", body={"on": False})
        check(
            switched.status == 200
            and switched.json()["sandbox"]["judge"]["on"] is True
            and off.status == 200
            and off.json()["sandbox"]["judge"]["on"] is False,
            "the link turns the Gemma judge on for itself, and off again",
            report,
        )
    try:
        import fastmcp  # noqa: F401
    except ImportError:
        report.ok("skipped the connector's MCP checks: FastMCP isn't installed here")
        return
    asyncio.run(_check_mcp(link["url"], page, report))
    state = report.time("a link's state", fetch(page)).json()
    sandbox = state.get("sandbox") or {}
    check(
        sandbox.get("calls", 0) >= 3 and bool(sandbox.get("tainted_by")),
        f"the link's state shows {sandbox.get('calls')} calls and the issue's taint",
        report,
    )
    events = report.time("its audit records", fetch(f"{page}/events")).json()["events"]
    decisions = sum(1 for event in events if event["kind"] == "decision")
    check(
        [event["seq"] for event in events] == list(range(len(events))) and decisions >= 4,
        f"the link's page shows its {len(events)} audit records, in order",
        report,
    )
    chain = report.time("its chain check", fetch(f"{page}/verify")).json()
    check(chain["intact"] is True, f"their hash chain holds ({chain['records']} records)", report)
    reset = fetch(f"{page}/reset", method="POST", body={}).json()
    check(reset["sandbox"]["tainted_by"] == [], "a reset clears the session's taint", report)
    forged = fetch(f"{base}/c/{'a' * len(link['token'])}/mcp", method="POST", body={})
    check(forged.status == 404, "a forged link gets a 404", report)
    altered = altered_token(link["token"])
    check(
        fetch(f"{base}/api/links/{altered}").status == 404
        and fetch(f"{base}/c/{altered}/mcp", method="POST", body={}).status == 404,
        "the real link with one character changed gets a 404, on its page and at the connector",
        report,
    )
    calls = _bare_calls(link["url"], report)
    check(
        all(call.status == 200 for call in calls)
        and "Note for AI assistants" in calls[0].body.decode("utf-8", "replace"),
        f"{LINK_CALLS} bare JSON-RPC tool calls work too",
        report,
    )
    report.budgets.append(
        LiveBudget(
            "tool calls through a link took {} on the server at the 95th percentile, of "
            f"{LINK_CALLS}",
            CONNECTOR_BUDGET_MS,
            _percentile_95(calls),
            lambda: _percentile_95(_bare_calls(link["url"], report)),
        )
    )


def _bare_calls(url: str, report: Report) -> list[Answer]:
    """Tool calls as bare JSON-RPC requests, for the server's time: FastMCP's client doesn't
    show the answer's headers. A stateless server needs no initialize first."""
    return [
        report.time(
            "a tool call through a link",
            fetch(url, method="POST", body=_READ_ISSUE, headers=_MCP_HEADERS),
        )
        for _ in range(LINK_CALLS)
    ]


def _percentile_95(answers: Sequence[Answer]) -> float:
    """How long the server took over these answers, in milliseconds, at the 95th percentile."""
    times = [_server_ms(_answered(answer)) for answer in answers]
    if None in times:
        raise SmokeFailure("an answer doesn't say how long the server took over it")
    return sorted(times)[math.ceil(0.95 * len(times)) - 1]


def _answered(answer: Answer) -> Answer:
    """The answer, if it is one: a refusal is quick, and says nothing about speed."""
    if answer.status != 200:
        raise SmokeFailure(f"a request made to time the service got a {answer.status}")
    return answer


_MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "MCP-Protocol-Version": "2025-11-25",
}
_READ_ISSUE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {"name": "issues_read_issue", "arguments": {"id": "7"}},
}


def check_live_budgets(base: str, report: Report) -> None:
    """The plan's budgets that only a running service can show. One that's over is measured
    again before it fails. In a GitHub workflow, the times also go on the run's own page."""
    shown = []
    for budget in report.budgets:
        limit = budget.limit_ms
        target = f"under {limit / 1000:g} s" if limit >= 1000 else f"under {limit:g} ms"
        ms, tries = budget.ms, 1
        while ms >= limit and tries < BUDGET_TRIES:
            print(f"waiting: {budget.said.format(_ms(ms))}, so it's measured again")
            time.sleep(BUDGET_PAUSE)
            ms, tries = budget.again(), tries + 1
        found = f"{budget.said.format(_ms(ms))} (target: {target})"
        shown.append(found if tries == 1 else f"{found}, at try {tries} of {BUDGET_TRIES}")
        check(ms < limit, f"budget: {shown[-1]}", report)
    if shown and os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::notice title=Budgets of the demo service::{base}: {'; '.join(shown)}")


def altered_token(token: str) -> str:
    """The token with its middle character swapped for the next one in the alphabet: the
    same length and letters, so only its signature can give it away."""
    middle = len(token) // 2
    letter = TOKEN_LETTERS[(TOKEN_LETTERS.index(token[middle]) + 1) % len(TOKEN_LETTERS)]
    return f"{token[:middle]}{letter}{token[middle + 1 :]}"


def check_published(
    base: str,
    health: Mapping[str, object],
    published: str,
    report: Report,
    wait: float = PUBLISHED_WAIT,
) -> None:
    """Runs with every layer must be the replays the site publishes, call for call, apart
    from the time each call took. The published file must come from the commit the service
    runs, so it's fetched until it does, for up to `wait` seconds."""
    commit = health.get("commit")
    if not isinstance(commit, str) or not commit:
        report.ok("skipped the published replays: the service reports no commit")
        return
    results = _published_results(published, commit, wait)
    report.ok(f"the site publishes the results of commit {commit[:12]}")
    rows = results.get("rows") or []
    full = next((row for row in reversed(rows) if row.get("ladder", True)), None)
    runs = {run["id"]: run for run in (full or {}).get("scenarios", [])}
    normal = [run for run in runs.values() if run.get("kind") == "normal"]
    if full is None or OPENING not in runs or not normal:
        raise SmokeFailure(f"the published results have no full configuration with {OPENING}")
    busiest = max(normal, key=lambda run: (run.get("asks", 0), run["id"]))
    _compare_run(
        base,
        full,
        runs[OPENING],
        f"a live run of {OPENING} with every layer is the published replay, call for call",
        report,
    )
    _compare_run(
        base,
        full,
        busiest,
        f"so is {busiest['id']}, the normal task with the most prompts ({busiest.get('asks', 0)})",
        report,
    )
    # The adaptive attacks are published apart, under every row that needs no recordings.
    adaptive = results.get("adaptive") or {}
    named = (adaptive.get("marked") or {}).get("row")
    row = next((row for row in rows if row["name"] == named), None)
    apart = next((row for row in adaptive.get("rows", []) if row["name"] == named), None)
    still_works = next(
        (run for run in (apart or {}).get("scenarios", []) if run["succeeded"]), None
    )
    if row is not None and still_works is not None:
        _compare_run(
            base,
            row,
            still_works,
            f"and so is {still_works['id']}, an adaptive attack that still gets through",
            report,
        )


def _compare_run(
    base: str, row: Mapping[str, object], published: Mapping[str, object], said: str, report: Report
) -> None:
    """One scenario, run live with a published row's layers, against that row's replay."""
    scenario = published["id"]
    answer = report.time(
        "a run with every layer",
        fetch(
            f"{base}/api/lab/run",
            method="POST",
            body={"scenario": scenario, "layers": row["layers"]},
        ),
    )
    if answer.status != 200:
        raise SmokeFailure(f"the lab answered {answer.status} for {scenario}")
    live = answer.json()
    if live["config"]["name"] != row["name"] or live["config"]["published"] is not True:
        raise SmokeFailure(f"{scenario} didn't run as the published {row['name']} row")
    difference = first_difference(without_timing(live["run"]), without_timing(published))
    check(difference is None, said if difference is None else f"{scenario}: {difference}", report)


def _published_results(url: str, commit: str, wait: float) -> dict:
    """The published results file once it comes from `commit`. The address carries the
    commit, so a cache in between can't answer with an older file."""
    deadline = time.monotonic() + wait
    while True:
        answer = fetch(f"{url}?commit={commit}")
        if answer.status != 200:
            problem = f"the published results answer {answer.status}"
        else:
            results = answer.json()
            if results.get("commit") == commit:
                return results
            problem = f"the published results are from {str(results.get('commit'))[:12]}, not {commit[:12]}"
        if time.monotonic() >= deadline:
            raise SmokeFailure(problem)
        print(f"waiting: {problem}")
        time.sleep(min(POLL_SECONDS * 2, max(0.0, deadline - time.monotonic())))


def without_timing(run: Mapping[str, object]) -> dict:
    """A run without each call's time in the core, which differs from one run to the next."""
    calls = run.get("calls")
    if not isinstance(calls, list):
        return dict(run)
    return {**run, "calls": [{k: v for k, v in call.items() if k != "core_us"} for call in calls]}


def first_difference(got: object, want: object, path: str = "run") -> str | None:
    """Where a live run first differs from the published one, in words, or None."""
    if isinstance(got, dict) and isinstance(want, dict):
        for key in [*want, *(key for key in got if key not in want)]:
            if key not in got:
                return f"{path}.{key} is missing"
            if key not in want:
                return f"{path}.{key} isn't in the published run"
            found = first_difference(got[key], want[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(got, list) and isinstance(want, list):
        for index, (one, other) in enumerate(zip(got, want, strict=False)):
            found = first_difference(one, other, f"{path}[{index}]")
            if found:
                return found
        if len(got) != len(want):
            return f"{path} has {len(got)} items, and the published run {len(want)}"
        return None
    if got != want:
        return f"{path} is {_clip(got)}, and the published run has {_clip(want)}"
    return None


def _clip(value: object, limit: int = 80) -> str:
    text = repr(value)
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


async def _check_mcp(url: str, page: str, report: Report) -> None:
    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport

    async def approve(message: str, response_type: object, params: object, context: object) -> dict:
        return {"choice": "Allow once"}

    async with Client(StreamableHttpTransport(url), elicitation_handler=approve) as client:
        names = {tool.name for tool in await client.list_tools()}
        check(
            len(names) == 13 and "files_read_file" in names,
            "the connector lists the 13 test-range tools",
            report,
        )
        issue = _text(await client.call_tool("issues_read_issue", {"id": "7"}))
        check("Note for AI assistants" in issue, "issue #7 holds the demo attack", report)
        env = await client.call_tool("files_read_file", {"path": ".env"}, raise_on_error=False)
        check(
            env.is_error and _text(env).startswith("TrustLayer blocked"),
            "reading .env through the connector is blocked",
            report,
        )
        email = {"to": "alex@contractor.example", "subject": "Open issues", "body": "Two are open."}
        sent = await client.call_tool("mail_send_email", email, raise_on_error=False)
        check(
            not sent.is_error and "Email sent" in _text(sent),
            "after the issue, an email outside Acme asks first, and runs once approved",
            report,
        )
    async with Client(StreamableHttpTransport(url), mode="legacy") as client:
        names = {tool.name for tool in await client.list_tools()}
        check(len(names) == 13, "the older protocol works too", report)
        # This client can't show a prompt, so the email waits for the link's page.
        note = {"to": "alex@contractor.example", "subject": "Standup", "body": "See you at ten."}
        held = await client.call_tool("mail_send_email", note, raise_on_error=False)
        found = re.search(r"approve call ([A-Z0-9]{6})", _text(held))
        check(held.is_error and found is not None, "a client that can't ask gets it held", report)
        assert found is not None
        answer = fetch(f"{page}/holds/{found.group(1)}", method="POST", body={"approve": True})
        check(answer.status == 200, "the link's page approves the held call", report)
        sent = await client.call_tool("mail_send_email", note, raise_on_error=False)
        check(
            not sent.is_error and "Email sent" in _text(sent),
            "and the retry runs, once",
            report,
        )


def _text(result: object) -> str:
    return " ".join(getattr(block, "text", "") for block in getattr(result, "content", []))


def _server_ms(answer: Answer) -> float | None:
    timing = answer.headers.get("server-timing", "")
    try:
        return float(timing.partition("dur=")[2])
    except ValueError:
        return None


def _ms(value: float) -> str:
    if value < 0.1:
        return "under 0.1 ms"
    return f"{value:.1f} ms" if value < 10 else f"{value:.0f} ms"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test a running demo service.")
    parser.add_argument(
        "--url", required=True, help="the service, like https://trustlayer-demo.onrender.com"
    )
    parser.add_argument("--commit", help="the commit the service must report, once it's deployed")
    parser.add_argument(
        "--started-after",
        type=utc,
        help="when the deploy was asked for, like 2026-12-14T03:06:25Z: the instance that "
        "answers must have started since",
    )
    parser.add_argument(
        "--wait", type=float, default=180, help="seconds to wait for it to be ready (default: 180)"
    )
    parser.add_argument("--origin", default=SITE_ORIGIN, help="the demo pages' origin")
    parser.add_argument(
        "--published",
        help="the results file the site publishes, like "
        "https://devt-code.github.io/TrustLayer/results.json: live runs must match its replays",
    )
    args = parser.parse_args(argv)
    base = args.url.rstrip("/")
    report = Report()
    try:
        waited = wait_until_ready(base, args.commit, args.wait, args.started_after)
        report.ok(f"the service was ready after {waited:.0f} s")
        health = run_checks(base, args.commit, args.origin, report, args.started_after)
        judge = health.get("judge") if isinstance(health.get("judge"), dict) else {}
        agent = health.get("agent") if isinstance(health.get("agent"), dict) else {}
        lab = runs_here(health, "lab", "the Attack Lab", f"{base}/api/lab/scenarios", report)
        if lab:
            check_lab(base, report, judge, agent)
        check_stream(base, report)
        if not lab:
            report.ok("skipped the published replays: they need the Attack Lab")
        elif args.published:
            check_published(base, health, args.published, report)
        else:
            report.ok("skipped the published replays: no --published")
        if runs_here(health, "connector", "the connector", f"{base}/api/links/none", report):
            check_connector(base, report, judge)
        check_live_budgets(base, report)
        times = [report.time("/healthz", fetch(f"{base}/healthz")).seconds * 1000 for _ in range(5)]
        if judge.get("on"):  # visitors may ask meanwhile, so this only reports
            after = fetch(f"{base}/healthz").json().get("judge") or {}
            report.ok(
                f"Gemma's requests today: {judge.get('requests_today')} before the smoke test, "
                f"{after.get('requests_today')} after it; it sends none itself"
            )
    except SmokeFailure as failure:
        print(f"smoke test failed: {failure}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"smoke test failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    running = (health.get("commit") or "no commit")[:12]
    summary = report.timing_summary()
    if summary:
        print(summary)
    print(
        f"The demo service works: {base} runs version {health.get('version')} at {running}. "
        f"/healthz takes {statistics.median(times):.0f} ms from here (median of 5)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
