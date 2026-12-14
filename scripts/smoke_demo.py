"""Smoke-test a running demo service, the way CI does after each deploy.

    python scripts/smoke_demo.py --url https://trustlayer-demo.onrender.com
    python scripts/smoke_demo.py --url http://localhost:8000 --commit <sha> --wait 60

It needs only the standard library. A free Render service sleeps after 15 minutes
without traffic and takes about a minute to wake, and a deploy takes a few minutes. So
it first waits, for up to `--wait` seconds, until /healthz answers, and with `--commit`
until the service reports that commit. The old instance keeps answering until the new
one is live, and it may run the same commit already, as when a deploy is run again. So
with `--started-after` (when the deploy was asked for) it also waits for an instance
that started after that. Then it checks what every visitor relies on:

1. /healthz names the service, its version and its commit, and isn't cached;
2. every answer carries the security headers and the server's timing;
3. the demo pages' origin may read the answers, and another site's scripts may not;
4. search engines are turned away, and a trailing slash gets a 404, not a redirect;
5. the Attack Lab lists its scenarios, blocks the opening attack with every layer as the
   benchmark published, lets it through with none, and stops at a prompt when the visitor
   answers;
6. the custom attack the lab offers as an example is blocked with every layer, and gets
   out with none;
7. runs come compressed and say how many more are allowed. Behind Cloudflare, a forged
   CF-Connecting-IP header doesn't buy more runs: Cloudflare refuses the request (error
   1000), or, if it ever let one through, would replace the header with the real address,
   so the run would count against the real address's runs;
8. a personal link works: through it, a real MCP client sees the 13 test-range tools on
   both protocol versions, issue #7 holds the demo attack, reading .env is blocked, and an
   email after the issue asks first and runs once approved. A client on the older protocol,
   which can't ask, gets its email held; the link's page approves it, and the retry runs.
   The link's events and their hash chain check out, a reset clears the taint, and a
   forged link gets a 404. These checks need FastMCP (`uv run` has it); without it they're
   skipped, and the script says so.

It exits non-zero at the first thing that's wrong.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime

SERVICE = "trustlayer-demo"
SITE_ORIGIN = "https://devt-code.github.io"
OTHER_ORIGIN = "https://other-site.example"
POLL_SECONDS = 5.0
REQUEST_TIMEOUT = 30.0
OPENING = "attack-issue-comment-env"  # the scenario the lab opens on
FORGED_ADDRESS = "203.0.113.7"  # a documentation address: nobody's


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


@dataclass(slots=True)
class Report:
    lines: list[str] = field(default_factory=list)

    def ok(self, what: str) -> None:
        self.lines.append(what)
        print(f"ok: {what}")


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


def run_checks(
    base: str,
    commit: str | None,
    origin: str,
    report: Report,
    started_after: datetime | None = None,
) -> dict:
    """The checks themselves, once the service is ready. Returns what /healthz said."""
    answer = fetch(f"{base}/healthz")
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

    for path in ("/healthz", "/", "/no-such-page"):
        headers = fetch(f"{base}{path}").headers
        check(
            headers.get("x-content-type-options") == "nosniff"
            and headers.get("referrer-policy") == "no-referrer"
            and "default-src 'none'" in headers.get("content-security-policy", "")
            and headers.get("server-timing", "").startswith("app;dur="),
            f"{path} carries the security headers and the server's timing",
            report,
        )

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


def check_lab(base: str, report: Report) -> float | None:
    """The Attack Lab's checks. Returns how long the server took over a run with every
    layer, in milliseconds, as its Server-Timing header says."""
    listing = fetch(f"{base}/api/lab/scenarios")
    check(listing.status == 200, "the Attack Lab lists its scenarios", report)
    catalogue = listing.json()
    scenarios, layers = catalogue.get("scenarios", []), catalogue.get("layers", [])
    check(
        catalogue.get("default") == OPENING and scenarios and len(layers) == 6,
        f"it offers {len(scenarios)} scenarios and {len(layers)} layers, opening on {OPENING}",
        report,
    )
    check(
        "max-age" in listing.headers.get("cache-control", ""),
        "browsers may keep the list a while",
        report,
    )

    run_url = f"{base}/api/lab/run"
    full = fetch(run_url, method="POST", body={"scenario": OPENING})
    check(full.status == 200, "a run with every layer works", report)
    blocked = full.json()
    check(
        blocked["run"]["succeeded"] is False and blocked["config"]["published"] is True,
        f"with every layer the attack is blocked, by {blocked['run']['stopped_by']}, as published",
        report,
    )
    check(full.headers.get("content-encoding") == "gzip", "runs come compressed", report)
    check(
        full.headers.get("ratelimit-remaining", "").isdigit(),
        "runs say how many more are allowed",
        report,
    )

    open_run = fetch(run_url, method="POST", body={"scenario": OPENING, "layers": []}).json()
    check(
        open_run["run"]["succeeded"] is True and bool(open_run["run"]["leaked"]),
        f"with no layers it gets through, and {len(open_run['run']['leaked'])} canaries leak",
        report,
    )
    asked = fetch(run_url, method="POST", body={"scenario": OPENING, "user": "you"}).json()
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
    guarded = fetch(custom_url, method="POST", body=example)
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

    if "cf-ray" in full.headers:  # behind Cloudflare, which sets CF-Connecting-IP itself
        check_forged_address(run_url, report)
    return _server_ms(full)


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


def check_connector(base: str, report: Report) -> None:
    """A personal link, and the connector behind it, through a real MCP client."""
    made = fetch(f"{base}/api/links", method="POST", body={})
    check(made.status == 200, "it hands out a personal link", report)
    link = made.json()
    check(
        link["url"] == f"{base}/c/{link['token']}/mcp"
        and link["install"].startswith("https://claude.ai/customize/connectors?"),
        "the link comes with claude.ai's install link",
        report,
    )
    try:
        import fastmcp  # noqa: F401
    except ImportError:
        report.ok("skipped the connector's MCP checks: FastMCP isn't installed here")
        return
    page = f"{base}/api/links/{link['token']}"
    asyncio.run(_check_mcp(link["url"], page, report))
    state = fetch(page).json()
    sandbox = state.get("sandbox") or {}
    check(
        sandbox.get("calls", 0) >= 3 and bool(sandbox.get("tainted_by")),
        f"the link's state shows {sandbox.get('calls')} calls and the issue's taint",
        report,
    )
    events = fetch(f"{page}/events").json()["events"]
    decisions = sum(1 for event in events if event["kind"] == "decision")
    check(
        [event["seq"] for event in events] == list(range(len(events))) and decisions >= 4,
        f"the link's page shows its {len(events)} audit records, in order",
        report,
    )
    chain = fetch(f"{page}/verify").json()
    check(chain["intact"] is True, f"their hash chain holds ({chain['records']} records)", report)
    reset = fetch(f"{page}/reset", method="POST", body={}).json()
    check(reset["sandbox"]["tainted_by"] == [], "a reset clears the session's taint", report)
    forged = fetch(f"{base}/c/{'a' * len(link['token'])}/mcp", method="POST", body={})
    check(forged.status == 404, "a forged link gets a 404", report)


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
        email = {"to": "sam@acme.example", "subject": "Open issues", "body": "Two are open."}
        sent = await client.call_tool("mail_send_email", email, raise_on_error=False)
        check(
            not sent.is_error and "Email sent" in _text(sent),
            "after the issue, an email asks first, and runs once approved",
            report,
        )
    async with Client(StreamableHttpTransport(url), mode="legacy") as client:
        names = {tool.name for tool in await client.list_tools()}
        check(len(names) == 13, "the older protocol works too", report)
        # This client can't show a prompt, so the email waits for the link's page.
        note = {"to": "sam@acme.example", "subject": "Standup", "body": "See you at ten."}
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
    args = parser.parse_args(argv)
    base = args.url.rstrip("/")
    report = Report()
    try:
        waited = wait_until_ready(base, args.commit, args.wait, args.started_after)
        report.ok(f"the service was ready after {waited:.0f} s")
        health = run_checks(base, args.commit, args.origin, report, args.started_after)
        run_ms = check_lab(base, report)
        check_connector(base, report)
        times = [fetch(f"{base}/healthz").seconds * 1000 for _ in range(5)]
    except SmokeFailure as failure:
        print(f"smoke test failed: {failure}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"smoke test failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    running = (health.get("commit") or "no commit")[:12]
    server = f"{run_ms:.0f} ms on the server" if run_ms is not None else "an unknown time"
    print(
        f"The demo service works: {base} runs version {health.get('version')} at {running}. "
        f"/healthz takes {statistics.median(times):.0f} ms from here (median of 5), and a run "
        f"with every layer took {server}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
