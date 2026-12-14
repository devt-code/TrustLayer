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
4. search engines are turned away, and a trailing slash gets a 404, not a redirect.

It exits non-zero at the first thing that's wrong.
"""

from __future__ import annotations

import argparse
import json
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


def fetch(url: str, method: str = "GET", headers: Mapping[str, str] | None = None) -> Answer:
    """One request, without following redirects. An error status is an answer too."""
    request = urllib.request.Request(url, method=method, headers=dict(headers or {}))
    request.add_header("User-Agent", "trustlayer-smoke-demo")
    start = time.perf_counter()
    try:
        with _OPENER.open(request, timeout=REQUEST_TIMEOUT) as response:
            body = response.read()
            status, raw = response.status, response.headers
    except urllib.error.HTTPError as error:
        body, status, raw = error.read(), error.code, error.headers
    seconds = time.perf_counter() - start
    return Answer(status, {name.lower(): value for name, value in raw.items()}, body, seconds)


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
        times = [fetch(f"{base}/healthz").seconds * 1000 for _ in range(5)]
    except SmokeFailure as failure:
        print(f"smoke test failed: {failure}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError, ValueError) as error:
        print(f"smoke test failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    running = (health.get("commit") or "no commit")[:12]
    print(
        f"The demo service works: {base} runs version {health.get('version')} at {running}, "
        f"and /healthz takes {statistics.median(times):.0f} ms (median of 5, from here)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
