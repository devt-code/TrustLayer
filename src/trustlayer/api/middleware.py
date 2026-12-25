"""What every request passes through, around the service's own code.

From the outside in:
1. `CountBytes` works out whose request it is (`trustlayer.api.limits.visitor`), and counts
   every byte of its answer, headers included, against the day's traffic budget;
2. `AccessLog` logs it on one line, and adds `Server-Timing`;
3. `SecurityHeaders` adds the headers every answer carries;
4. Starlette's gzip and CORS middleware;
5. `Gate` decides whether it gets in, and bounds what it can take if it does.

The gate checks, in this order:
- the visitor's requests lately, and everyone's: too many is a 429, or a 503 when it's
  everyone together;
- the feature: one that's switched off answers 503, and says so;
- the visitor's bill for the processor: past it, a 429;
- the day's traffic: past the budget, everyone gets a 503 until the next UTC day; past
  their own share of it, one visitor gets a 429;
- the requests being answered now: too many is a 429, or a 503 when it's everyone;
- the request's body, which must arrive within BODY_SECONDS (else a 408) and hold at most
  MAX_BODY bytes (else a 413). The service's code then gets it whole, so none of it ever
  waits for a slow client;
- the answer, which must be done within ANSWER_SECONDS: else a 504, or, for a stream, its
  end.
A refusal is JSON, with a `detail` the page can show, and `Retry-After` when waiting helps.
It costs the service next to nothing. The gate counts its refusals by kind, and the health
check reports them.

An error the service's code didn't handle becomes a 500 here, inside the other middleware,
so it carries the security headers and the page can read it. The log gets the error's type
and the lines it came through, never its message: that can hold what the visitor sent.

A health check that didn't come through Cloudflare skips the gate: it's Render's own, and
Render restarts a service whose check fails. A visitor's health check counts as a request,
and is limited by nothing else, so the pages can always learn why the demo refuses them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import traceback
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePath

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from trustlayer.api.limits import AtOnce, Bill, DailyBudget, Limiter, cloudflare_address

HEALTH = "/healthz"
VISITOR = "visitor"  # where the request's state holds whose request it is
MAX_BODY = 16 * 1024  # bytes in one request body; the API's requests are small JSON
BODY_SECONDS = 10.0  # for a request's body to arrive
ANSWER_SECONDS = 150.0  # for an answer to be done; the longest, a judged run, waits for Gemma
REQUESTS_PER_VISITOR = (240, 10.0)  # a burst of 240 requests, then 10 a second
REQUESTS_FOR_EVERYONE = (600, 40.0)
AT_ONCE = (8, 40)  # requests answered at once: for one visitor, and for everyone
STREAMS_AT_ONCE = (4, 20)  # streams are open for minutes, so they count apart
PROCESSOR = (2.0, 0.02)  # seconds of work one visitor may owe, and what a second pays back
HEAD_BYTES = 60  # an answer's status line, date and blank line, which uvicorn adds
MAX_LOGGED = 200  # characters of a path in the log

log = logging.getLogger("trustlayer.api")

_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-frame-options", b"DENY"),
    (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'; base-uri 'none'"),
    (b"strict-transport-security", b"max-age=31536000"),
    (b"cross-origin-resource-policy", b"same-origin"),
)
# A personal link's token is the path segment after /c/ or /api/links/.
_SECRET_SEGMENT = re.compile(r"(/(?:c|api/links)/)([^/]{1,4})[^/]*")
_STREAMS = re.compile(r"/api/stream/check|/api/lab/agent/[^/]+/stream")
_WHOLE_NUMBER = re.compile(r"[0-9]{1,12}")


@dataclass(slots=True)
class Allowances:
    """What the gate counts with, and what it has refused since the service started."""

    budget: DailyBudget
    requests: Limiter = field(
        default_factory=lambda: Limiter(*REQUESTS_PER_VISITOR, everyone=REQUESTS_FOR_EVERYONE)
    )
    bill: Bill = field(default_factory=lambda: Bill(*PROCESSOR))
    at_once: AtOnce = field(default_factory=lambda: AtOnce(*AT_ONCE))
    streams: AtOnce = field(default_factory=lambda: AtOnce(*STREAMS_AT_ONCE))
    body_seconds: float = BODY_SECONDS
    answer_seconds: float = ANSWER_SECONDS
    refused: Counter[str] = field(default_factory=Counter)


@dataclass(frozen=True, slots=True)
class Refusal:
    kind: str  # how the health check counts it
    status: int
    detail: str  # what the page shows
    retry_after: int | None = None  # seconds, when waiting helps


class Gate:
    """Lets a request in, or refuses it, before the service's own code sees it. `closed`
    holds the features that are switched off: where their paths start, and why."""

    def __init__(self, app: ASGIApp, allow: Allowances, closed: Mapping[str, str]) -> None:
        self.app = app
        self.allow = allow
        self.closed = closed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path, key = scope.get("path", ""), scope["state"][VISITOR]
        if path == HEALTH and not cloudflare_address(scope):
            await self._answer(scope, receive, send)
            return
        room = self.allow.streams if _STREAMS.fullmatch(path) else self.allow.at_once
        refusal = self._refusal(path, key, room)
        if refusal is not None:
            await self._refuse(send, refusal)
            return
        room.enter(key)
        try:
            await self._answer(scope, receive, send)
        finally:
            room.leave(key)

    def _refusal(self, path: str, key: str, room: AtOnce) -> Refusal | None:
        """Why this request can't come in now, or None when it can."""
        verdict = self.allow.requests.take(key)
        if not verdict.allowed:
            wait = verdict.retry_after
            if verdict.everyone:
                return Refusal("busy", 503, f"The demo is busy. Try again in {wait} s.", wait)
            return Refusal("rate", 429, f"That's a lot of requests. Try again in {wait} s.", wait)
        if path == HEALTH:
            return None
        for start, why in self.closed.items():
            if path == start or path.startswith(f"{start}/"):
                return Refusal("switched_off", 503, why)
        wait = self.allow.bill.wait(key)
        if wait:
            detail = f"Your last requests took the demo a lot of work. Try again in {wait} s."
            return Refusal("processor", 429, detail, wait)
        budget = self.allow.budget
        if budget.exhausted():
            detail = (
                "The demo has used today's traffic allowance, so it answers nothing more until "
                "00:00 UTC. The recorded replays on the site still work."
            )
            return Refusal("budget", 503, detail, budget.seconds_left_today())
        if budget.share_used(key):
            detail = (
                "You've used your share of the demo's traffic for today, so it answers you "
                "again at 00:00 UTC. The recorded replays on the site still work."
            )
            return Refusal("share", 429, detail, budget.seconds_left_today())
        full = room.full(key)
        if full == "everyone":
            return Refusal("busy", 503, "The demo is busy. Try again in a few seconds.", 5)
        if full:
            detail = (
                f"The demo answers {room.each} of your requests at once. Try again in a moment."
            )
            return Refusal("at_once", 429, detail, 2)
        return None

    async def _answer(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Read the request's body, then have the service's code answer it in time."""
        body = await _read(scope, receive, self.allow.body_seconds)
        if body is None:  # the client left before it had sent everything
            return
        if isinstance(body, Refusal):
            await self._refuse(send, body)
            return
        started = False

        async def noted(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        limit = asyncio.timeout(self.allow.answer_seconds)
        try:
            async with limit:
                await self.app(scope, _replay(body, receive), noted)
        except Exception as exc:
            if limit.expired():
                refusal = Refusal("slow", 504, "That took the demo too long, so it stopped.")
            else:
                log.error("An error the service didn't handle: %s", _where(exc))
                refusal = Refusal("error", 500, "Something broke on the demo's side.")
            if started:  # too late for an answer of its own: the connection closes instead
                self.allow.refused[refusal.kind] += 1
                return
            await self._refuse(send, refusal)

    async def _refuse(self, send: Send, refusal: Refusal) -> None:
        self.allow.refused[refusal.kind] += 1
        await refuse(send, refusal.status, refusal.detail, refusal.retry_after)


async def refuse(send: Send, status: int, detail: str, retry_after: int | None = None) -> None:
    """Answer with a status and a `detail`, as FastAPI's own errors do."""
    body = json.dumps({"detail": detail}).encode("utf-8")
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    if retry_after is not None:
        headers.append((b"retry-after", str(retry_after).encode()))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


async def _read(scope: Scope, receive: Receive, seconds: float) -> bytes | Refusal | None:
    """The request's whole body, or why the service won't take it. None when the client left."""
    too_long = Refusal("body", 413, f"The demo takes at most {MAX_BODY // 1024} KB at a time.")
    claimed = Headers(scope=scope).get("content-length")
    if claimed and (not _WHOLE_NUMBER.fullmatch(claimed) or int(claimed) > MAX_BODY):
        return too_long
    body = b""
    try:
        async with asyncio.timeout(seconds):
            while True:
                message = await receive()
                if message["type"] != "http.request":
                    return None
                body += message.get("body", b"")
                if len(body) > MAX_BODY:
                    return too_long
                if not message.get("more_body", False):
                    return body
    except TimeoutError:
        return Refusal("body", 408, "The rest of your request didn't arrive in time.")


def _replay(body: bytes, receive: Receive) -> Receive:
    """A `receive` that gives the body, already read, then whatever the client does next."""
    given = False

    async def replayed() -> Message:
        nonlocal given
        if given:
            return await receive()
        given = True
        return {"type": "http.request", "body": body, "more_body": False}

    return replayed


def _where(exc: BaseException) -> str:
    """An error's type and the last lines it came through, without its message."""
    frames = traceback.extract_tb(exc.__traceback__)[-4:]
    lines = " > ".join(f"{PurePath(frame.filename).name}:{frame.lineno}" for frame in frames)
    return f"{type(exc).__name__} at {lines or 'an unknown line'}"


class CountBytes:
    """Counts every byte of every answer against the day's budget, and works out whose
    request it is, for every limit further in."""

    def __init__(self, app: ASGIApp, budget: DailyBudget, who: Callable[[Scope], str]) -> None:
        self.app = app
        self.budget = budget
        self.who = who

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        key = scope.setdefault("state", {})[VISITOR] = self.who(scope)

        async def send_counted(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = message.get("headers", [])
                size = HEAD_BYTES + sum(len(name) + len(value) + 4 for name, value in headers)
                self.budget.spend(size, key)
            elif message["type"] == "http.response.body":
                self.budget.spend(len(message.get("body", b"")), key)
            await send(message)

        await self.app(scope, receive, send_counted)


class SecurityHeaders:
    """Adds the security headers, and `Cache-Control: no-store` unless an answer sets its
    own caching."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {name.lower() for name, _ in headers}
                headers += [
                    (name, value) for name, value in _SECURITY_HEADERS if name not in present
                ]
                if b"cache-control" not in present:
                    headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


class AccessLog:
    """Logs one line per request, and adds the `Server-Timing` header."""

    def __init__(self, app: ASGIApp, clock: Callable[[], float] = time.perf_counter) -> None:
        self.app = app
        self.clock = clock

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = self.clock()
        status = 499  # unless an answer starts: the client left first, as nginx's log puts it

        async def send_timed(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                took = (self.clock() - start) * 1000
                timing = (b"server-timing", f"app;dur={took:.1f}".encode())
                message = {**message, "headers": [*message.get("headers", []), timing]}
            await send(message)

        try:
            await self.app(scope, receive, send_timed)
        finally:
            path = scope.get("path", "")
            if not (path == HEALTH and status < 400):
                took = (self.clock() - start) * 1000
                method = scope.get("method", "?")[:10]
                log.info("%s %s %d %.1fms", method, mask_path(path), status, took)


def mask_path(path: str) -> str:
    """A path as the access log writes it: a personal link's token cut to its first four
    characters, and a long path cut short. A character that isn't printable, such as the
    newline that `%0A` stands for, is written as an escape, so a path can't add a line of
    its own to the log."""
    masked = _SECRET_SEGMENT.sub(lambda match: f"{match.group(1)}{match.group(2)}…", path)
    shown = masked if len(masked) <= MAX_LOGGED else f"{masked[:MAX_LOGGED]}…"
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in shown)
