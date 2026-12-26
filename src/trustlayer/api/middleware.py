"""What every request passes through, around the service's own code.

From the outside in:
1. `CountBytes` works out whose request it is (`trustlayer.api.limits.visitor`), and counts
   every byte of its answer, headers included, against the day's traffic budget, or for a
   refusal, against the refusals' own;
2. `AccessLog` logs it on one line, and adds `Server-Timing`;
3. `SecurityHeaders` adds the headers every answer carries;
4. Starlette's gzip middleware;
5. `Gate` decides whether it gets in, and bounds what it can take if it does;
6. Starlette's CORS middleware. It's inside the gate because it answers preflights itself,
   and they cost traffic as anything else does.

The gate checks, in this order:
- the visitor's requests lately, and everyone's: too many is a 429, or a 503 when it's
  everyone together;
- the feature: one that's switched off answers 503, and says so;
- the visitor's bill for the processor: past it, a 429;
- the day's traffic: past the budget, everyone gets a 503 until the next UTC day; past
  their own share of it, one visitor gets a 429;
- the request's body, which must arrive within BODY_SECONDS (else a 408) and hold at most
  MAX_BODY bytes (else a 413). The service's code then gets it whole, so none of it ever
  waits for a slow client. Bodies on their way have places of their own, and many of them:
  a body sent a byte at a time costs its sender nothing, so it mustn't hold a place that
  someone else's answer needs;
- the requests being answered now: too many is a 429, or a 503 when it's everyone;
- the answer, which must be done within ANSWER_SECONDS: else a 504, or, for a stream, its
  end.
A refusal is JSON, with a `detail` the page can show, and `Retry-After` when waiting helps.
It costs the service little, but a flood gets a great many of them, so they have a budget
of their own for the day. Past it, or past the visitor's share of it, the service closes
the connection without a word. The gate counts its refusals by kind, and the times it hung
up, and the health check reports both.

An error the service's code didn't handle becomes a 500 here, inside the other middleware,
so it carries the security headers and the page can read it. The log gets the error's type
and the lines it came through, never its message: that can hold what the visitor sent.

A health check that didn't come through Cloudflare skips the gate: it's Render's own, and
Render restarts a service whose check fails. A visitor's health check counts as a request,
and as traffic. Once the day's traffic is gone, or their share of it, it's paid for from
the refusals' budget, so the pages can still learn why the demo refuses them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import traceback
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from trustlayer.api.limits import AtOnce, Bill, DailyBudget, Limiter, cloudflare_address

HEALTH = "/healthz"
VISITOR = "visitor"  # where the request's state holds whose request it is
BUDGET = "budget"  # and the budget that pays for its answer, unless it's the day's own
HUNG_UP = "hung_up"  # and that the gate closed the connection instead of answering
HANG_UP = "trustlayer.hang_up"  # the server's way to close a connection (trustlayer.api.server)
MAX_BODY = 16 * 1024  # bytes in one request body; the API's requests are small JSON
BODY_SECONDS = 10.0  # for a request's body to arrive
ANSWER_SECONDS = 150.0  # for an answer to be done; the longest, a judged run, waits for Gemma
REQUESTS_PER_VISITOR = (240, 10.0)  # a burst of 240 requests, then 10 a second
REQUESTS_FOR_EVERYONE = (600, 40.0)
BODIES_AT_ONCE = (8, 200)  # requests whose bodies are on their way: one visitor's, everyone's
AT_ONCE = (8, 40)  # requests answered at once: for one visitor, and for everyone
STREAMS_AT_ONCE = (4, 20)  # streams are open for minutes, so they count apart
PROCESSOR = (2.0, 0.02)  # seconds of work one visitor may owe, and what a second pays back
REFUSALS = 1 / 10  # what the day's refusals may take, on top of the budget for its answers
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

    budget: DailyBudget  # for the day's answers
    refusals: DailyBudget = field(init=False)  # for its refusals: a tenth of that
    requests: Limiter = field(
        default_factory=lambda: Limiter(*REQUESTS_PER_VISITOR, everyone=REQUESTS_FOR_EVERYONE)
    )
    bill: Bill = field(default_factory=lambda: Bill(*PROCESSOR))
    bodies: AtOnce = field(default_factory=lambda: AtOnce(*BODIES_AT_ONCE))
    at_once: AtOnce = field(default_factory=lambda: AtOnce(*AT_ONCE))
    streams: AtOnce = field(default_factory=lambda: AtOnce(*STREAMS_AT_ONCE))
    body_seconds: float = BODY_SECONDS
    answer_seconds: float = ANSWER_SECONDS
    refused: Counter[str] = field(default_factory=Counter)  # by kind
    hung_up: int = 0  # how many of those got no answer

    def __post_init__(self) -> None:
        self.refusals = DailyBudget(int(self.budget.limit * REFUSALS), clock=self.budget.clock)


@dataclass(eq=False)
class Refusal(Exception):
    """Why a request can't come in, or why its answer stops."""

    kind: str  # how the health check counts it
    status: int
    detail: str  # what the page shows
    retry_after: int | None = None  # seconds, when waiting helps
    close: bool = False  # whether the connection ends with it


class Gate:
    """Lets a request in, or refuses it, before the service's own code sees it. `closed`
    holds the features that are switched off: where their paths start, and why. `origins`
    are the sites whose scripts may read a refusal."""

    def __init__(
        self,
        app: ASGIApp,
        allow: Allowances,
        closed: Mapping[str, str],
        origins: Collection[str] = (),
    ) -> None:
        self.app = app
        self.allow = allow
        self.closed = closed
        self.origins = frozenset(origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path, key = scope.get("path", ""), scope["state"][VISITOR]
        if path == HEALTH and not cloudflare_address(scope):
            await self._answer(scope, b"", receive, send)
            return
        room = self.allow.streams if _STREAMS.fullmatch(path) else self.allow.at_once
        try:
            self._check(path, scope["state"])
            _check_room(self.allow.bodies, key)
            self.allow.bodies.enter(key)
            try:
                body = await _read(scope, receive, self.allow.body_seconds)
            finally:
                self.allow.bodies.leave(key)
            if body is None:  # the client left before it had sent everything
                return
            if path != HEALTH:
                _check_room(room, key)
        except Refusal as refusal:
            await self._refuse(scope, receive, send, refusal)
            return
        room.enter(key)
        try:
            await self._answer(scope, body, receive, send)
        finally:
            room.leave(key)

    def _check(self, path: str, state: dict[str, Any]) -> None:
        """Raise the refusal, if this request can't come in now."""
        key = state[VISITOR]
        verdict = self.allow.requests.take(key)
        if not verdict.allowed:
            wait = verdict.retry_after
            if verdict.everyone:
                raise Refusal("busy", 503, f"The demo is busy. Try again in {wait} s.", wait)
            raise Refusal("rate", 429, f"That's a lot of requests. Try again in {wait} s.", wait)
        if path != HEALTH:
            for start, why in self.closed.items():
                if path == start or path.startswith(f"{start}/"):
                    raise Refusal("switched_off", 503, why)
            wait = self.allow.bill.wait(key)
            if wait:
                detail = f"Your last requests took the demo a lot of work. Try again in {wait} s."
                raise Refusal("processor", 429, detail, wait)
        budget = self.allow.budget
        if path == HEALTH and budget.over(key) and not self.allow.refusals.over(key):
            state[BUDGET] = self.allow.refusals
            return
        if budget.exhausted():
            detail = (
                "The demo has used today's traffic allowance, so it answers nothing more until "
                "00:00 UTC. The recorded replays on the site still work."
            )
            raise Refusal("budget", 503, detail, budget.seconds_left_today())
        if budget.share_used(key):
            detail = (
                "You've used your share of the demo's traffic for today, so it answers you "
                "again at 00:00 UTC. The recorded replays on the site still work."
            )
            raise Refusal("share", 429, detail, budget.seconds_left_today())

    async def _answer(self, scope: Scope, body: bytes, receive: Receive, send: Send) -> None:
        """Have the service's code answer the request, in time."""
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
            await self._refuse(scope, receive, send, refusal)

    async def _refuse(self, scope: Scope, receive: Receive, send: Send, refusal: Refusal) -> None:
        """Say why, or hang up once the day's refusals, or this visitor's, have cost enough."""
        allow, state = self.allow, scope["state"]
        allow.refused[refusal.kind] += 1
        state[BUDGET] = allow.refusals
        if allow.refusals.over(state[VISITOR]):
            allow.hung_up += 1
            state[HUNG_UP] = True
            await _hang_up(scope, receive, send, refusal.status)
            return
        headers = [(b"vary", b"Origin")]
        origin = Headers(scope=scope).get("origin", "")
        if origin in self.origins:
            headers.append((b"access-control-allow-origin", origin.encode("latin-1")))
        if refusal.close:
            headers.append((b"connection", b"close"))
        await refuse(send, refusal.status, refusal.detail, refusal.retry_after, headers)


def _check_room(room: AtOnce, key: str) -> None:
    """Raise the refusal, if there's no place in `room` for one more of this visitor's."""
    full = room.full(key)
    if full == "everyone":
        raise Refusal("busy", 503, "The demo is busy. Try again in a few seconds.", 5)
    if full:
        detail = f"The demo answers {room.each} of your requests at once. Try again in a moment."
        raise Refusal("at_once", 429, detail, 2)


async def refuse(
    send: Send,
    status: int,
    detail: str,
    retry_after: int | None = None,
    more: Sequence[tuple[bytes, bytes]] = (),
) -> None:
    """Answer with a status and a `detail`, as FastAPI's own errors do, and any `more`
    headers."""
    body = json.dumps({"detail": detail}).encode("utf-8")
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    if retry_after is not None:
        headers.append((b"retry-after", str(retry_after).encode()))
    await send({"type": "http.response.start", "status": status, "headers": [*headers, *more]})
    await send({"type": "http.response.body", "body": body})


async def _hang_up(scope: Scope, receive: Receive, send: Send, status: int) -> None:
    """Close the connection without an answer. A server that can't, as in a test, sends the
    shortest answer there is."""
    close = scope.get("extensions", {}).get(HANG_UP)
    if close is None:
        headers = [(b"content-length", b"0")]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": b""})
        return
    close()
    while (await receive())["type"] != "http.disconnect":
        pass  # until the server has noticed: before that, it would send an error of its own


async def _read(scope: Scope, receive: Receive, seconds: float) -> bytes | None:
    """The request's whole body, or None when the client left. Raises the refusal of a body
    that the service won't take."""
    too_long = Refusal("body", 413, f"The demo takes at most {MAX_BODY // 1024} KB at a time.")
    headers = Headers(scope=scope)
    claimed = headers.get("content-length")
    if claimed and "transfer-encoding" in headers:
        # A proxy that goes by one and a server that goes by the other would disagree about
        # where the next request begins, so nothing more is read from this connection.
        detail = "A request can give its body's length one way, not two."
        raise Refusal("body", 400, detail, close=True)
    if claimed and (not _WHOLE_NUMBER.fullmatch(claimed) or int(claimed) > MAX_BODY):
        raise too_long
    body = b""
    try:
        async with asyncio.timeout(seconds):
            while True:
                message = await receive()
                if message["type"] != "http.request":
                    return None
                body += message.get("body", b"")
                if len(body) > MAX_BODY:
                    raise too_long
                if not message.get("more_body", False):
                    return body
    except TimeoutError:
        detail = "The rest of your request didn't arrive in time."
        raise Refusal("body", 408, detail) from None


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
    """Counts every byte of every answer against the day's budget, or a refusal's against
    the refusals', and works out whose request it is, for every limit further in."""

    def __init__(self, app: ASGIApp, allow: Allowances, who: Callable[[Scope], str]) -> None:
        self.app = app
        self.allow = allow
        self.who = who

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        state = scope.setdefault("state", {})
        key = state[VISITOR] = self.who(scope)

        async def send_counted(message: Message) -> None:
            budget: DailyBudget = state.get(BUDGET, self.allow.budget)
            if message["type"] == "http.response.start":
                headers = message.get("headers", [])
                size = HEAD_BYTES + sum(len(name) + len(value) + 4 for name, value in headers)
                budget.spend(size, key)
            elif message["type"] == "http.response.body":
                budget.spend(len(message.get("body", b"")), key)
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
    """Logs one line per request, and adds the `Server-Timing` header. A request the gate hung
    up on has no line: that's a flood, and the health check has their number."""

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
            silent = path == HEALTH and status < 400 or scope.get("state", {}).get(HUNG_UP)
            if not silent:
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
