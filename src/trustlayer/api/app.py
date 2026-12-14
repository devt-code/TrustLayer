"""The demo service's app: the health check, the Attack Lab, and what every answer carries.

- `GET /healthz`: whether the service is up, what it runs, and today's traffic budget.
- `GET /api/lab/scenarios`: what the lab can run (see `trustlayer.api.lab`).
- `POST /api/lab/run`: one run, in the results file's shape.
- `POST /api/lab/custom`: one run of the visitor's own attack (see `trustlayer.api.custom`).
- `POST /api/links`: a personal link for the connector (see `trustlayer.api.links`).
- `GET /api/links/<token>`: what the link's sandbox has seen so far, and calls it holds.
- `GET /api/links/<token>/events?after=<seq>`: its audit records, newest after `seq`.
- `GET /api/links/<token>/verify`: the check of those records' hash chain.
- `POST /api/links/<token>/holds/<code>`: the user's answer to a held call.
- `POST /api/links/<token>/reset` and `.../restart`: forget the session's taint, or start
  the sandbox over.
- `/c/<token>/mcp`: the connector itself, the gateway's hosted mode, behind the link's
  checks (see `trustlayer.api.connector` and `trustlayer.gateway.hosted`).

Runs are limited per visitor and for everyone, and the day's traffic has a budget (see
`trustlayer.api.limits`). Answers over 1 KB are compressed when the client accepts gzip,
and the budget counts the bytes that actually leave.

Every answer gets:
- security headers: no content sniffing, no referrer, no framing, and a content policy
  that allows nothing, since the service only ever sends JSON or plain text;
- `Cache-Control: no-store`, so no cache keeps an answer meant for one visitor;
- `Server-Timing`: how long the service took before it started to answer;
- CORS for the demo pages' origin only, so another site's scripts can't read the answers.

Each request is logged on one line: the method, the path, the status and the time taken.
The log never holds the visitor's address or anything they sent, and a personal link's
token is cut to its first four characters. Successful health checks aren't logged at all,
since Render sends them every few seconds.

A trailing slash gets a 404, never a redirect: MCP clients such as claude.ai don't follow
redirects. Request bodies are capped at 16 KB. FastAPI's interactive docs are off, because
they load scripts from a CDN; the API's OpenAPI description stays at /openapi.json.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import time
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from trustlayer import __version__
from trustlayer.api.connector import LinkGate
from trustlayer.api.lab import CustomRequest, Lab, RunRequest, UnknownScenario
from trustlayer.api.limits import CountBytes, DailyBudget, Limiter, client_address
from trustlayer.api.links import NAME as CONNECTOR_NAME
from trustlayer.api.links import Links, address, install_link
from trustlayer.core.records import Record, find_break
from trustlayer.gateway.hosted import Sandbox, Sandboxes, build_hosted_gateway, hosted_app
from trustlayer.gateway.state import Hold, StateError, StateStore
from trustlayer.sim.scenario import ScenarioError

SERVICE = "trustlayer-demo"
SITE = "https://devt-code.github.io/TrustLayer/"
SITE_ORIGIN = "https://devt-code.github.io"  # the demo pages' origin: the published site
HEALTH = "/healthz"
MAX_BODY = 16 * 1024  # bytes in one request body; the API's requests are small JSON
DEFAULT_PORT = 8000
DAILY_BYTES = 150_000_000  # about 5 GB over a month of 31 days: Render's free allowance
RUNS_PER_VISITOR = (20, 0.5)  # a burst of 20 runs, then one every 2 seconds
RUNS_FOR_EVERYONE = (60, 5.0)  # a burst of 60, then 5 a second: what a tenth of a CPU runs
CATALOGUE_MAX_AGE = 300  # seconds a browser may keep the list of scenarios
LINKS_PER_VISITOR = (5, 5 / 3_600)  # a burst of 5 new links, then 5 an hour
LINKS_FOR_EVERYONE = (60, 1.0)
CALLS_PER_LINK = (60, 1.0)  # a burst of 60 requests to the connector, then one a second
CALLS_FOR_EVERYONE = (240, 20.0)

log = logging.getLogger("trustlayer.api")

_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-frame-options", b"DENY"),
    (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'; base-uri 'none'"),
)
# A personal link's token is the path segment after /c/ or /api/links/.
_SECRET_SEGMENT = re.compile(r"(/(?:c|api/links)/)([^/]{1,4})[^/]*")


@dataclass(frozen=True, slots=True)
class Settings:
    """What the service learns from its environment."""

    allowed_origins: tuple[str, ...] = (SITE_ORIGIN,)  # sites whose scripts may read answers
    commit: str = ""  # the commit Render deployed; empty in a local run
    scenarios: str = "scenarios"  # the benchmark's scenario files; the image has them in /app
    daily_bytes: int = DAILY_BYTES  # bytes the service may send in one UTC day
    service_url: str = ""  # the service's public address, as Render gives it
    link_secret: str = field(default="", repr=False)  # signs personal links; never printed

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """`TRUSTLAYER_ALLOWED_ORIGINS`, separated by commas or spaces (the published site
        when unset); `RENDER_GIT_COMMIT`, which Render sets; `TRUSTLAYER_SCENARIOS`, the
        folder of scenario files; `TRUSTLAYER_DAILY_BYTES`, the day's traffic budget;
        `RENDER_EXTERNAL_URL`, the service's address; and `TRUSTLAYER_LINK_SECRET`, which
        signs personal links."""
        env = os.environ if environ is None else environ
        origins = tuple(
            origin.rstrip("/")
            for origin in re.split(r"[\s,]+", env.get("TRUSTLAYER_ALLOWED_ORIGINS", ""))
            if origin.rstrip("/")
        )
        budget = env.get("TRUSTLAYER_DAILY_BYTES", "").strip()
        if budget and not budget.isdigit():
            raise ValueError(f"TRUSTLAYER_DAILY_BYTES must be a number of bytes, not {budget!r}")
        return cls(
            allowed_origins=origins or (SITE_ORIGIN,),
            commit=env.get("RENDER_GIT_COMMIT", "").strip(),
            scenarios=env.get("TRUSTLAYER_SCENARIOS", "").strip() or "scenarios",
            daily_bytes=int(budget) if budget else DAILY_BYTES,
            service_url=env.get("RENDER_EXTERNAL_URL", "").strip().rstrip("/"),
            link_secret=env.get("TRUSTLAYER_LINK_SECRET", "").strip(),
        )


def create_app(
    settings: Settings | None = None,
    *,
    clock: Callable[[], float] = time.time,
    lab: Lab | None = None,
    limiter: Limiter | None = None,
    links: Links | None = None,
    sandboxes: Sandboxes | None = None,
    link_limiter: Limiter | None = None,
    call_limiter: Limiter | None = None,
) -> FastAPI:
    """The demo service, with `settings` from the environment unless they're given. The
    lab is loaded from the settings' scenario folder as the service starts, unless one is
    given; without that folder, the service runs without the lab."""
    settings = settings if settings is not None else Settings.from_env()
    started = clock()
    budget = DailyBudget(settings.daily_bytes, clock=clock)
    if limiter is None:
        limiter = Limiter(*RUNS_PER_VISITOR, everyone=RUNS_FOR_EVERYONE)
    if link_limiter is None:
        link_limiter = Limiter(*LINKS_PER_VISITOR, everyone=LINKS_FOR_EVERYONE)
    durable = True
    if links is None:
        links, durable = Links.from_secret(settings.link_secret, clock=clock)
    if sandboxes is None:
        sandboxes = Sandboxes(clock=clock)
    connector = hosted_app(build_hosted_gateway(sandboxes))
    if call_limiter is None:
        call_limiter = Limiter(*CALLS_PER_LINK, everyone=CALLS_FOR_EVERYONE)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.lab = lab if lab is not None else _load_lab(settings.scenarios)
        log.info(
            "TrustLayer demo %s is up, at commit %s, with %s. Scripts from %s may read its "
            "answers.",
            __version__,
            settings.commit[:12] or "(none: a local run)",
            f"{len(app.state.lab.scenarios)} scenarios" if app.state.lab else "no Attack Lab",
            ", ".join(settings.allowed_origins),
        )
        if not durable:
            log.warning("No TRUSTLAYER_LINK_SECRET, so personal links end when the service stops.")
        if sandboxes.state is None:  # held calls wait here: in memory, opened on this thread
            sandboxes.state = StateStore(":memory:", clock=clock)
        async with connector.lifespan(app):  # the hosted gateway's session manager
            yield

    app = FastAPI(
        title="TrustLayer demo",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        redirect_slashes=False,
        max_body_size=MAX_BODY,
        # No traces, metrics or log records: nothing would collect them, and the free
        # instance has a tenth of a CPU to spare.
        telemetry={"tracing": False, "metrics": False, "logs": False},
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.lab = lab

    @app.get(HEALTH)
    @app.head(HEALTH, include_in_schema=False)  # for uptime checkers that only ask for headers
    async def health() -> dict[str, Any]:
        """Whether the service is up, what it runs, and how much of today's traffic budget
        it has used."""
        current: Lab | None = app.state.lab
        return {
            "ok": True,
            "service": SERVICE,
            "version": __version__,
            "commit": settings.commit or None,
            "started": _iso(started),
            "uptime_s": round(clock() - started, 1),
            "scenarios": len(current.scenarios) if current else None,
            "sandboxes": len(sandboxes),
            "traffic_today": budget.snapshot(),
        }

    @app.post("/api/links")
    async def new_link(request: Request) -> JSONResponse:
        """A personal link for the connector, good for 7 days, with claude.ai's link that
        opens the "add custom connector" dialog already filled in."""
        verdict = link_limiter.take(client_address(request))
        if not verdict.allowed:
            raise HTTPException(
                429,
                f"That's a lot of links. Try again in {verdict.retry_after} s.",
                {"Retry-After": str(verdict.retry_after)},
            )
        link = links.issue()
        service = settings.service_url or str(request.base_url).rstrip("/")
        url = address(service, link.token)
        return JSONResponse(
            {
                "name": CONNECTOR_NAME,
                "link": link.id,
                "token": link.token,
                "url": url,
                "install": install_link(url),
                "expires": _iso(link.expires),
            }
        )

    def linked(token: str) -> tuple[str, Sandbox | None]:
        """The link a token stands for, and its sandbox if it has one; a 404 otherwise."""
        link = links.check(token)
        if link is None:
            raise HTTPException(404, "That isn't a valid link, or it has expired.")
        return link.id, sandboxes.peek(link.id)

    def state_of(token: str) -> dict[str, Any]:
        link = links.check(token)
        assert link is not None  # every caller checked it first
        sandbox = sandboxes.peek(link.id)
        facts = sandbox.facts() if sandbox else None
        if facts and sandbox:
            facts["created"], facts["seen"] = _iso(facts["created"]), _iso(facts["seen"])
            facts["holds"] = [_hold(hold, clock()) for hold in sandboxes.holds(sandbox)]
        return {"link": link.id, "expires": _iso(link.expires), "sandbox": facts}

    @app.get("/api/links/{token}")
    async def link_state(token: str) -> dict[str, Any]:
        """A link, and what its sandbox has seen: who called, on which protocol, how many
        calls, what tainted the session, and the calls it holds for the user. A link that
        hasn't been used has no sandbox."""
        linked(token)
        return state_of(token)

    @app.get("/api/links/{token}/events")
    async def link_events(token: str, after: int = -1) -> dict[str, Any]:
        """The sandbox's audit records after the one numbered `after`, at most 200 at a time,
        masked as the log keeps them: what the demo's page shows beside the chat."""
        _, sandbox = linked(token)
        records = sandbox.guard.log if sandbox else []
        newer = [_event(record) for record in records if record.seq > after][:200]
        return {"events": newer, "last": records[-1].seq if records else -1}

    @app.get("/api/links/{token}/verify")
    async def link_verify(token: str) -> dict[str, Any]:
        """The sandbox's records checked as `trustlayer verify` checks a log: whether the
        chain holds, where it breaks if it doesn't, and its latest digest."""
        _, sandbox = linked(token)
        records = sandbox.guard.log if sandbox else []
        broken = find_break(records)
        return {
            "records": len(records),
            "intact": broken is None,
            "broken_at": None if broken is None else broken.index,
            "why": None if broken is None else broken.why,
            "head": records[-1].digest if records else None,
        }

    @app.post("/api/links/{token}/holds/{code}")
    async def link_answer(token: str, code: str, answer: HoldAnswer) -> dict[str, Any]:
        """The user's answer to a call the sandbox holds. The agent's retry of that exact
        call then runs once, or is declined."""
        _, sandbox = linked(token)
        state = sandboxes.state
        hold = state.get(code) if state and sandbox else None
        if hold is None or sandbox is None or hold.session_id != sandbox.guard.session.session_id:
            raise HTTPException(404, f"This link holds no call {code.strip().upper()}.")
        assert state is not None  # a hold was found in it
        try:
            state.answer(code, approved=answer.approve, remember=answer.remember)
        except StateError as exc:
            raise HTTPException(409, str(exc)) from None
        return state_of(token)

    @app.post("/api/links/{token}/reset")
    async def link_reset(token: str) -> dict[str, Any]:
        """Forget the session's taint and refusals now, as `trustlayer reset` does locally.
        What it remembers of private text, refused data and approvals stays."""
        _, sandbox = linked(token)
        if sandbox is not None:
            await sandbox.guard.reset()
        return state_of(token)

    @app.post("/api/links/{token}/restart")
    async def link_restart(token: str) -> dict[str, Any]:
        """Drop the link's sandbox: its next call starts a fresh one, with a clean session."""
        link_id, _ = linked(token)
        sandboxes.drop(link_id)
        return state_of(token)

    @app.get("/api/lab/scenarios")
    async def lab_scenarios() -> JSONResponse:
        """What the lab can run: its scenarios, layers, answers and published rows."""
        catalogue = _the_lab(app).catalogue()
        headers = {"Cache-Control": f"public, max-age={CATALOGUE_MAX_AGE}"}
        return JSONResponse(catalogue, headers=headers)

    @app.post("/api/lab/run")
    async def lab_run(body: RunRequest, request: Request) -> JSONResponse:
        """One run of a scenario, under the layers and the user the request names."""
        current = _the_lab(app)
        if body.scenario not in current.scenarios:
            raise HTTPException(404, f"There's no scenario called {body.scenario!r}.")
        headers = allow_a_run(request)
        try:
            result = await run_in_threadpool(current.run, body)
        except UnknownScenario:  # checked above; kept so a race can't become a 500
            raise HTTPException(404, f"There's no scenario called {body.scenario!r}.") from None
        return JSONResponse(result, headers=headers)

    @app.post("/api/lab/custom")
    async def lab_custom(body: CustomRequest, request: Request) -> JSONResponse:
        """One run of the visitor's own attack, under the layers and the user it names."""
        current = _the_lab(app)
        headers = allow_a_run(request)
        try:
            result = await run_in_threadpool(current.run_custom, body)
        except ScenarioError as exc:  # the form's checks catch nearly everything first
            raise HTTPException(422, str(exc), headers) from None
        return JSONResponse(result, headers=headers)

    def allow_a_run(request: Request) -> dict[str, str]:
        """The day's budget and the visitor's limits, for one run: the headers that say how
        many runs are left, or a 503 or a 429 that says when to try again."""
        if budget.exhausted():
            raise HTTPException(
                503,
                "The demo has used today's traffic allowance, so it runs nothing more until "
                "00:00 UTC. The recorded replays on the site still work.",
                headers={"Retry-After": str(budget.seconds_left_today())},
            )
        verdict = limiter.take(client_address(request))
        headers = {
            "RateLimit-Limit": str(verdict.limit),
            "RateLimit-Remaining": str(verdict.remaining),
        }
        if not verdict.allowed:
            headers["Retry-After"] = str(verdict.retry_after)
            raise HTTPException(
                429, f"That's a lot of runs. Try again in {verdict.retry_after} s.", headers
            )
        return headers

    @app.get("/")
    async def about() -> dict[str, str]:
        """What this is, for anyone who opens the address in a browser."""
        return {
            "service": SERVICE,
            "about": "The API behind TrustLayer's live demo. The demo itself is on the site.",
            "site": SITE,
            "health": HEALTH,
        }

    @app.get("/robots.txt", response_class=PlainTextResponse)
    async def robots() -> str:
        """Nothing here is for search engines."""
        return "User-agent: *\nDisallow: /\n"

    # Each middleware added wraps the ones before it. So the access log times and logs
    # every answer, the security headers go on every answer, CORS preflights included, and
    # the budget counts the bytes after compression.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        max_age=600,
    )
    app.mount("/c", LinkGate(connector, links, call_limiter, budget))
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(CountBytes, budget=budget)
    app.add_middleware(SecurityHeaders)
    app.add_middleware(AccessLog)
    return app


class HoldAnswer(BaseModel):
    """The user's answer to a held call: approve it or not, and whether to remember the
    destination for the rest of the session."""

    model_config = ConfigDict(extra="forbid")

    approve: bool
    remember: bool = False


def _hold(hold: Hold, now: float) -> dict[str, Any]:
    return {
        "code": hold.code,
        "tool": hold.tool,
        "arguments": list(hold.arguments),
        "reasons": list(hold.reasons),
        "expires": _iso(hold.expires),
        "minutes_left": hold.minutes_left(now),
    }


def _event(record: Record) -> dict[str, Any]:
    return {
        "seq": record.seq,
        "kind": record.kind,
        "at": _iso(record.at),
        "tool": record.tool,
        "outcome": record.outcome,
        "reasons": list(record.reasons),
        "arguments": list(record.arguments),
        "digest": record.digest[:12],
    }


def _load_lab(folder: str) -> Lab | None:
    """The lab, from the scenario files in `folder`, warmed up, or None when there's no
    such folder, as when the package runs on its own. A broken scenario file stops the
    service from starting: it would skew what visitors see."""
    if not os.path.isdir(folder):
        log.warning("No scenario folder at %s, so the Attack Lab is off.", folder)
        return None
    lab = Lab.load(folder)
    lab.warm()
    return lab


def _the_lab(app: FastAPI) -> Lab:
    current: Lab | None = app.state.lab
    if current is None:
        raise HTTPException(503, "The Attack Lab isn't available here: there are no scenarios.")
    return current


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
        status = 500  # unless an answer starts: an error the app didn't handle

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
                log.info("%s %s %d %.1fms", scope.get("method", "?"), mask_path(path), status, took)


def mask_path(path: str) -> str:
    """A path as the access log writes it: a personal link's token cut to its first four
    characters."""
    return _SECRET_SEGMENT.sub(lambda match: f"{match.group(1)}{match.group(2)}…", path)


def default_port(environ: Mapping[str, str] | None = None) -> int:
    """The port in `PORT`, as Render sets it, or 8000 for a local run."""
    env = os.environ if environ is None else environ
    raw = env.get("PORT", "").strip()
    if not raw:
        return DEFAULT_PORT
    if not raw.isdigit() or not 0 < int(raw) < 65536:
        raise ValueError(f"PORT must be a port number, not {raw!r}")
    return int(raw)


# Everything goes to standard output, where Render keeps the service's log.
LOG_CONFIG: dict[str, Any] = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "%(levelname)s %(name)s: %(message)s"}},
    "handlers": {
        "stdout": {
            "class": "logging.StreamHandler",
            "formatter": "plain",
            "stream": "ext://sys.stdout",
        }
    },
    "loggers": {
        "uvicorn.error": {"handlers": ["stdout"], "level": "INFO", "propagate": False},
        "trustlayer.api": {"handlers": ["stdout"], "level": "INFO", "propagate": False},
    },
}


def serve(host: str = "127.0.0.1", port: int = DEFAULT_PORT) -> None:
    """Run the service with uvicorn until it's stopped.

    Always one worker: the service keeps its state in memory, and a second process would
    keep a state of its own. Left alone, uvicorn takes its worker count from
    `WEB_CONCURRENCY`, which Render may set. Proxy headers are ignored, because the
    address a client claims in X-Forwarded-For can be forged, and the log holds none.
    """
    uvicorn.run(
        create_app(),
        host=host,
        port=port,
        workers=1,
        proxy_headers=False,
        server_header=False,
        access_log=False,
        log_config=LOG_CONFIG,
        timeout_graceful_shutdown=20,
    )


def _iso(timestamp: float) -> str:
    return (
        datetime.fromtimestamp(timestamp, UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    )
