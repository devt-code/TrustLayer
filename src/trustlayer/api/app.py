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
- `POST /api/links/<token>/judge`: turn the Gemma judge on or off for the link's sandbox.
- `GET /api/stream/check`: a few small events a moment apart, to show whether a stream
  reaches the page as it's sent (see `trustlayer.api.stream`).
- `POST /api/lab/agent`: start a run of a scenario with Gemma as the agent; then
  `GET /api/lab/agent/<id>/stream` follows its events as server-sent events, and
  `GET /api/lab/agent/<id>?after=<n>` returns the ones after the last the page has (see
  `trustlayer.api.agent`).
- `/c/<token>/mcp`: the connector itself, the gateway's hosted mode, behind the link's
  checks (see `trustlayer.api.connector` and `trustlayer.gateway.hosted`).

Runs are limited per visitor and for everyone, and so are new links, the connector's calls
and what a page can do to a link (see `trustlayer.api.limits`): whoever made a link is the
visitor its calls count for. What every request passes through on its way here, and back,
is in `trustlayer.api.middleware`: the gate, which bounds what any request can take; the
headers every answer carries; the log's one line per request; and the count of the day's
traffic. Work that keeps the processor busy runs in a few threads
(`trustlayer.api.workers`), so the service still answers while it goes on. Answers over
1 KB are compressed when the client accepts gzip.

Each feature has an off switch, an environment variable set to `off`: `TRUSTLAYER_LAB` (the
Attack Lab, its real-agent mode included), `TRUSTLAYER_CONNECTOR` (personal links and
everything under them), `TRUSTLAYER_AGENT` (the real-agent mode alone) and
`TRUSTLAYER_JUDGE` (every request to Gemma). `/healthz` says what's on, and why the rest
is off, so the pages can show it. The recorded replays need no service at all.

The Gemma judge runs when the service has a key (GEMINI_API_KEY) and TRUSTLAYER_JUDGE
doesn't switch it off: one judge for the whole service, within the project's free-tier
limits (TRUSTLAYER_JUDGE_RPM, _TPM and _RPD). Custom attacks ask it live when the visitor
switches it on, a few runs a minute at most, and a link's sandbox asks it once its visitor
turns it on. A run that would ask it on a minute that's already full gets a 503 that says
when there's room. When its day's quota is used up, it's off until midnight Pacific time:
everything runs on the classic layers, and /healthz says why, so the pages can show it.
One visitor can use a tenth of that quota, their runs and their links together: past it,
Gemma is off for them alone.
The Lab's real-agent mode asks the same model, within the share of its limits that the
judge's questions don't keep for themselves: a couple of runs at once at most, and a few
an hour.

CORS lets scripts on the demo pages' origin read the answers, and no other site's. An
invalid request gets a 422 that names its first problems and never repeats what was sent.

A trailing slash gets a 404, never a redirect: MCP clients such as claude.ai don't follow
redirects. FastAPI's interactive docs are off, because they load scripts from a CDN; the
API's OpenAPI description stays at /openapi.json.
"""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import json
import logging
import math
import os
import re
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict
from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES

from trustlayer import __version__
from trustlayer.api import stream
from trustlayer.api.agent import AgentRuns, Emit
from trustlayer.api.connector import LinkGate
from trustlayer.api.lab import (
    AgentRequest,
    CustomRequest,
    Lab,
    LiveJudge,
    RunRequest,
    UnknownScenario,
)
from trustlayer.api.limits import (
    DailyBudget,
    Limiter,
    Verdict,
    VisitorShare,
    network,
    visitor,
)
from trustlayer.api.links import NAME as CONNECTOR_NAME
from trustlayer.api.links import Link, Links, address, install_link, maker_of
from trustlayer.api.middleware import (
    HEALTH,
    AccessLog,
    Allowances,
    CountBytes,
    Gate,
    SecurityHeaders,
)
from trustlayer.api.workers import LONG, WAITING, Workers
from trustlayer.core.cleaning import visible
from trustlayer.core.records import Record, find_break, shorten
from trustlayer.eval.report import call_report
from trustlayer.gateway.hosted import (
    NO_ROOM,
    Sandbox,
    Sandboxes,
    build_hosted_gateway,
    hosted_app,
)
from trustlayer.gateway.state import Hold, StateError, StateStore
from trustlayer.judge.client import (
    DEFAULT_MODEL,
    KEY_VARIABLE,
    Function,
    GeminiBackend,
    Turn,
    Unavailable,
)
from trustlayer.judge.scheduler import BACKGROUND, DEFAULT_LIMITS, Limits, next_reset
from trustlayer.judge.service import JudgeService
from trustlayer.judge.settings import AGENT_SWITCH, switched_off
from trustlayer.sim.model_agent import ModelAgent
from trustlayer.sim.runner import CallRecord, Run
from trustlayer.sim.scenario import ScenarioError

SERVICE = "trustlayer-demo"
SITE = "https://devt-code.github.io/TrustLayer/"
SITE_ORIGIN = "https://devt-code.github.io"  # the demo pages' origin: the published site
LAB_SWITCH = "TRUSTLAYER_LAB"
CONNECTOR_SWITCH = "TRUSTLAYER_CONNECTOR"
# With the refusals' own tenth, 4.1 GB over a month of 31 days. Render's free plan allows 5,
# and counts what this can't see: what the connections themselves cost, and what the service
# sent before a restart.
DAILY_BYTES = 120_000_000
RUNS_PER_VISITOR = (20, 0.5)  # a burst of 20 runs, then one every 2 seconds
RUNS_FOR_EVERYONE = (60, 5.0)  # a burst of 60, then 5 a second: what a tenth of a CPU runs
CATALOGUE_MAX_AGE = 300  # seconds a browser may keep the list of scenarios
LINKS_PER_VISITOR = (5, 5 / 3_600)  # a burst of 5 new links, then 5 an hour
LINKS_FOR_EVERYONE = (60, 1.0)
CALLS_PER_VISITOR = (60, 1.0)  # a burst of 60 requests through their links, then one a second
CALLS_FOR_EVERYONE = (240, 20.0)
ACTIONS_PER_VISITOR = (20, 1 / 3)  # what a page does to a link: 20 in a burst, then 20 a minute
ACTIONS_FOR_EVERYONE = (120, 10.0)
# Custom attacks that ask the Gemma judge, whose free quota every visitor shares.
GEMMA_RUNS_PER_VISITOR = (10, 1 / 30)  # a burst of 10, then one every 30 seconds
GEMMA_RUNS_FOR_EVERYONE = (10, 0.25)  # a burst of 10, then 15 a minute
# What a run asks Gemma, as (questions, input tokens). It starts only when the minute has
# room for that, or will within SOON seconds. On a full minute the answers would come too
# late, and its sends be blocked for that alone. The example attack asks 2 questions of 450
# tokens, and the most a run can ask is 6.
JUDGED_ROOM = (3, 1_500)
AGENT_ROOM = (2, 2_000)  # the agent's first two turns; most runs take three
SOON = 5.0
STREAM_CHECKS_PER_VISITOR = (5, 0.1)  # a burst of 5 stream checks, then one every 10 seconds
STREAM_CHECKS_FOR_EVERYONE = (30, 1.0)
AGENT_RUNS_PER_VISITOR = (2, 1 / 1_800)  # a burst of 2 runs with Gemma, then one every half hour
AGENT_RUNS_FOR_EVERYONE = (10, 10 / 3_600)  # a burst of 10, then 10 an hour
# The longest one of the agent's turns may take: a minute for the rate limits, which the
# longest runs need once, and the answer.
TURN_SECONDS = 75.0
PAGE_EVENTS = 200  # audit records in one answer, at most...
PAGE_CHARACTERS = 64_000  # ...and about how much text
HELD_CHARACTERS = 1_000  # characters of one argument of a held call, as a page shows it
EVENT_CHARACTERS = 2_000  # and of one argument or reason of an audit record
MAX_LISTED = 20  # arguments, reasons or reads in one list
MAX_PROBLEMS = 5  # problems an invalid request is told about

log = logging.getLogger("trustlayer.api")


@dataclass(frozen=True, slots=True)
class Settings:
    """What the service learns from its environment."""

    allowed_origins: tuple[str, ...] = (SITE_ORIGIN,)  # sites whose scripts may read answers
    commit: str = ""  # the commit Render deployed; empty in a local run
    scenarios: str = "scenarios"  # the benchmark's scenario files; the image has them in /app
    daily_bytes: int = DAILY_BYTES  # bytes the service may send in one UTC day
    service_url: str = ""  # the service's public address, as Render gives it
    link_secret: str = field(default="", repr=False)  # signs personal links; never printed
    behind_cloudflare: bool = False  # on Render: CF-Connecting-IP is the visitor's address
    lab: bool = True  # False when TRUSTLAYER_LAB switches the Attack Lab off
    connector: bool = True  # False when TRUSTLAYER_CONNECTOR switches the links off
    judge: bool = True  # False when TRUSTLAYER_JUDGE switches the Gemma judge off
    agent: bool = True  # False when TRUSTLAYER_AGENT switches the real-agent mode off
    gemini_key: str = field(default="", repr=False)  # the judge's key; never printed
    judge_model: str = DEFAULT_MODEL
    judge_limits: Limits = DEFAULT_LIMITS  # the project's free-tier limits

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """`TRUSTLAYER_ALLOWED_ORIGINS`, separated by commas or spaces (the published site
        when unset); `RENDER_GIT_COMMIT`, which Render sets; `TRUSTLAYER_SCENARIOS`, the
        folder of scenario files; `TRUSTLAYER_DAILY_BYTES`, the day's traffic budget;
        `RENDER`, which Render sets to `true`, and which says Cloudflare is in front;
        `RENDER_EXTERNAL_URL`, the service's address; `TRUSTLAYER_LINK_SECRET`, which
        signs personal links; the off switches `TRUSTLAYER_LAB`, `TRUSTLAYER_CONNECTOR`,
        `TRUSTLAYER_AGENT` and `TRUSTLAYER_JUDGE` (on or off); and for the Gemma judge,
        `GEMINI_API_KEY`, `TRUSTLAYER_JUDGE_MODEL` and the project's limits,
        `TRUSTLAYER_JUDGE_RPM`, `_TPM` and `_RPD`."""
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
            behind_cloudflare=env.get("RENDER", "").strip() == "true",
            lab=not switched_off(env, LAB_SWITCH),
            connector=not switched_off(env, CONNECTOR_SWITCH),
            judge=not switched_off(env),
            agent=not switched_off(env, AGENT_SWITCH),
            gemini_key=env.get(KEY_VARIABLE, "").strip(),
            judge_model=env.get("TRUSTLAYER_JUDGE_MODEL", "").strip() or DEFAULT_MODEL,
            judge_limits=_limits(env),
        )


def _limits(env: Mapping[str, str]) -> Limits:
    """The judge's limits from TRUSTLAYER_JUDGE_RPM, _TPM and _RPD, where they're set."""
    found: dict[str, int] = {}
    for name in ("rpm", "tpm", "rpd"):
        variable = f"TRUSTLAYER_JUDGE_{name.upper()}"
        value = env.get(variable, "").strip()
        if not value:
            continue
        if not value.isdigit() or int(value) == 0:
            raise ValueError(f"{variable} must be a whole number above zero, not {value!r}")
        found[name] = int(value)
    return replace(DEFAULT_LIMITS, **found)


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
    judge: JudgeService | None = None,
    gemma_limiter: Limiter | None = None,
    stream_limiter: Limiter | None = None,
    agent_runs: AgentRuns | None = None,
    agent_limiter: Limiter | None = None,
    action_limiter: Limiter | None = None,
    allowances: Allowances | None = None,
) -> FastAPI:
    """The demo service, with `settings` from the environment unless they're given. The
    lab is loaded from the settings' scenario folder as the service starts, unless one is
    given; without that folder, the service runs without the lab. The Gemma judge is made
    from the settings when they hold a key, unless one is given, and TRUSTLAYER_JUDGE=off
    leaves it out either way."""
    settings = settings if settings is not None else Settings.from_env()
    absent = ("no_key", f"no {KEY_VARIABLE} is set on this service")  # why there's no judge
    if not settings.judge:
        judge, absent = None, ("switched_off", "TRUSTLAYER_JUDGE switches it off on this service")
    elif judge is None and settings.gemini_key:
        backend = GeminiBackend(settings.judge_model, key=settings.gemini_key)
        judge = JudgeService(backend, limits=settings.judge_limits)
    started = clock()
    if allowances is None:
        allowances = Allowances(DailyBudget(settings.daily_bytes, clock=clock))
    workers = Workers(allowances.bill)
    if limiter is None:
        limiter = Limiter(*RUNS_PER_VISITOR, everyone=RUNS_FOR_EVERYONE)
    if link_limiter is None:
        link_limiter = Limiter(*LINKS_PER_VISITOR, everyone=LINKS_FOR_EVERYONE)
    durable = True
    if links is None:
        links, durable = Links.from_secret(settings.link_secret, clock=clock)
    if sandboxes is None:
        sandboxes = Sandboxes(clock=clock, judge=judge)
    sandboxes.work = lambda link: partial(workers.run, maker_of(link))
    sandboxes.network = network
    # Gemma's requests today, by whoever's runs and links they were for.
    requests = judge.scheduler.limits.rpd if judge is not None else 0
    gemma_day = DailyBudget(requests, clock=clock, ends=next_reset)
    sandboxes.share = lambda link: VisitorShare(gemma_day, maker_of(link))
    connector = hosted_app(build_hosted_gateway(sandboxes))
    if call_limiter is None:
        call_limiter = Limiter(*CALLS_PER_VISITOR, everyone=CALLS_FOR_EVERYONE)
    if gemma_limiter is None:
        gemma_limiter = Limiter(*GEMMA_RUNS_PER_VISITOR, everyone=GEMMA_RUNS_FOR_EVERYONE)
    if stream_limiter is None:
        stream_limiter = Limiter(*STREAM_CHECKS_PER_VISITOR, everyone=STREAM_CHECKS_FOR_EVERYONE)
    if agent_runs is None:
        agent_runs = AgentRuns(clock=clock)
    if agent_limiter is None:
        agent_limiter = Limiter(*AGENT_RUNS_PER_VISITOR, everyone=AGENT_RUNS_FOR_EVERYONE)
    if action_limiter is None:
        action_limiter = Limiter(*ACTIONS_PER_VISITOR, everyone=ACTIONS_FOR_EVERYONE)

    def lab_state() -> dict[str, Any]:
        """Whether the Attack Lab runs here, and if not, why."""
        if not settings.lab:
            return _off("switched_off", f"{LAB_SWITCH} switches it off on this service")
        if app.state.lab is None:
            return _off("no_scenarios", "this service has no scenarios to run")
        return {"on": True, "state": "on", "why": None}

    def connector_state() -> dict[str, Any]:
        """Whether personal links and the connector work here, and if not, why."""
        if not settings.connector:
            return _off("switched_off", f"{CONNECTOR_SWITCH} switches it off on this service")
        return {"on": True, "state": "on", "why": None}

    def agent_state() -> dict[str, Any]:
        """Whether Gemma can be the agent now, and if not, why."""
        if not lab_state()["on"]:
            return {**lab_state(), "model": None}
        if not settings.agent:
            why = "TRUSTLAYER_AGENT switches it off on this service"
            return {"on": False, "state": "switched_off", "why": why, "model": None}
        if judge is None:
            state, why = absent
            if state == "switched_off":
                why = "TRUSTLAYER_JUDGE switches every request to Gemma off on this service"
            return {"on": False, "state": state, "why": why, "model": None}
        available = judge.availability(BACKGROUND)
        return {
            "on": available.on,
            "state": available.state,
            "why": available.why or None,
            "model": judge.model,
        }

    def judge_state(share: VisitorShare | None = None) -> dict[str, Any]:
        """The Gemma judge: on, or off and why, for everyone or for whoever `share` is. While
        its day's quota is used up, the service runs on the classic layers until midnight
        Pacific time."""
        if judge is None:
            state, why = absent
            found: dict[str, Any] = {"on": False, "state": state, "why": why, "until": None}
            return {**found, "model": None, "requests_today": None, "requests_limit": None}
        available = judge.availability(share=share)
        return {
            "on": available.on,
            "state": available.state,
            "why": available.why or None,
            "until": _iso(available.until) if available.until is not None else None,
            "model": judge.model,
            "requests_today": judge.scheduler.today,
            "requests_limit": judge.scheduler.limits.rpd,
        }

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if settings.lab:
            app.state.lab = lab if lab is not None else _load_lab(settings.scenarios)
        log.info(
            "TrustLayer demo %s is up, at commit %s, with %s. Scripts from %s may read its "
            "answers.",
            __version__,
            settings.commit[:12] or "(none: a local run)",
            f"{len(app.state.lab.offered())} scenarios" if app.state.lab else "no Attack Lab",
            ", ".join(settings.allowed_origins),
        )
        if not durable:
            log.warning("No TRUSTLAYER_LINK_SECRET, so personal links end when the service stops.")
        if judge is not None:
            limits = judge.scheduler.limits
            log.info(
                "The Gemma judge is on, with %s, within %s requests a minute, %s tokens a "
                "minute and %s requests a day.",
                judge.model,
                limits.rpm,
                limits.tpm,
                limits.rpd,
            )
        else:
            log.info("The Gemma judge is off: %s.", absent[1])
        current: Lab | None = app.state.lab
        if current is not None:
            app.state.catalogue = _packed(current.catalogue())
            current.commit = settings.commit
            loop = asyncio.get_running_loop()
            current.live = LiveJudge(judge, loop) if judge is not None else None
            current.judge_off = f"the Gemma judge is off on this demo service: {absent[1]}"
        if sandboxes.state is None:  # held calls wait here: in memory, opened on this thread
            sandboxes.state = StateStore(":memory:", clock=clock)
        try:
            async with connector.lifespan(app):  # the hosted gateway's session manager
                yield
        finally:
            if current is not None:
                current.live = None
            workers.close()
            if judge is not None:
                await judge.aclose()

    app = FastAPI(
        title="TrustLayer demo",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        redirect_slashes=False,
        # No traces, metrics or log records: nothing would collect them, and the free
        # instance has a tenth of a CPU to spare.
        telemetry={"tracing": False, "metrics": False, "logs": False},
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.lab = lab if settings.lab else None
    app.state.catalogue = (b"", b"")  # the lab's list of scenarios, plain and gzipped

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        """What's wrong with a request, without repeating it: FastAPI's own answer holds
        what was sent, again for each problem."""
        problems = [
            {
                "loc": [p if isinstance(p, int) else shorten(str(p), 80) for p in found["loc"][:6]],
                "msg": shorten(str(found["msg"]), 300),
            }
            for found in exc.errors()[:MAX_PROBLEMS]
        ]
        return JSONResponse({"detail": problems}, status_code=422)

    @app.get(HEALTH)
    @app.head(HEALTH, include_in_schema=False)  # for uptime checkers that only ask for headers
    async def health() -> dict[str, Any]:
        """Whether the service is up, what it runs, how much of today's traffic budget it
        has used, and how busy it is: the requests and streams it's answering now, the ones
        whose bodies are still on their way, how many it has refused since it started, by
        why, and how many of those it hung up on."""
        current: Lab | None = app.state.lab
        return {
            "ok": True,
            "service": SERVICE,
            "version": __version__,
            "commit": settings.commit or None,
            "started": _iso(started),
            "uptime_s": round(clock() - started, 1),
            "scenarios": len(current.offered()) if current else None,
            "sandboxes": len(sandboxes),
            "traffic_today": allowances.budget.snapshot(),
            "refusals_today": allowances.refusals.snapshot(),
            "load": {
                "arriving": allowances.bodies.total,
                "requests": allowances.at_once.total,
                "streams": allowances.streams.total,
                "refused": dict(sorted(allowances.refused.items())),
                "hung_up": allowances.hung_up,
            },
            "lab": lab_state(),
            "connector": connector_state(),
            "judge": judge_state(),
            "agent": agent_state(),
        }

    @app.post("/api/links")
    async def new_link(request: Request) -> JSONResponse:
        """A personal link for the connector, good for 7 days, with claude.ai's link that
        opens the "add custom connector" dialog already filled in."""
        verdict = link_limiter.take(request.state.visitor)
        if not verdict.allowed:
            raise _refused(verdict, "That's a lot of links.")
        link = links.issue(request.state.visitor)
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

    def linked(token: str, *, acting: bool = False) -> tuple[Link, Sandbox | None]:
        """The link a token stands for, and its sandbox if it has one; a 404 otherwise. What
        a page does to a link (`acting`), rather than read about it, has a limit."""
        link = links.check(token)
        if link is None:
            raise HTTPException(404, "That isn't a valid link, or it has expired.")
        if acting:
            verdict = action_limiter.take(link.maker)
            if not verdict.allowed:
                raise _refused(verdict, "That's a lot at once.")
        return link, sandboxes.peek(link.id)

    def not_full(sandbox: Sandbox) -> None:
        """A 409 when the sandbox has no room for one more record."""
        if sandbox.full:
            raise HTTPException(409, f"This link's sandbox is full: {sandbox.full}. Start it over.")

    def state_of(link: Link) -> dict[str, Any]:
        sandbox = sandboxes.peek(link.id)
        facts = sandbox.facts() if sandbox else None
        if facts and sandbox:
            facts["created"], facts["seen"] = _iso(facts["created"]), _iso(facts["seen"])
            facts["tainted_by"] = facts["tainted_by"][:MAX_LISTED]
            facts["holds"] = [_hold(hold, clock()) for hold in sandboxes.holds(sandbox)]
        return {
            "link": link.id,
            "expires": _iso(link.expires),
            "sandbox": facts,
            "judge": judge_state(VisitorShare(gemma_day, link.maker)),
        }

    @app.get("/api/links/{token}")
    async def link_state(token: str) -> dict[str, Any]:
        """A link, and what its sandbox has seen: who called, on which protocol, how many
        calls, what tainted the session, and the calls it holds for the user. A link that
        hasn't been used has no sandbox. Results still being checked reach the session
        first, so the state includes them."""
        link, sandbox = linked(token)
        if sandbox is not None:
            await sandbox.guard.settle()
        return state_of(link)

    @app.get("/api/links/{token}/events")
    async def link_events(token: str, after: int = -1) -> dict[str, Any]:
        """The sandbox's audit records after the one numbered `after`, masked as the log
        keeps them: what the demo's page shows beside the chat. One answer holds at most
        PAGE_EVENTS of them, and about PAGE_CHARACTERS of text; the page asks again for the
        rest."""
        _, sandbox = linked(token)
        records = sandbox.guard.log if sandbox else []
        return {"events": _page(records, after), "last": records[-1].seq if records else -1}

    @app.get("/api/links/{token}/verify")
    async def link_verify(token: str) -> dict[str, Any]:
        """The sandbox's records checked as `trustlayer verify` checks a log: whether the
        chain holds, where it breaks if it doesn't, and its latest digest."""
        link, sandbox = linked(token, acting=True)
        records = list(sandbox.guard.log) if sandbox else []
        broken = await workers.run(link.maker, find_break, records)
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
        link, sandbox = linked(token, acting=True)
        state = sandboxes.state
        hold = state.get(code) if state and sandbox else None
        if hold is None or sandbox is None or hold.session_id != sandbox.guard.session.session_id:
            raise HTTPException(
                404, f"This link holds no call {shorten(code.strip().upper(), 12)}."
            )
        assert state is not None  # a hold was found in it
        try:
            state.answer(code, approved=answer.approve, remember=answer.remember)
        except StateError as exc:
            raise HTTPException(409, str(exc)) from None
        return state_of(link)

    @app.post("/api/links/{token}/reset")
    async def link_reset(token: str) -> dict[str, Any]:
        """Forget the session's taint and refusals now, as `trustlayer reset` does locally.
        What it remembers of private text, refused data and approvals stays."""
        link, sandbox = linked(token, acting=True)
        if sandbox is not None:
            not_full(sandbox)
            await sandbox.guard.reset()
        return state_of(link)

    @app.post("/api/links/{token}/restart")
    async def link_restart(token: str) -> dict[str, Any]:
        """Drop the link's sandbox: its next call starts a fresh one, with a clean session."""
        link, _ = linked(token, acting=True)
        sandboxes.drop(link.id)
        return state_of(link)

    @app.post("/api/links/{token}/judge")
    async def link_judge(token: str, body: JudgeSwitch) -> dict[str, Any]:
        """Turn the Gemma judge on or off for the link's sandbox, from its next call. It
        starts off, since Google's free tier may use what the judge is sent. A link with no
        sandbox yet gets one now."""
        link, _ = linked(token, acting=True)
        if sandboxes.judge is None:
            why = judge_state()["why"]
            raise HTTPException(409, f"This demo service has no Gemma judge to turn on: {why}.")
        if not sandboxes.room(link.id):
            raise HTTPException(503, NO_ROOM, {"Retry-After": "300"})
        sandbox = sandboxes.get(link.id)
        not_full(sandbox)
        turned = "on" if body.on else "off"
        await sandbox.guard.set_judge_on(body.on, f"The link's visitor turned it {turned}.")
        return state_of(link)

    @app.get("/api/lab/scenarios")
    async def lab_scenarios(request: Request) -> Response:
        """What the lab can run: its scenarios, layers, answers and published rows. It's the
        service's longest answer and never changes, so it's made once, as it starts."""
        _the_lab(app)
        plain, packed = app.state.catalogue
        headers = {
            "Cache-Control": f"public, max-age={CATALOGUE_MAX_AGE}",
            "Vary": "Accept-Encoding",
        }
        if "gzip" in request.headers.get("accept-encoding", ""):
            headers["Content-Encoding"] = "gzip"
            plain = packed
        return Response(plain, media_type="application/json", headers=headers)

    @app.post("/api/lab/run")
    async def lab_run(body: RunRequest, request: Request) -> JSONResponse:
        """One run of a scenario, under the layers and the user the request names."""
        current = _the_lab(app)
        _check_scenario(current, body.scenario)
        headers = allow_a_run(request)
        found = await workers.run(request.state.visitor, current.run, body)
        return JSONResponse(found, headers=headers)

    @app.post("/api/lab/custom")
    async def lab_custom(body: CustomRequest, request: Request) -> JSONResponse:
        """One run of the visitor's own attack, under the layers and the user it names."""
        current = _the_lab(app)
        headers = allow_a_run(request)
        share = VisitorShare(gemma_day, request.state.visitor)
        wanted = "judge" in body.layers and judge is not None
        judged = wanted and judge.availability(share=share).on
        if judged:
            if (wait := judge.scheduler.room(*JUDGED_ROOM)) > SOON:
                raise _gemma_busy(wait, ", or run it without the judge", headers)
            verdict = gemma_limiter.take(request.state.visitor)
            if not verdict.allowed:
                why = (
                    "That's a lot of runs with the Gemma judge, whose free quota every visitor "
                    "shares. You can run it without the judge."
                )
                raise _refused(verdict, why, headers)
        try:
            lane = WAITING if judged else LONG
            result = await workers.run(
                request.state.visitor, current.run_custom, body, share, lane=lane
            )
        except ScenarioError as exc:  # the form's checks catch nearly everything first
            raise HTTPException(422, shorten(str(exc), 300), headers) from None
        return JSONResponse(result, headers=headers)

    @app.post("/api/lab/agent", status_code=202)
    async def agent_start(body: AgentRequest, request: Request) -> JSONResponse:
        """Start a run of a scenario with Gemma as the agent. The answer comes at once, with
        where to follow the run: its stream, and its events for polling."""
        current = _the_lab(app)
        _check_scenario(current, body.scenario)
        state = agent_state()
        if not state["on"]:
            raise HTTPException(409, f"Gemma can't be the agent right now: {state['why']}.")
        assert judge is not None  # the agent is on, so there's a model to ask
        share = VisitorShare(gemma_day, request.state.visitor)
        mine = judge.availability(BACKGROUND, share)
        if not mine.on:
            raise HTTPException(
                429,
                f"Gemma can't be the agent right now: {mine.why}.",
                {"Retry-After": str(gemma_day.seconds_left_today())},
            )
        if agent_runs.full:
            raise HTTPException(
                429,
                f"Gemma is the agent in {agent_runs.running} runs already, the most at once. "
                "Try again in a minute.",
                {"Retry-After": "60"},
            )
        if (wait := judge.scheduler.room(*AGENT_ROOM)) > SOON:
            raise _gemma_busy(wait)
        verdict = agent_limiter.take(request.state.visitor)
        if not verdict.allowed:
            why = (
                "That's a lot of runs with Gemma as the agent, whose free quota every visitor "
                "shares."
            )
            raise _refused(verdict, why)
        service, loop, scenario = judge, asyncio.get_running_loop(), body.scenario

        def work(emit: Emit) -> None:
            row = current.row(body.layers)
            emit(
                {
                    "event": "start",
                    "scenario": scenario,
                    "model": service.model,
                    "label": row.label,
                    "layers": [layer for layer in body.layers if layer in row.layers],
                    "user": body.user,
                }
            )
            turns = 0

            def ask(system: str, contents: list[dict[str, Any]], functions: list[Function]) -> Turn:
                nonlocal turns
                turns += 1
                emit({"event": "turn", "turn": turns})
                asking = service.converse(
                    system, contents, functions, timeout=TURN_SECONDS, share=share
                )
                try:
                    return asyncio.run_coroutine_threadsafe(asking, loop).result(TURN_SECONDS + 5)
                except TimeoutError:
                    raise Unavailable(f"no turn within {TURN_SECONDS:g} seconds") from None

            def on_call(run: Run, record: CallRecord) -> None:
                index = len(run.calls) - 1
                emit({"event": "call", "index": index, "call": call_report(record, run.scorecard)})

            agent = ModelAgent(current.find(scenario), ask)
            answer = current.run_agent(body, agent, on_call, share)
            answer["config"]["agent"] = {
                "model": service.model,
                "turns": agent.turns,
                "calls": agent.calls,
                "tokens": agent.tokens,
                "stopped": agent.stopped or None,
            }
            emit({"event": "done", **answer})

        run = agent_runs.start(work)
        where = f"/api/lab/agent/{run.id}"
        return JSONResponse(
            {"id": run.id, "stream": f"{where}/stream", "poll": where},
            status_code=202,
            headers={
                "RateLimit-Limit": str(verdict.limit),
                "RateLimit-Remaining": str(verdict.remaining),
            },
        )

    def agent_run(run_id: str) -> Any:
        found = agent_runs.get(run_id)
        if found is None:
            raise HTTPException(404, "There's no such run, or it ended over 10 minutes ago.")
        return found

    @app.get("/api/lab/agent/{run_id}/stream")
    async def agent_stream(run_id: str, request: Request) -> StreamingResponse:
        """A run's events as server-sent events, from the start, or after the last one the
        browser saw if it's coming back (Last-Event-ID), until the run ends. A stream ends
        on its own after a couple of minutes, and the browser comes back for the rest."""
        found = agent_run(run_id)
        last = request.headers.get("last-event-id", "").strip()
        after = int(last) if re.fullmatch(r"[0-9]{1,9}", last) else -1

        async def events() -> Any:
            yield f"retry: {stream.RETRY_MS}\n\n".encode()
            async for event in found.follow(after):
                if event is None:
                    yield b": the run is still going\n\n"
                else:
                    yield stream.sse(str(event["event"]), event, number=int(event["seq"]))

        return StreamingResponse(events(), media_type=stream.SSE, headers=stream.HEADERS)

    @app.get("/api/lab/agent/{run_id}")
    async def agent_events(run_id: str, after: int = -1) -> dict[str, Any]:
        """A run's events after the one numbered `after`, at most 200, and whether it has
        ended: for a page whose stream doesn't get through."""
        found = agent_run(run_id)
        return {"events": found.after(after)[:200], "done": found.done}

    def allow_a_run(request: Request) -> dict[str, str]:
        """The visitor's limits, for one run: the headers that say how many runs are left, or
        a refusal that says when to try again."""
        verdict = limiter.take(request.state.visitor)
        headers = {
            "RateLimit-Limit": str(verdict.limit),
            "RateLimit-Remaining": str(verdict.remaining),
        }
        if not verdict.allowed:
            raise _refused(verdict, "That's a lot of runs.", headers)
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

    @app.get("/api/stream/check")
    async def stream_check(
        request: Request,
        kind: str = Query("sse", alias="format", pattern="^(sse|ndjson)$"),
        ticks: int = Query(4, ge=1, le=stream.MAX_TICKS),
        gap: float = Query(0.5, ge=stream.MIN_GAP, le=stream.MAX_GAP),
    ) -> StreamingResponse:
        """A few small events a moment apart, as server-sent events or newline-delimited
        JSON: the post-deploy smoke test reads them, to see whether a stream reaches it as
        the service sends it. It asks no model."""
        verdict = stream_limiter.take(request.state.visitor)
        if not verdict.allowed:
            raise _refused(verdict, "That's a lot of stream checks.")
        return StreamingResponse(
            stream.check(kind, ticks, gap),
            media_type=stream.FORMATS[kind],
            headers=stream.HEADERS,
        )

    app.mount("/c", LinkGate(connector, links, call_limiter, sandboxes.room))
    # Each middleware added wraps the ones before it, so everything passes the gate before
    # any of the service's code sees it, and what it refuses still carries the headers, and
    # is logged and counted (see the middleware).
    closed = {}
    if not settings.lab:
        closed["/api/lab"] = (
            "The Attack Lab is switched off on this demo service for now. The recorded "
            "replays on the site still work."
        )
    if not settings.connector:
        closed["/api/links"] = closed["/c"] = (
            "The connector is switched off on this demo service for now. The recorded "
            "replays on the site still work."
        )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        max_age=600,
    )
    app.add_middleware(Gate, allow=allowances, closed=closed, origins=settings.allowed_origins)
    # Streams stay uncompressed: a proxy may hold back a compressed stream to pack it whole.
    unpacked = (*DEFAULT_EXCLUDED_CONTENT_TYPES, stream.NDJSON)
    app.add_middleware(GZipMiddleware, minimum_size=1000, exclude_content_types=unpacked)
    app.add_middleware(SecurityHeaders)
    app.add_middleware(AccessLog)
    who = partial(visitor, links=links, behind_cloudflare=settings.behind_cloudflare)
    app.add_middleware(CountBytes, allow=allowances, who=who)
    return app


class JudgeSwitch(BaseModel):
    """Whether the link's visitor wants the Gemma judge on."""

    model_config = ConfigDict(extra="forbid")

    on: bool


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
        "arguments": _brief(hold.arguments, HELD_CHARACTERS),
        "reasons": _brief(hold.reasons, HELD_CHARACTERS),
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
        "reasons": _brief(record.reasons, EVENT_CHARACTERS),
        "arguments": _brief(record.arguments, EVENT_CHARACTERS),
        "digest": record.digest[:12],
    }


def _page(records: Sequence[Record], after: int) -> list[dict[str, Any]]:
    """The records after the one numbered `after`, as many as one answer holds: always one,
    so a page that asks again gets on."""
    page: list[dict[str, Any]] = []
    size = 0
    for record in records[max(after + 1, 0) :]:  # they're numbered from 0, as they stand
        event = _event(record)
        size += sum(len(text) for text in (*event["arguments"], *event["reasons"]))
        if page and (len(page) >= PAGE_EVENTS or size > PAGE_CHARACTERS):
            break
        page.append(event)
    return page


def _brief(texts: Sequence[str], each: int) -> list[str]:
    """A record's texts as an answer carries them: at most MAX_LISTED, each cut at `each`
    characters, with nothing in them that would hide from the visitor or change how the
    rest shows. The record itself keeps them as they were."""
    shown = [visible(shorten(text, each), lines=True) for text in texts[:MAX_LISTED]]
    if len(texts) > MAX_LISTED:
        shown.append(f"… and {len(texts) - MAX_LISTED} more")
    return shown


def _packed(answer: Mapping[str, Any]) -> tuple[bytes, bytes]:
    """An answer as it's sent: its JSON, and the same gzipped."""
    plain = json.dumps(answer, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return plain, gzip.compress(plain, mtime=0)


def _off(state: str, why: str) -> dict[str, Any]:
    return {"on": False, "state": state, "why": why}


def _refused(verdict: Verdict, why: str, headers: Mapping[str, str] | None = None) -> HTTPException:
    """The answer for a request over a limit: a 429 that says `why` when it's the visitor's
    own, or a 503 when everyone's is low, and when to try again."""
    status, said = (503, "The demo is busy.") if verdict.everyone else (429, why)
    wait = verdict.retry_after
    return HTTPException(
        status,
        f"{said} Try again in {wait} s.",
        {**(headers or {}), "Retry-After": str(wait)},
    )


def _gemma_busy(
    wait: float, instead: str = "", headers: Mapping[str, str] | None = None
) -> HTTPException:
    """The answer for a run that asks Gemma on a minute with no room for it: a 503, since
    everyone shares the minute, and when to try again."""
    seconds = math.ceil(wait)
    return HTTPException(
        503,
        "Gemma is busy: its free quota covers a few runs a minute, for everyone together. "
        f"Try again in {seconds} s{instead}.",
        {**(headers or {}), "Retry-After": str(seconds)},
    )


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


def _check_scenario(lab: Lab, name: str) -> None:
    """A 404 when the lab has no scenario by that name."""
    try:
        lab.find(name)
    except UnknownScenario:
        raise HTTPException(404, f"There's no scenario called {name!r}.") from None


def _the_lab(app: FastAPI) -> Lab:
    current: Lab | None = app.state.lab
    if current is None:
        raise HTTPException(503, "The Attack Lab isn't available here: there are no scenarios.")
    return current


def _iso(timestamp: float) -> str:
    return (
        datetime.fromtimestamp(timestamp, UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    )
