"""The demo service's app: what every answer carries, and the health check.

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
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from trustlayer import __version__

SERVICE = "trustlayer-demo"
SITE = "https://devt-code.github.io/TrustLayer/"
SITE_ORIGIN = "https://devt-code.github.io"  # the demo pages' origin: the published site
HEALTH = "/healthz"
MAX_BODY = 16 * 1024  # bytes in one request body; the API's requests are small JSON
DEFAULT_PORT = 8000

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

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """`TRUSTLAYER_ALLOWED_ORIGINS`, separated by commas or spaces (the published site
        when unset), and `RENDER_GIT_COMMIT`, which Render sets."""
        env = os.environ if environ is None else environ
        origins = tuple(
            origin.rstrip("/")
            for origin in re.split(r"[\s,]+", env.get("TRUSTLAYER_ALLOWED_ORIGINS", ""))
            if origin.rstrip("/")
        )
        return cls(
            allowed_origins=origins or (SITE_ORIGIN,),
            commit=env.get("RENDER_GIT_COMMIT", "").strip(),
        )


def create_app(
    settings: Settings | None = None, *, clock: Callable[[], float] = time.time
) -> FastAPI:
    """The demo service, with `settings` from the environment unless they're given."""
    settings = settings if settings is not None else Settings.from_env()
    started = clock()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        log.info(
            "TrustLayer demo %s is up, at commit %s. Scripts from %s may read its answers.",
            __version__,
            settings.commit[:12] or "(none: a local run)",
            ", ".join(settings.allowed_origins),
        )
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

    @app.get(HEALTH)
    @app.head(HEALTH, include_in_schema=False)  # for uptime checkers that only ask for headers
    async def health() -> dict[str, Any]:
        """Whether the service is up, and which version and commit it runs."""
        return {
            "ok": True,
            "service": SERVICE,
            "version": __version__,
            "commit": settings.commit or None,
            "started": _iso(started),
            "uptime_s": round(clock() - started, 1),
        }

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
    # every answer, and the security headers go on every answer, CORS preflights included.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        max_age=600,
    )
    app.add_middleware(SecurityHeaders)
    app.add_middleware(AccessLog)
    return app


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
