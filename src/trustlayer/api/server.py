"""How the demo service runs: one uvicorn process, and what it does with a connection.

uvicorn closes a connection that stays idle after an answer. But it waits forever for a
connection's first request, and for the rest of a request's headers, so a few hundred
connections that say nothing, or say it one letter at a time, would fill the server up.
`TimedConnection` puts a limit on both. Once a request's headers are in, the gate times the
rest: the body and the answer (`trustlayer.api.middleware`). It also lets the gate close a
connection without an answer, for when a flood has had its fill of refusals.

At most MAX_CONNECTIONS are open at once; past that, uvicorn answers with a plain 503. On
Render, visitors never connect here themselves: Render's proxy does, and it reuses its
connections, so idle ones stay open longer than uvicorn's usual 5 seconds. Closing one at
the moment the proxy reuses it would show the visitor a 502.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from typing import Any

import uvicorn
from starlette.types import Receive, Scope, Send
from uvicorn.protocols.http.h11_impl import H11Protocol

from trustlayer.api.app import create_app
from trustlayer.api.middleware import HANG_UP

DEFAULT_PORT = 8000
MAX_CONNECTIONS = 500
IDLE_SECONDS = 120  # an idle connection closes after this long
HEADER_SECONDS = 15.0  # for a request's headers to arrive, once its first byte has


class TimedConnection(H11Protocol):
    """uvicorn's HTTP/1.1 connection, with a limit on how long a request may take to begin,
    and to finish its headers, and with a way for the service to close it."""

    _due: asyncio.TimerHandle | None = None

    def connection_made(self, transport: asyncio.Transport) -> None:  # type: ignore[override]
        super().connection_made(transport)
        app = self.app

        async def with_hang_up(scope: Scope, receive: Receive, send: Send) -> None:
            scope.setdefault("extensions", {})[HANG_UP] = transport.abort
            await app(scope, receive, send)

        self.app = with_hang_up
        # Nothing asked yet: idle, as after an answer.
        self.timeout_keep_alive_task = self.loop.call_later(
            self.timeout_keep_alive, self.timeout_keep_alive_handler
        )

    def data_received(self, data: bytes) -> None:
        super().data_received(data)  # it also stops the idle timer
        if self.cycle is not None and not self.cycle.response_complete:
            self._stop()  # a request's headers are in, and it's being answered
        elif self._due is None and not self.transport.is_closing():
            self._due = self.loop.call_later(HEADER_SECONDS, self._give_up)

    def connection_lost(self, exc: Exception | None) -> None:
        self._stop()
        super().connection_lost(exc)

    def _stop(self) -> None:
        if self._due is not None:
            self._due.cancel()
            self._due = None

    def _give_up(self) -> None:
        self._due = None
        self.transport.close()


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
        "trustlayer.judge": {"handlers": ["stdout"], "level": "INFO", "propagate": False},
    },
}

# What uvicorn is started with, besides the address.
OPTIONS: dict[str, Any] = {
    # Always one worker: the service keeps its state in memory, and a second process would
    # keep a state of its own. Left alone, uvicorn takes the number from WEB_CONCURRENCY,
    # which Render may set.
    "workers": 1,
    "http": TimedConnection,
    "ws": "none",  # nothing here speaks WebSocket
    "limit_concurrency": MAX_CONNECTIONS,
    "timeout_keep_alive": IDLE_SECONDS,
    "timeout_graceful_shutdown": 20,
    # The address a client claims in X-Forwarded-For can be forged, so nothing reads it.
    "proxy_headers": False,
    "server_header": False,
    "access_log": False,  # the service writes its own, without addresses or tokens
    "log_config": LOG_CONFIG,
}


def serve(host: str = "127.0.0.1", port: int = DEFAULT_PORT) -> None:
    """Run the service until it's stopped."""
    uvicorn.run(create_app(), host=host, port=port, **OPTIONS)


def default_port(environ: Mapping[str, str] | None = None) -> int:
    """The port in `PORT`, as Render sets it, or 8000 for a local run."""
    env = os.environ if environ is None else environ
    raw = env.get("PORT", "").strip()
    if not raw:
        return DEFAULT_PORT
    if not raw.isdigit() or not 0 < int(raw) < 65536:
        raise ValueError(f"PORT must be a port number, not {raw!r}")
    return int(raw)
