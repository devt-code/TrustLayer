"""The connector's door: checks a personal link before a request reaches the MCP endpoint.

Requests to `/c/<token>/mcp` come here first. A token that isn't a valid, unexpired link
gets a 404, and so does any other path under `/c`. Past the day's traffic budget,
requests get a 503. Each link has a limit of its own: claude.ai sends every user's calls
from Anthropic's shared addresses, so the visitor's address says nothing here. Then the
link's id goes into the request's state, where the hosted gateway finds the link's
sandbox (`trustlayer.gateway.hosted`).
"""

from __future__ import annotations

import json
import re

from starlette.types import ASGIApp, Receive, Scope, Send

from trustlayer.api.limits import DailyBudget, Limiter
from trustlayer.api.links import Links
from trustlayer.gateway.hosted import LINK

SITE = "https://devt-code.github.io/TrustLayer/"
_PATH = re.compile(r"/([a-z2-7]+)/mcp")


class LinkGate:
    """An ASGI wrapper around the hosted gateway's app."""

    def __init__(self, app: ASGIApp, links: Links, limiter: Limiter, budget: DailyBudget) -> None:
        self.app = app
        self.links = links
        self.limiter = limiter
        self.budget = budget

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        found = _PATH.fullmatch(_route_path(scope))
        link = self.links.check(found.group(1)) if found else None
        if link is None:
            await _refuse(
                send,
                404,
                "This isn't a valid TrustLayer demo link, or it has expired. Get a new one "
                f"on the demo page: {SITE}",
            )
            return
        if self.budget.exhausted():
            await _refuse(
                send,
                503,
                "The demo has used today's traffic allowance. It answers again at 00:00 UTC.",
                {"retry-after": str(self.budget.seconds_left_today())},
            )
            return
        verdict = self.limiter.take(link.id)
        if not verdict.allowed:
            await _refuse(
                send,
                429,
                f"This link is busy. Try again in {verdict.retry_after} s.",
                {"retry-after": str(verdict.retry_after)},
            )
            return
        scope.setdefault("state", {})[LINK] = link.id
        await self.app(scope, receive, send)


def _route_path(scope: Scope) -> str:
    """The path inside the mount: Starlette keeps the full path and the mount's prefix
    apart."""
    path, root = scope.get("path", ""), scope.get("root_path", "")
    return path[len(root) :] if root and path.startswith(root) else path


async def _refuse(
    send: Send, status: int, message: str, headers: dict[str, str] | None = None
) -> None:
    body = json.dumps({"detail": message}).encode("utf-8")
    raw = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    raw += [(name.encode(), value.encode()) for name, value in (headers or {}).items()]
    await send({"type": "http.response.start", "status": status, "headers": raw})
    await send({"type": "http.response.body", "body": body})
