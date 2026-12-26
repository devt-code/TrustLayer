"""The connector's door: checks a personal link before a request reaches the MCP endpoint.

Requests to `/c/<token>/mcp` come here once the gate has let them in (see
`trustlayer.api.middleware`). A token that isn't a valid, unexpired link gets a 404, and
so does any other path under `/c`. A GET is someone opening the address in a browser: the
endpoint offers no event stream, so MCP's streamable HTTP has it answer 405, and the door
adds a note that the address is for Claude, with how to add it. Calls have a limit of their
own, and count for whoever made the link: claude.ai sends every user's calls from
Anthropic's shared addresses, so the address they come from says nothing here. A link that
has no sandbox yet gets a 503 while there's no room for one. Then the link's id goes into the
request's state, where the hosted gateway finds the link's sandbox
(`trustlayer.gateway.hosted`).
"""

from __future__ import annotations

from collections.abc import Callable

from starlette.types import ASGIApp, Receive, Scope, Send

from trustlayer.api.limits import CONNECTOR, Limiter
from trustlayer.api.links import Links
from trustlayer.api.middleware import refuse
from trustlayer.gateway.hosted import LINK, NO_ROOM

SITE = "https://devt-code.github.io/TrustLayer/"
CONNECT_PAGE = f"{SITE}replay/#/connect"
BROWSER_NOTE = (
    "This is the address of a TrustLayer demo connector. It's for Claude, not for a "
    "browser: Claude talks to it with POST requests, so a browser gets only this note.\n"
    "\n"
    "To use it, add it to Claude. In claude.ai, open Customize, then Connectors, choose + "
    "and Add custom connector, paste this address as the server URL, and keep No sign-in. "
    f"The demo page can fill that in for you: {CONNECT_PAGE}\n"
)


class LinkGate:
    """An ASGI wrapper around the hosted gateway's app. `room` says whether a link has a
    sandbox, or could get one now."""

    def __init__(
        self, app: ASGIApp, links: Links, limiter: Limiter, room: Callable[[str], bool]
    ) -> None:
        self.app = app
        self.links = links
        self.limiter = limiter
        self.room = room

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        found = CONNECTOR.fullmatch(scope.get("path", ""))
        link = self.links.check(found.group(1)) if found else None
        if link is None:
            await refuse(
                send,
                404,
                "This isn't a valid TrustLayer demo link, or it has expired. Get a new one "
                f"on the demo page: {SITE}",
            )
            return
        if scope.get("method") in ("GET", "HEAD"):
            await _browser_note(send, head=scope["method"] == "HEAD")
            return
        verdict = self.limiter.take(link.maker)
        if not verdict.allowed:
            wait = verdict.retry_after
            status, why = (503, "The demo") if verdict.everyone else (429, "This link")
            await refuse(send, status, f"{why} is busy. Try again in {wait} s.", wait)
            return
        if not self.room(link.id):
            await refuse(send, 503, NO_ROOM, 300)
            return
        scope.setdefault("state", {})[LINK] = link.id
        await self.app(scope, receive, send)


async def _browser_note(send: Send, head: bool) -> None:
    """A 405, as MCP allows from a server with no event stream, with a note for a person
    who opened the address in a browser. It costs the link nothing from its limit."""
    body = BROWSER_NOTE.encode("utf-8")
    raw = [
        (b"content-type", b"text/plain; charset=utf-8"),
        (b"content-length", str(len(body)).encode()),
        (b"allow", b"POST"),
    ]
    await send({"type": "http.response.start", "status": 405, "headers": raw})
    await send({"type": "http.response.body", "body": b"" if head else body})
