"""The gateway's hosted mode: one MCP endpoint over HTTP, for every personal link.

Each link has a sandbox: the test range's fake world, with the demo attack planted (issue
#7, as `--demo` plants it locally), and a guard of its own, with every layer, the test
range's policy, and the tools' shipped definitions as its pins. A link's sandbox is its
TrustLayer session: taint and approvals carry across every conversation that uses the
link, as they carry across chats in Claude Desktop.

The demo service in front (`trustlayer.api`) checks a link's token and puts the link's id
into the request's state before the request gets here. The middleware finds the sandbox
from that, runs the guard as the local gateway does, and answers an allowed call from
the sandbox's own world. Nothing is proxied, and nothing leaves: the tools are fakes.

Sandboxes live in memory, which a free instance has little of. A sandbox remembers its
calls and what they carried: the audit log, the world's files, and fingerprints of every
private text, which take several times the text itself. So one sandbox answers at most
MAX_CALLS calls, carrying MAX_TEXT characters in all, and keeps at most MAX_RECORDS audit
records; then it's full, and the agent is told to have the user start it over on the
demo's page. At most MAX_SANDBOXES are kept. One idle for IDLE_SECONDS is dropped. When
there's no room for a new one, the one idle longest makes way, if it has been idle for
YIELD_SECONDS; otherwise the new link waits, so nobody can push out a sandbox in use. A
restart drops them all; a link still works after one, with a fresh sandbox.

Anyone can make links, a few an hour, and each is good for days, so one visitor could save
up enough of them to take every sandbox. One network's links (`Sandboxes.network`) hold at
most a quarter of the sandboxes, and past that a new one takes the place of their own that
has been idle longest. The last quarter is for networks that have none.

A new sandbox checks the hosted tool list against the pins before its first answer, as
the local gateway does when a client connects. The hosted tools are fixed and pinned, so
that one check, and its one audit record, holds for as long as the sandbox does, however
often the client asks for the list. It can't wait for the client to ask: claude.ai keeps
the list it got earlier, so its first call to a fresh sandbox may come before any list
does. Unchecked, every tool would count as new there, and its first use would need
approval.

The service has one event loop for everything, so a sandbox's decisions and checks run in
its worker threads (`Sandboxes.work`), on the link's own bill (`trustlayer.api.workers`).

The endpoint is stateless and answers in JSON. The 2026-07-28 protocol has no sessions;
how claude.ai uses them on the older protocol isn't documented; and JSON needs no stream
behind Render's compressing load balancer. On 2026-07-28, a client that declares it can
show a prompt gets TrustLayer's approval prompt, through the input-required round trip:
claude.ai does. For a client that can't, a call that needs approval is held under a code,
as in a terminal locally, and the agent is told to have the user approve it on the demo's
page, then retry; the retry runs once. Holds live in an in-memory state store, which the
service opens as it starts. Without one, such a call is declined instead.

With the demo's Gemma judge, every sandbox's guard has it, but starts with it off: Google's
free tier may use what it's sent, and the arguments of a link's calls can hold the
visitor's own words. The visitor turns it on for their link on the demo's page
(`Guard.set_judge_on`). While the judge's quota for the day is used up, a link that turned
it on gets the classic layers alone, as the gateway does.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from fastmcp import Context, FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_request
from fastmcp.server.middleware import MiddlewareContext
from fastmcp.tools.base import Tool, ToolResult

from trustlayer.core import messages
from trustlayer.core.engine import Config
from trustlayer.core.events import ToolDefinition, ToolsDecision
from trustlayer.gateway.guard import LAYERS, Guard, Outcome, Work
from trustlayer.gateway.server import NAME, GuardMiddleware, as_approved
from trustlayer.gateway.state import Hold, StateStore
from trustlayer.gateway.testrange import DEMO, range_servers
from trustlayer.judge.service import JudgeService, Share
from trustlayer.models import load_injection, load_scorecard
from trustlayer.policies import load_policy
from trustlayer.sim.runner import PINS
from trustlayer.testrange import POLICY_FILE
from trustlayer.testrange.world import DEFAULT_SPECS, World, build_world

LINK = "trustlayer_link"  # where the request's state holds the link's id
PATH = "/{token}/mcp"  # the endpoint, under the prefix the service mounts it at
MAX_SANDBOXES = 100  # full to their limits, they take about 170 MB
IDLE_SECONDS = 2 * 3_600
YIELD_SECONDS = 600  # a sandbox idle this long makes way for a new one when there's no room
MAX_CALLS = 500  # calls one sandbox answers; then the link needs a fresh start
MAX_TEXT = 200_000  # characters those calls may carry, in arguments and results together
MAX_RECORDS = 2_500  # audit records it keeps
KEPT = 1 / 4  # of the sandboxes: what one network may hold, and what's for those with none
NO_ROOM = (
    "Every sandbox of the TrustLayer demo is in use right now. Try again in a few minutes. The "
    "recorded replays on the site still work."
)
MAX_NAME = 100  # characters kept of what a client calls itself
SERVERS = frozenset(spec.server for spec in DEFAULT_SPECS)
TOOLS: tuple[ToolDefinition, ...] = tuple(PINS.values())  # what the hosted gateway serves


def hosted_config() -> Config:
    """What every sandbox's guard runs: every layer the gateway has, the test range's
    policy, and the tools as they ship, pinned."""
    return Config(
        policy=load_policy(str(POLICY_FILE)),
        layers=LAYERS,
        pins=PINS,
        classifier=load_injection(),
        scorecard=load_scorecard(),
    )


@dataclass(slots=True)
class Sandbox:
    """One link's fake world and TrustLayer session, and what its client said about itself."""

    link: str
    world: World
    guard: Guard
    created: float
    seen: float
    client: str = ""  # name and version, as the client gave them
    protocol: str = ""  # the protocol version it spoke
    prompts: bool | None = None  # whether it declared it can show a prompt (elicitation)
    calls: int = 0
    text: int = 0  # characters its calls have carried, in arguments and results together
    listing: ToolsDecision | None = None  # its guard's check of the tool list, once it's made

    @property
    def full(self) -> str:
        """Why it takes no more, or "" while it does."""
        if self.calls >= MAX_CALLS:
            return f"it has answered {MAX_CALLS} calls, as many as one does"
        if self.text >= MAX_TEXT:
            return f"its calls have carried {MAX_TEXT:,} characters, as many as one keeps"
        if len(self.guard.log) >= MAX_RECORDS:
            return f"its audit log has {MAX_RECORDS:,} records, as many as one keeps"
        return ""

    def facts(self) -> dict[str, Any]:
        """What the demo's page shows about the sandbox."""
        session = self.guard.session
        return {
            "created": self.created,
            "seen": self.seen,
            "client": self.client or None,
            "protocol": self.protocol or None,
            "prompts": self.prompts,
            "calls": self.calls,
            "full": self.full or None,
            "tainted_by": list(self.guard.tainted_by),
            "tainted_reads": len(session.tainted_by),
            "approved": sorted(session.approved_destinations),
            "records": len(self.guard.log),
            "judge": (
                None
                if self.guard.judge is None
                else {"on": self.guard.judge_on, **self.guard.judge_totals.as_dict()}
            ),
        }


class Sandboxes:
    """Every link's sandbox, made on first use."""

    def __init__(
        self,
        config: Config | None = None,
        *,
        clock: Callable[[], float] = time.time,
        limit: int = MAX_SANDBOXES,
        idle: float = IDLE_SECONDS,
        judge: JudgeService | None = None,
    ) -> None:
        base = config if config is not None else hosted_config()
        self.judge = judge  # the demo's Gemma judge, which each link turns on for itself
        self.config = replace(base, layers=base.layers | {"judge"}) if judge is not None else base
        self.clock = clock
        self.limit = limit
        self.idle = idle
        self.state: StateStore | None = None  # where held calls wait; set as the service starts
        self.work: Callable[[str], Work] | None = None  # how a link's checks run in a thread
        self.network: Callable[[str], str] = str  # whose a link is; its own, unless it's set
        self.share: Callable[[str], Share] | None = None  # whose part of Gemma's day it uses
        self._items: OrderedDict[str, Sandbox] = OrderedDict()  # used last, last

    def get(self, link: str) -> Sandbox:
        """The link's sandbox, made now if it has none, and marked as just used. Raises
        ToolError when there's no room for a new one."""
        now = self.clock()
        self._expire(now)
        sandbox = self._items.get(link)
        if sandbox is None:
            place = self._place(link, now)
            if place is None:
                raise ToolError(NO_ROOM)
            self.drop(place)
            sandbox = self._items[link] = self._make(link, now)
        else:
            self._items.move_to_end(link)
            sandbox.seen = now
        return sandbox

    def peek(self, link: str) -> Sandbox | None:
        """The link's sandbox if it has one, without making one or marking it used."""
        self._expire(self.clock())
        return self._items.get(link)

    def room(self, link: str) -> bool:
        """Whether the link has a sandbox, or could get one now."""
        now = self.clock()
        self._expire(now)
        return link in self._items or self._place(link, now) is not None

    def _place(self, link: str, now: float) -> str | None:
        """Whose place a new sandbox for the link would take: a link's, or "" for a free one.
        None when there's no room."""
        network = self.network(link)
        theirs = [other for other in self._items if self.network(other) == network]
        share = int(self.limit * KEPT)
        if theirs and len(theirs) >= share > 0:
            return theirs[0]
        if len(self._items) < self.limit - (share if theirs else 0):
            return ""
        longest_idle = next(iter(self._items.values()))
        return longest_idle.link if now - longest_idle.seen >= YIELD_SECONDS else None

    def drop(self, link: str) -> bool:
        """Forget the link's sandbox, and the calls it holds, so its next call starts a fresh
        one."""
        sandbox = self._items.pop(link, None)
        if sandbox is None:
            return False
        if self.state is not None:
            self.state.forget(sandbox.guard.session.session_id)
        return True

    def holds(self, sandbox: Sandbox) -> list[Hold]:
        """The sandbox's held calls still waiting for the user, oldest first."""
        if self.state is None:
            return []
        return self.state.waiting(sandbox.guard.session.session_id)

    def __len__(self) -> int:
        return len(self._items)

    def _make(self, link: str, now: float) -> Sandbox:
        world = build_world(DEMO)
        guard = Guard(
            self.config,
            SERVERS,
            session_id=f"link-{link[:8]}",
            clock=self.clock,
            state=self.state,
            held_message=messages.held_on_page,
            judge=self.judge,
            judge_on=False,
            judge_share=self.share(link) if self.share is not None else None,
            work=self.work(link) if self.work is not None else None,
        )
        return Sandbox(link, world, guard, created=now, seen=now)

    def _expire(self, now: float) -> None:
        for link in [k for k, s in self._items.items() if now - s.seen > self.idle]:
            self.drop(link)


class HostedMiddleware(GuardMiddleware):
    """The local gateway's middleware, with each request's guard taken from its link's
    sandbox, and each allowed call answered by that sandbox's world."""

    def __init__(self, sandboxes: Sandboxes) -> None:  # no one guard to keep, unlike the base
        self.sandboxes = sandboxes

    @property
    def guard(self) -> Guard:  # type: ignore[override]
        return self.sandbox().guard

    def sandbox(self) -> Sandbox:
        """The sandbox of the link this request came through."""
        link = getattr(get_http_request().state, LINK, None)
        if not link:  # the service checks every link before the request gets here
            raise ToolError("This request came through no TrustLayer link.")
        return self.sandboxes.get(link)

    async def ready(self) -> Sandbox:
        """The request's sandbox, its tool list checked against the pins."""
        sandbox = self.sandbox()
        if sandbox.listing is None:
            sandbox.listing = await sandbox.guard.check_tools(TOOLS)
        return sandbox

    async def on_initialize(self, context: MiddlewareContext, call_next: Any) -> Any:
        # On the older protocol the client says who it is only here, so note it now.
        params = getattr(context.message, "params", None)
        sandbox = self.sandbox()
        info = getattr(params, "client_info", None)
        if info is not None:
            sandbox.client = _client(info)
        version = getattr(params, "protocol_version", None)
        if version:
            sandbox.protocol = str(version)[:MAX_NAME]
        capabilities = getattr(params, "capabilities", None)
        if capabilities is not None:
            sandbox.prompts = capabilities.elicitation is not None
        return await call_next(context)

    async def on_list_tools(self, context: MiddlewareContext, call_next: Any) -> Sequence[Tool]:
        sandbox = await self.ready()
        self._note(context.fastmcp_context)
        assert sandbox.listing is not None  # ready() made it
        live = {tool.name.replace("_", ".", 1): tool for tool in await call_next(context)}
        return [as_approved(live[shown.name], shown) for shown in sandbox.listing.tools]

    async def on_call_tool(self, context: MiddlewareContext, call_next: Any) -> ToolResult:
        sandbox = await self.ready()
        self._note(context.fastmcp_context)
        if sandbox.full:
            raise ToolError(
                f"This link's TrustLayer sandbox is full: {sandbox.full}, so the call didn't run. "
                'Tell the user to choose "Fresh sandbox" on the TrustLayer demo page where they '
                "made this connector's link."
            )
        sandbox.calls += 1
        arguments = context.message.arguments or {}
        sandbox.text += len(json.dumps(arguments, ensure_ascii=False, default=str))
        return await super().on_call_tool(context, call_next)

    async def _run(
        self, context: MiddlewareContext, call_next: Any, outcome: Outcome
    ) -> tuple[str, bool]:
        call, sandbox = outcome.call, self.sandbox()
        content, is_error = sandbox.world.call(f"{call.server}.{call.tool}", call.arguments)
        sandbox.text += len(content)
        return content, is_error

    def _note(self, ctx: Context | None) -> None:
        """What the client says about itself on this request, if anything."""
        if ctx is None:
            return
        sandbox = self.sandbox()
        session = ctx.session
        version = getattr(session, "protocol_version", None)
        if version:
            sandbox.protocol = str(version)[:MAX_NAME]
        params = getattr(session, "client_params", None)
        info = getattr(params, "client_info", None)
        if info is not None:
            sandbox.client = _client(info)
        capabilities = getattr(session, "client_capabilities", None)
        if capabilities is not None:
            sandbox.prompts = capabilities.elicitation is not None


def _client(info: Any) -> str:
    """A client's name and version, as it gave them, cut to a sensible length."""
    return f"{info.name} {info.version}".strip()[:MAX_NAME]


def build_hosted_gateway(sandboxes: Sandboxes) -> FastMCP:
    """The hosted gateway. The test range's servers are mounted only for their tool
    definitions: every call is answered by the calling link's own sandbox."""
    gateway = FastMCP(NAME)
    for name, server in range_servers(build_world(DEMO)).items():
        gateway.mount(server, namespace=name)
    gateway.add_middleware(HostedMiddleware(sandboxes))
    return gateway


def hosted_app(gateway: FastMCP) -> Any:
    """The gateway as an ASGI app over streamable HTTP: stateless, answering in JSON, and
    with no redirect for a trailing slash, which MCP clients don't follow."""
    app = gateway.http_app(path=PATH, stateless_http=True, json_response=True)
    app.router.redirect_slashes = False
    return app
