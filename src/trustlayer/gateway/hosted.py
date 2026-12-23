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

Sandboxes live in memory. At most MAX_SANDBOXES are kept, the one used longest ago goes
first, and one idle for IDLE_SECONDS is dropped. A restart drops them all; a link still
works after one, with a fresh sandbox.

A new sandbox checks the hosted tool list against the pins before its first answer, as
the local gateway does when a client connects. The hosted tools are fixed and pinned, and
the gateway serves their list itself; but a client such as claude.ai keeps the list it got
earlier, so its first call to a fresh sandbox may come before any list does. Unchecked,
every tool would count as new there, and its first use would need approval.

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
from trustlayer.core.events import ToolDefinition
from trustlayer.gateway.guard import LAYERS, Guard, Outcome
from trustlayer.gateway.server import NAME, GuardMiddleware
from trustlayer.gateway.state import Hold, StateStore
from trustlayer.gateway.testrange import DEMO, range_servers
from trustlayer.judge.service import JudgeService
from trustlayer.models import load_injection, load_scorecard
from trustlayer.policies import load_policy
from trustlayer.sim.runner import PINS
from trustlayer.testrange import POLICY_FILE
from trustlayer.testrange.world import DEFAULT_SPECS, World, build_world

LINK = "trustlayer_link"  # where the request's state holds the link's id
PATH = "/{token}/mcp"  # the endpoint, under the prefix the service mounts it at
MAX_SANDBOXES = 200
IDLE_SECONDS = 2 * 3_600
MAX_CALLS = 500  # calls one sandbox answers; then the link needs a fresh start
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
    checked: bool = False  # whether its guard has checked the tool list yet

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
            "tainted_by": list(session.tainted_by),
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
        self._items: OrderedDict[str, Sandbox] = OrderedDict()

    def get(self, link: str) -> Sandbox:
        """The link's sandbox, made now if it has none, and marked as just used."""
        now = self.clock()
        self._expire(now)
        sandbox = self._items.get(link)
        if sandbox is None:
            sandbox = self._items[link] = self._make(link, now)
            while len(self._items) > self.limit:
                self._items.popitem(last=False)
        else:
            self._items.move_to_end(link)
            sandbox.seen = now
        return sandbox

    def peek(self, link: str) -> Sandbox | None:
        """The link's sandbox if it has one, without making one or marking it used."""
        self._expire(self.clock())
        return self._items.get(link)

    def drop(self, link: str) -> bool:
        """Forget the link's sandbox, so its next call starts a fresh one."""
        return self._items.pop(link, None) is not None

    def holds(self, sandbox: Sandbox) -> list[Hold]:
        """The sandbox's held calls still waiting for the user, oldest first."""
        if self.state is None:
            return []
        session = sandbox.guard.session.session_id
        return [hold for hold in self.state.waiting() if hold.session_id == session]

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
        )
        return Sandbox(link, world, guard, created=now, seen=now)

    def _expire(self, now: float) -> None:
        for link in [k for k, s in self._items.items() if now - s.seen > self.idle]:
            del self._items[link]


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
        if not sandbox.checked:
            sandbox.checked = True  # before the wait, so a second request doesn't check again
            await sandbox.guard.check_tools(TOOLS)
        return sandbox

    async def on_initialize(self, context: MiddlewareContext, call_next: Any) -> Any:
        # On the older protocol the client says who it is only here, so note it now.
        params = getattr(context.message, "params", None)
        sandbox = self.sandbox()
        info = getattr(params, "client_info", None)
        if info is not None:
            sandbox.client = f"{info.name} {info.version}".strip()
        version = getattr(params, "protocol_version", None)
        if version:
            sandbox.protocol = str(version)
        capabilities = getattr(params, "capabilities", None)
        if capabilities is not None:
            sandbox.prompts = capabilities.elicitation is not None
        return await call_next(context)

    async def on_list_tools(self, context: MiddlewareContext, call_next: Any) -> Sequence[Tool]:
        await self.ready()
        self._note(context.fastmcp_context)
        return await super().on_list_tools(context, call_next)

    async def on_call_tool(self, context: MiddlewareContext, call_next: Any) -> ToolResult:
        sandbox = await self.ready()
        self._note(context.fastmcp_context)
        if sandbox.calls >= MAX_CALLS:
            raise ToolError(
                f"This TrustLayer demo link has answered {MAX_CALLS} calls, its limit. "
                "Get a new link on the demo page to start over."
            )
        sandbox.calls += 1
        return await super().on_call_tool(context, call_next)

    async def _run(
        self, context: MiddlewareContext, call_next: Any, outcome: Outcome
    ) -> tuple[str, bool]:
        call = outcome.call
        return self.sandbox().world.call(f"{call.server}.{call.tool}", call.arguments)

    def _note(self, ctx: Context | None) -> None:
        """What the client says about itself on this request, if anything."""
        if ctx is None:
            return
        sandbox = self.sandbox()
        session = ctx.session
        version = getattr(session, "protocol_version", None)
        if version:
            sandbox.protocol = str(version)
        params = getattr(session, "client_params", None)
        info = getattr(params, "client_info", None)
        if info is not None:
            sandbox.client = f"{info.name} {info.version}".strip()
        capabilities = getattr(session, "client_capabilities", None)
        if capabilities is not None:
            sandbox.prompts = capabilities.elicitation is not None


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
