"""The gateway's MCP side, built on FastMCP.

    trustlayer serve --config gateway.json

`build_gateway` mounts each upstream server under its name, so its tools reach the agent
as `<server>_<tool>`, and adds the guard as middleware:

- a tool list goes through pinning. The agent sees each tool's name, description and
  input schema as they were approved, and nothing else a server says about it;
- a call goes through every layer. A block or an unanswered prompt reaches the agent as a
  tool error carrying TrustLayer's message, and the server never sees the call;
- a result is cleaned and checked before the agent sees it. Only text gets through:
  images and other content are left out, because no layer can check them yet;
- resources and prompts aren't passed through at all, since no layer checks them yet.

When a call needs the user's approval, the gateway asks through the client's own prompt
if the client offers one: at once on the handshake protocol, and on the 2026-07-28
protocol by sending back an "input required" result that the client answers by calling
again. A client without a prompt gets the call held under a code instead; see
`trustlayer.gateway.state`. The prompt shows the call's arguments with secrets masked,
and offers three answers: allow once, allow for the rest of the session, or decline.

A server that doesn't answer within the guard's time limit, crashes or breaks the
protocol gives the agent an error result, checked like any other. One that doesn't list
its tools in time has them left out of the list, so the other servers' still get through,
and the client hears about it if they come later. Upstream servers get a
plain client: they can't ask the user anything, or ask the agent's model to write
something, through TrustLayer.

With `judge` in the config, the gateway also runs the Gemma judge, through the Gemini API:
in the background for results the classifier wasn't sure of, and before a data-sending
call when the core wants it judged (see the guard). The key is GEMINI_API_KEY in the
gateway's environment, or else the key file in TrustLayer's home folder
(trustlayer.judge.settings). Without a key the gateway doesn't start, rather than run
without the judge it was asked for; `TRUSTLAYER_JUDGE=off` runs it without the judge on
purpose. The servers the gateway starts never get the key.

While the gateway runs, it writes the waiting batch of audit records every second. When
it stops, it closes the session's chain, stops asking the judge, and stops every server it
started.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, TextIO

import mcp_types as mt
from fastmcp import Client, Context, FastMCP
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import PromptError, ResourceError, ToolError
from fastmcp.server import create_proxy
from fastmcp.server.middleware import Middleware, MiddlewareContext
from fastmcp.tools.base import InputRequiredToolResult, Tool, ToolResult
from mcp_types.version import MODERN_PROTOCOL_VERSIONS

from trustlayer.core import messages
from trustlayer.core.engine import Config
from trustlayer.core.events import Decision, ToolCall, ToolDefinition
from trustlayer.gateway.auditlog import FLUSH_SECONDS, AuditLog, default_path, trustlayer_home
from trustlayer.gateway.config import (
    ConfigError,
    GatewayConfig,
    ServerSpec,
    default_pins_path,
    expand,
)
from trustlayer.gateway.guard import (
    JUDGE_DEADLINE,
    LAYERS,
    Answer,
    Approver,
    AskClient,
    Guard,
    Outcome,
    call_key,
)
from trustlayer.gateway.setup import cli_command
from trustlayer.gateway.state import StateStore
from trustlayer.gateway.state import default_path as state_path
from trustlayer.judge.client import KEY_VARIABLE, GeminiBackend
from trustlayer.judge.scheduler import Limits
from trustlayer.judge.service import JudgeService
from trustlayer.judge.settings import KEY_FILE, SWITCH, SettingError, read_key, switched_off
from trustlayer.models import load_injection, load_scorecard
from trustlayer.policies import load_policy

NAME = "trustlayer"
APPROVAL = "approval"  # the key of the user's answer on the 2026-07-28 protocol
APPROVAL_TIMEOUT = 120.0  # seconds the client's prompt waits before the call is held instead
SCAN_TIMEOUT = 30.0  # seconds a server gets to start and list its tools for `trustlayer pin --scan`
LIST_TIMEOUT = 20.0  # and here, before the list goes out without them: less than clients wait
ALLOW_ONCE = "Allow once"
ALLOW_SESSION = "Allow for the rest of this session"
DECLINE = "Decline"
CHOICES = (ALLOW_ONCE, ALLOW_SESSION, DECLINE)
_TOOLS_ONLY = "TrustLayer passes tools through, and not resources or prompts yet."


class GuardMiddleware(Middleware):
    """Runs the guard on every tool list and tool call that reaches the gateway."""

    def __init__(self, guard: Guard) -> None:
        self.guard = guard

    async def on_list_tools(self, context: MiddlewareContext, call_next: Any) -> Sequence[Tool]:
        if not self.guard.client:
            self.guard.client = _client_name(context.fastmcp_context)
        tools = await call_next(context)
        live: dict[str, Tool] = {}
        definitions: list[ToolDefinition] = []
        for tool in tools:
            parts = self.guard.split(tool.name)
            if parts is None:  # the gateway has no tools of its own
                continue
            definition = ToolDefinition(
                parts[0], parts[1], tool.description or "", dict(tool.parameters or {})
            )
            definitions.append(definition)
            live[definition.name] = tool
        listing = await self.guard.check_tools(definitions)
        return [as_approved(live[shown.name], shown) for shown in listing.tools]

    async def on_call_tool(self, context: MiddlewareContext, call_next: Any) -> ToolResult:
        parts = self.guard.split(context.message.name)
        if parts is None:  # FastMCP refuses names no server has before they get here
            raise ToolError(f"Unknown tool: {context.message.name}")
        approver = self._approver(context.fastmcp_context)
        outcome = await self.guard.begin(*parts, context.message.arguments or {}, approver)
        if outcome.ask is not None:  # the client asks the user, then calls again
            return InputRequiredToolResult(outcome.ask.result)
        if not outcome.proceed:
            raise ToolError(outcome.message)
        try:
            content, is_error = await self._run(context, call_next, outcome)
        except BaseException:  # the agent's request was cancelled: no result will come
            await self.guard.abandon(outcome)
            raise
        shown = await self.guard.finish(outcome, content, is_error)
        if shown is None:
            raise ToolError(messages.withheld(outcome.call))
        return ToolResult(content=shown, is_error=is_error)

    def _approver(self, ctx: Context | None) -> Approver:
        """Asks the user through the client's own prompt, if it has one. On the 2026-07-28
        protocol the prompt takes two rounds: the first asks the client to come back, and
        the second brings the user's answer, sealed to this exact call."""

        async def approve(call: ToolCall, decision: Decision) -> Answer | AskClient | None:
            if ctx is None:
                return None
            capabilities = ctx.session.client_capabilities
            if capabilities is None or capabilities.elicitation is None:
                return None  # the client can't show a prompt: the call is held instead
            prompt = messages.approval_request(
                call, decision.reasons, self.guard.masked_arguments(call)
            )
            key = call_key(call)
            if ctx.session.protocol_version in MODERN_PROTOCOL_VERSIONS:
                responses = ctx.input_responses
                if responses is not None and ctx.request_state == key and APPROVAL in responses:
                    return _answer(responses[APPROVAL])
                return AskClient(_ask_client(prompt, key))
            try:
                async with asyncio.timeout(APPROVAL_TIMEOUT):
                    found = await ctx.elicit(prompt, response_type=list(CHOICES))
            except Exception:  # no answer in time, or the client refused to show it
                return None
            if found.action != "accept":  # "cancel": closed without an answer, or timed out
                return Answer(approved=False, unanswered=found.action == "cancel")
            return _choice(found.data)

        return approve

    async def _run(
        self, context: MiddlewareContext, call_next: Any, outcome: Outcome
    ) -> tuple[str, bool]:
        """Run a call on its server: the text it returned, and whether that's an error."""
        call = outcome.call
        try:
            async with asyncio.timeout(self.guard.call_timeout):
                result = await call_next(context)
            return as_text(result.content), result.is_error
        except TimeoutError:
            return (
                f"{call.server} didn't answer {call.name} within {self.guard.call_timeout:g} "
                "seconds, so TrustLayer stopped waiting.",
                True,
            )
        except ToolError as exc:  # servers' errors usually arrive as results, but not always
            return str(exc), True
        except Exception as exc:  # the server crashed, broke the protocol, or sent nonsense
            return f"{call.server} failed while running {call.name} ({type(exc).__name__}).", True

    async def on_list_resources(self, context: MiddlewareContext, call_next: Any) -> list[Any]:
        return []

    async def on_list_resource_templates(
        self, context: MiddlewareContext, call_next: Any
    ) -> list[Any]:
        return []

    async def on_list_prompts(self, context: MiddlewareContext, call_next: Any) -> list[Any]:
        return []

    async def on_read_resource(self, context: MiddlewareContext, call_next: Any) -> Any:
        raise ResourceError(_TOOLS_ONLY)

    async def on_get_prompt(self, context: MiddlewareContext, call_next: Any) -> Any:
        raise PromptError(_TOOLS_ONLY)


class ListInTime(Middleware):
    """Keeps a server that's slow to list its tools, or never does, from holding up the
    others. After `seconds`, the list goes out without its tools. The listing goes on, so a
    server that was only slow to start still gets there: then the client is told that the
    list has changed, and asks for it again."""

    def __init__(self, name: str, seconds: float) -> None:
        self.name = name
        self.seconds = seconds
        self._listing: asyncio.Task[Sequence[Tool]] | None = None
        self._telling: asyncio.Task[None] | None = None

    async def on_list_tools(self, context: MiddlewareContext, call_next: Any) -> Sequence[Tool]:
        if self._listing is None or self._listing.done():
            self._listing = asyncio.create_task(call_next(context))
        listing = self._listing
        await asyncio.wait({listing}, timeout=self.seconds)
        if listing.done():
            return listing.result()
        print(
            f"TrustLayer: {self.name} hasn't listed its tools after {self.seconds:g} seconds, so "
            "the agent gets the other servers' without them.",
            file=sys.stderr,
        )
        if self._telling is None or self._telling.done():
            session = context.fastmcp_context.session if context.fastmcp_context else None
            self._telling = asyncio.create_task(self._tell(listing, session))
        return []

    async def _tell(self, listing: asyncio.Task[Sequence[Tool]], session: Any) -> None:
        """Once a late list is there, tell the client, if it can still be told."""
        with contextlib.suppress(Exception):
            await listing
            await session.send_notification(mt.ToolListChangedNotification())

    async def close(self) -> None:
        for task in (self._telling, self._listing):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task


def build_gateway(upstreams: Mapping[str, Any], guard: Guard) -> FastMCP:
    """The gateway server. `upstreams` maps each server's name to what to proxy: a client
    for a real server, or a FastMCP server for an in-process one."""
    mismatched = sorted(set(upstreams) ^ guard.servers)
    if mismatched:
        raise ValueError(f"the guard and the upstream servers disagree about: {mismatched}")
    clients = [target for target in upstreams.values() if isinstance(target, Client)]
    in_time = {name: ListInTime(name, LIST_TIMEOUT) for name in upstreams}

    @contextlib.asynccontextmanager
    async def lifespan(server: FastMCP) -> AsyncIterator[dict[str, Any]]:
        guard.start()
        flusher = asyncio.create_task(_flush_every(FLUSH_SECONDS, guard))
        try:
            yield {}
        finally:  # whatever ended the session: close its chain, then stop every child process
            flusher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await flusher
            with contextlib.suppress(Exception):
                await guard.close()
            if guard.judge is not None:
                with contextlib.suppress(Exception):
                    await guard.judge.aclose()
            for listing in in_time.values():  # first: one still going would block closing
                await listing.close()
            for client in clients:
                with contextlib.suppress(Exception):
                    await client.close()

    gateway = FastMCP(NAME, lifespan=lifespan)
    for name, target in upstreams.items():
        # Pinned to the handshake protocol, so no answer the gateway collects from the user
        # is ever passed down to a server, and no server can ask the user anything.
        backend = target if isinstance(target, Client) else Client(target, mode="legacy")
        proxy = create_proxy(backend)
        proxy.add_middleware(in_time[name])
        gateway.mount(proxy, namespace=name)
    gateway.add_middleware(GuardMiddleware(guard))
    return gateway


def upstream_client(spec: ServerSpec, environ: Mapping[str, str] | None = None) -> Client:
    """A client for one real server, started as a child process. It has no handlers, so
    the server can't ask the user, the agent's model or the file system for anything.

    The server gets the environment the gateway has, as it would from the client, plus its
    own `env`, but never the judge's key: only a server whose own `env` names
    GEMINI_API_KEY gets that. `${VAR}` in the command, arguments, environment and folder
    expands as Claude Code expands it."""
    base = dict(os.environ if environ is None else environ)
    inherited = {key: value for key, value in base.items() if key != KEY_VARIABLE}
    env = {**inherited, **{key: expand(value, base) for key, value in spec.env.items()}}
    transport = StdioTransport(
        command=expand(spec.command, base),
        args=[expand(argument, base) for argument in spec.args],
        env=env,
        cwd=expand(spec.cwd, base) if spec.cwd else None,
        log_file=_error_output(),
    )
    return Client(transport, mode="legacy")


def _error_output() -> TextIO | None:
    """Where a server's error output goes: wherever the gateway's goes (None), which a
    client keeps in its log. When that isn't a real file, as under a test's capture, a
    child process can't write to it, so its errors are dropped instead."""
    global _DEVNULL
    try:
        sys.stderr.fileno()
        return None
    except (AttributeError, OSError, ValueError):
        if _DEVNULL is None:
            _DEVNULL = open(os.devnull, "w")  # kept open, for every server after
        return _DEVNULL


_DEVNULL: TextIO | None = None


async def scan_tools(
    config: GatewayConfig, timeout: float = SCAN_TIMEOUT
) -> tuple[list[ToolDefinition], dict[str, str]]:
    """Start each server, list its tools and stop it again: the tools as they are now, and
    what went wrong with any server that couldn't list them."""
    found: list[ToolDefinition] = []
    problems: dict[str, str] = {}
    for spec in config.servers:
        client = upstream_client(spec)
        try:
            async with asyncio.timeout(timeout):
                async with client:
                    listed = await client.list_tools()
        except Exception as exc:  # a server that won't start or answer is reported, not fatal
            problems[spec.name] = f"{type(exc).__name__}: {exc}"[:160]
            continue
        finally:
            with contextlib.suppress(Exception):
                await client.close()
        found += [
            ToolDefinition(
                spec.name, tool.name, tool.description or "", dict(tool.input_schema or {})
            )
            for tool in listed
        ]
    return found, problems


def guard_for(config: GatewayConfig, environ: Mapping[str, str] | None = None) -> Guard:
    """A guard with every layer on, the configured policy and pins, both models, the
    audit log on disk, the command a held call tells the user to run, and the Gemma judge
    if the config turns it on and TRUSTLAYER_JUDGE doesn't switch it off. Raises
    ConfigError if the judge is on but there's no key."""
    env = os.environ if environ is None else environ
    judge: JudgeService | None = None
    layers = LAYERS
    settings = config.judge
    try:
        if settings is not None and switched_off(env):
            print(
                f"TrustLayer: {SWITCH} is off, so the Gemma judge stays off, and only the "
                "classic layers run.",
                file=sys.stderr,
            )
            settings = None
        key = read_key(env, trustlayer_home()) if settings is not None else ""
    except SettingError as exc:
        raise ConfigError(str(exc)) from None
    if settings is not None:
        if not key:
            raise ConfigError(
                f"the config turns the Gemma judge on, but there's no key: set {KEY_VARIABLE} "
                f"in the gateway's environment, or put the key in {trustlayer_home() / KEY_FILE}, "
                "readable only by you"
            )
        backend = GeminiBackend(settings.model, key=key)
        judge = JudgeService(backend, limits=Limits(settings.rpm, settings.tpm, settings.rpd))
        layers = LAYERS | {"judge"}
    core = Config(
        policy=load_policy(config.policy),
        layers=layers,
        classifier=load_injection(),
        scorecard=load_scorecard(),
    )
    store = AuditLog(config.log or default_path())
    state = StateStore(state_path())
    servers = (spec.name for spec in config.servers)
    pins = config.pins or default_pins_path()  # the guard reads it, and again when it changes
    return Guard(
        core,
        servers=servers,
        store=store,
        state=state,
        pins_path=pins,
        cli=cli_command(),
        judge=judge,
        judge_deadline=settings.deadline if settings is not None else JUDGE_DEADLINE,
    )


async def _flush_every(seconds: float, guard: Guard) -> None:
    """Write the waiting batch of records every so often, so none waits long on disk."""
    while True:
        await asyncio.sleep(seconds)
        guard.flush()


def serve(config: GatewayConfig) -> None:
    """Run the gateway over standard input and output, until the client disconnects."""
    if not config.servers:
        raise ConfigError("the config lists no servers, so there is nothing to protect")
    guard = guard_for(config)
    gateway = build_gateway({spec.name: upstream_client(spec) for spec in config.servers}, guard)
    gateway.run(transport="stdio", show_banner=False)


def as_text(blocks: Sequence[Any]) -> str:
    """A result's content as the text the core checks and the agent gets.

    Content no layer can check yet is replaced by a note saying what was left out.
    """
    parts: list[str] = []
    for block in blocks:
        kind = getattr(block, "type", None)
        if kind == "text":
            parts.append(block.text)
        elif kind == "resource" and isinstance(getattr(block.resource, "text", None), str):
            parts.append(block.resource.text)
        elif kind == "resource_link":
            parts.append(f"[A link to {block.uri} was left out: {_TOOLS_ONLY}]")
        else:
            what = getattr(block, "mime_type", None) or getattr(
                getattr(block, "resource", None), "mime_type", None
            )
            label = f"{kind} ({what})" if what else str(kind)
            parts.append(f"[Some {label} content was left out: TrustLayer can't check it yet.]")
    return "\n".join(parts)


def _client_name(ctx: Context | None) -> str:
    """The client's own name and version, as it gave them when it connected, if it did."""
    try:
        info = ctx.session.client_params.client_info  # type: ignore[union-attr]
    except Exception:
        return ""
    return f"{info.name} {info.version}".strip() if info is not None else ""


def _choice(chosen: Any) -> Answer:
    """The user's pick in the prompt. Anything that isn't an allow is a no."""
    if chosen == ALLOW_ONCE:
        return Answer(approved=True)
    if chosen == ALLOW_SESSION:
        return Answer(approved=True, remember=True)
    return Answer(approved=False)


def _answer(found: Any) -> Answer:
    """The user's answer as the client brought it back on the 2026-07-28 protocol. A
    "cancel" is a prompt closed without an answer, which claude.ai also sends when the
    user doesn't answer in time: a no, but not one the user chose."""
    action = getattr(found, "action", None)
    content = getattr(found, "content", None)
    if action != "accept" or not isinstance(content, dict):
        return Answer(approved=False, unanswered=action == "cancel")
    return _choice(content.get("choice"))


def _ask_client(prompt: str, key: str) -> mt.InputRequiredResult:
    """What asks a 2026-07-28 client to show the prompt and call again with the answer. The
    call's key travels in the request state, which FastMCP seals, so an answer can't be
    moved to another call."""
    schema = {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": list(CHOICES), "title": "Your answer"}},
        "required": ["choice"],
    }
    params = mt.ElicitRequestFormParams(message=prompt, requested_schema=schema)
    return mt.InputRequiredResult(
        result_type="input_required",
        input_requests={APPROVAL: mt.ElicitRequest(method="elicitation/create", params=params)},
        request_state=key,
    )


def as_approved(tool: Tool, approved: ToolDefinition) -> Tool:
    """The tool as the agent gets to see it: the approved description and input schema,
    and none of the extras a server can change without changing the pinned definition."""
    return tool.model_copy(
        update={
            "description": approved.description,
            "parameters": dict(approved.input_schema),
            "output_schema": None,
            "annotations": None,
            "title": None,
            "icons": None,
            "meta": None,
        }
    )
