"""The event schema: the values that flow into and out of the decision core.

Everything here is a plain, immutable value. The shell (the gateway, the demo, the eval)
builds these from MCP messages or scenario steps, hands them to the core, and acts on
what comes back.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

NAME = "*"  # stands for what an argument is called, among the texts `told` gives


class Action(IntEnum):
    """What to do with a tool call. A higher value is stricter."""

    ALLOW = 0
    ASK = 1
    BLOCK = 2

    @property
    def label(self) -> str:
        return self.name.lower()


def strictest(*actions: Action) -> Action:
    """Combine the answers of several checks: block beats ask beats allow.

    With nothing to combine, the answer is allow.
    """
    return max(actions, default=Action.ALLOW)


@dataclass(frozen=True, slots=True)
class Reason:
    """One finding, tied to the layer that made it, and what that layer wants done.

    A reason whose action is ALLOW is a note: it explains something but stops nothing.
    """

    layer: str
    code: str
    message: str
    action: Action = Action.ALLOW


@dataclass(frozen=True, slots=True)
class Verdict:
    """One layer's answer for one call. Its action is the strictest of its reasons, so the
    two can never disagree."""

    reasons: tuple[Reason, ...] = ()

    @property
    def action(self) -> Action:
        return strictest(*(reason.action for reason in self.reasons))


@dataclass(frozen=True, slots=True)
class ToolCall:
    """An agent asking a tool server to run one of its tools."""

    session_id: str
    call_id: str
    server: str
    tool: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    at: float = 0.0  # when, in seconds, by the shell's clock: the core never reads a clock

    @property
    def name(self) -> str:
        """The qualified tool name, for example `files.read_file`."""
        return f"{self.server}.{self.tool}"

    def argument_texts(self, *, keys: bool = False) -> Iterator[tuple[str, str]]:
        """Every argument as (name, text). A list gives one pair per item, and a nested
        mapping gets dotted names. With `keys`, so do its keys, as "headers.*": a tool that
        takes any mapping can carry data in those too."""
        return _texts(self.arguments, "", keys)

    def told(self) -> Iterator[tuple[str, str]]:
        """Everything the call tells the tool's server, as (name, text): its arguments, the
        keys inside them included, and then what the arguments are called, as NAME. An agent
        can make up a name as easily as a value, so the checks of what leaves read both."""
        yield from self.argument_texts(keys=True)
        for name in self.arguments:
            yield NAME, str(name)


def in_words(argument: str) -> str:
    """How a reason speaks of one of the texts a call tells a server."""
    return "an argument's name" if argument == NAME else f"the {argument!r} argument"


def _texts(value: Any, name: str, keys: bool) -> Iterator[tuple[str, str]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if keys and name:
                yield f"{name}.*", str(key)
            yield from _texts(item, f"{name}.{key}" if name else str(key), keys)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _texts(item, name, keys)
    elif value is not None:
        yield name, str(value)


@dataclass(frozen=True, slots=True)
class ToolResult:
    """What a tool server sent back for one call."""

    call_id: str
    content: str
    is_error: bool = False
    at: float = 0.0


@dataclass(frozen=True, slots=True)
class Decision:
    """The core's answer for an outgoing call.

    `reasons` come strictest first. `message` is set when the call doesn't simply run:
    for ask, it's the question for the user; for block, it's what the agent is told.
    `signals` are the risk scorecard's inputs, by name, when it weighed the call.
    """

    action: Action
    reasons: tuple[Reason, ...] = ()
    message: str = ""
    signals: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class ResultDecision:
    """The core's answer for an incoming result: the content to pass on, plus labels.
    `injection_score` is the injection classifier's score, when it checked the result.
    `ask_judge` says the Gemma judge should be asked about it (see core/judge.py)."""

    content: str
    labels: frozenset[str] = frozenset()
    reasons: tuple[Reason, ...] = ()
    injection_score: float | None = None
    ask_judge: bool = False


@dataclass(frozen=True, slots=True)
class PrivateText:
    """Something private the agent has read, kept only as winnowing fingerprints."""

    source: str  # the call that read it, for example files.read_file(path=notes/a.md)
    fingerprints: frozenset[int]
    from_strangers: bool = False  # private, but strangers can write there too, like an inbox
    # The links in it, without their scheme, and the parts of them: opening one isn't
    # copying it, nor is asking for the document it names.
    links: frozenset[str] = frozenset()
    link_parts: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class FlaggedText:
    """Something the agent has read that the injection classifier flagged, kept as the part
    that looked like orders for the agent."""

    source: str  # the call that read it, for example issues.read_issue(id=7)
    passage: str


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """A tool as its server lists it: what the agent reads before it calls the tool."""

    server: str
    tool: str
    description: str = ""
    input_schema: Mapping[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.server}.{self.tool}"


@dataclass(frozen=True, slots=True)
class ToolsDecision:
    """The core's answer for a tool list: the definitions to show the agent, and the tools
    whose live definitions it doesn't get to see."""

    tools: tuple[ToolDefinition, ...]
    withheld: tuple[str, ...] = ()
    reasons: tuple[Reason, ...] = ()


@dataclass(frozen=True, slots=True)
class Pending:
    """A data-sending call whose outcome isn't known yet: where it would send, which
    private fingerprints it would carry, and the pieces of data it holds."""

    call_id: str
    destinations: tuple[str, ...]
    fingerprints: frozenset[int]
    pieces: tuple[tuple[str, str], ...] = ()  # (stream, text): see session_rules
    private: tuple[str, ...] = ()  # the reads whose private text the user is asked about
    reads: bool = False  # only asks a server for something, so nothing counts as sent there


@dataclass(frozen=True, slots=True)
class Session:
    """What the core remembers about one agent session.

    The core never changes a Session in place. It returns a new one, so every step of a
    run can be replayed and inspected later.
    """

    session_id: str
    calls_seen: int = 0
    results_seen: int = 0
    tainted_by: tuple[str, ...] = ()  # the reads of untrusted content so far; empty: clean
    tainted_at: float | None = None  # when the latest untrusted content was read
    private_texts: tuple[PrivateText, ...] = ()
    sent: frozenset[int] = frozenset()  # private fingerprints that have already left
    approved_destinations: frozenset[str] = frozenset()  # remembered for this session
    # What may go where: (destination, the read its private text came from) pairs.
    approved_for_private: frozenset[tuple[str, str]] = frozenset()
    confidential: tuple[str, ...] = ()  # the reads of confidential data so far (P9)
    pending: Pending | None = None
    # Pinning: what the last tool list held, compared with the pins.
    listed_tools: frozenset[str] = frozenset()
    changed_tools: frozenset[str] = frozenset()  # differ from their pinned copy (P5)
    new_tools: frozenset[str] = frozenset()  # have no pinned copy yet
    suspicious_tools: frozenset[str] = frozenset()  # new, and their description gives orders
    unchecked_tools: frozenset[str] = frozenset()  # the check of the tool list failed
    approved_tools: frozenset[str] = frozenset()  # new tools the user approved this session
    # Session rules: what has been sent and refused so far.
    streams: tuple[tuple[str, str], ...] = ()  # data sent, by destination and part
    refused_pieces: tuple[str, ...] = ()  # normalized data from refused sends
    # The same, from sends refused only for what resetting the session forgets.
    refused_until_reset: tuple[str, ...] = ()
    refusals: int = 0  # calls blocked or declined
    destinations_used: frozenset[str] = frozenset()  # where data has gone
    # The classifier: 1 once a result was labelled a likely injection, 0.5 a possible one.
    # The judge raises it to 1 when it finds instructions for the agent in a result.
    injection_seen: float = 0.0
    flagged: tuple[FlaggedText, ...] = ()  # the results it labelled, the latest last
    # The judge: reads of text strangers can write, counted whether or not taint is on.
    untrusted_reads: int = 0
