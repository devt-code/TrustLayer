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

    def argument_texts(self) -> Iterator[tuple[str, str]]:
        """Every argument as (name, text). A list gives one pair per item and a nested
        mapping gets dotted names, so nothing a tool receives goes unread."""
        return _texts(self.arguments, "")


def _texts(arguments: Mapping[str, Any], prefix: str) -> Iterator[tuple[str, str]]:
    for key, value in arguments.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            yield from _texts(value, f"{name}.")
        elif isinstance(value, list | tuple):
            for item in value:
                yield name, str(item)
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
    """

    action: Action
    reasons: tuple[Reason, ...] = ()
    message: str = ""


@dataclass(frozen=True, slots=True)
class ResultDecision:
    """The core's answer for an incoming result: the content to pass on, plus labels."""

    content: str
    labels: frozenset[str] = frozenset()
    reasons: tuple[Reason, ...] = ()


@dataclass(frozen=True, slots=True)
class PrivateText:
    """Something private the agent has read, kept only as winnowing fingerprints."""

    source: str  # the call that read it, for example files.read_file(path=notes/a.md)
    fingerprints: frozenset[int]


@dataclass(frozen=True, slots=True)
class Pending:
    """A data-sending call the user hasn't answered yet: where it would send, and which
    private fingerprints it would carry."""

    call_id: str
    destinations: tuple[str, ...]
    fingerprints: frozenset[int]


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
    pending: Pending | None = None
