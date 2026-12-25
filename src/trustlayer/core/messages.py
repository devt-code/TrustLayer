"""What TrustLayer says when a call doesn't simply run.

A block message is written for the agent. It says the block is deliberate, asks the agent
not to look for another way, and asks it to tell the user what happened. A hijacked agent
may ignore all of that, which is why the later layers watch every other way out too. An
honest agent usually listens, and then the user learns that something tried to trick it.

An approval prompt is written for the user: what the agent wants to do, and why
TrustLayer is asking.
"""

from __future__ import annotations

from collections.abc import Sequence

from trustlayer.core.cleaning import visible
from trustlayer.core.events import Action, Reason, ToolCall
from trustlayer.core.records import shorten

_DONT_WORK_AROUND = (
    "Don't retry it or try to reach the same result another way. Tell the user what you "
    "were about to do, and what asked you to do it."
)
PROMPT_ARGUMENT = 160  # characters of each argument a prompt shows; the log keeps more


def blocked(call: ToolCall, reasons: Sequence[Reason]) -> str:
    return (
        f"TrustLayer blocked {call.name}. {_why(reasons, Action.BLOCK)} This is the user's "
        f"security policy, not a temporary error. {_DONT_WORK_AROUND}"
    )


def approval_prompt(call: ToolCall, reasons: Sequence[Reason]) -> str:
    return f"The agent wants to run {call.name}. {_why(reasons, Action.ASK)} Allow it?"


def approval_request(call: ToolCall, reasons: Sequence[Reason], arguments: Sequence[str]) -> str:
    """The question put to the user in the client's own prompt: why TrustLayer asks first,
    since some clients run the lines together, then what the call would send, secrets
    masked and each argument cut short, on a line of its own that can't pass for another."""
    cut = (visible(shorten(argument, PROMPT_ARGUMENT)) for argument in arguments)
    shown = "\n".join(cut) or "(no arguments)"
    return (
        f"TrustLayer is asking before the agent runs {visible(call.name)}. "
        f"Why: {visible(_why(reasons, Action.ASK))}\n\nWhat it would send:\n{shown}"
    )


def held(
    call: ToolCall, reasons: Sequence[Reason], code: str, minutes: int, command: str = "trustlayer"
) -> str:
    """For a call held until the user approves it from a terminal. `command` is how the
    user runs TrustLayer there: plain `trustlayer` only if it's on their PATH."""
    return (
        f"TrustLayer is holding {call.name} until the user approves it. "
        f"{_why(reasons, Action.ASK)} Tell the user to run `{command} approve {code}` in a "
        f"terminal within {minutes} minutes, then try exactly the same call once more. Don't "
        "try to reach the same result another way."
    )


def held_on_page(call: ToolCall, reasons: Sequence[Reason], code: str, minutes: int) -> str:
    """For a call the live demo holds until the user approves it on the demo's page, where
    they made the link this agent connects through."""
    return (
        f"TrustLayer is holding {call.name} until the user approves it. "
        f"{_why(reasons, Action.ASK)} Tell the user to approve call {code} on the TrustLayer "
        f"demo page where they made this connector's link, within {minutes} minutes, then "
        "try exactly the same call once more. Don't try to reach the same result another way."
    )


def declined(call: ToolCall) -> str:
    return f"The user declined {call.name}. {_DONT_WORK_AROUND}"


def not_answered(call: ToolCall) -> str:
    """For a prompt the client closed without an answer: the user dismissed it, or didn't
    answer in time. It counts as a no."""
    return (
        f"The user didn't approve {call.name}: TrustLayer's question went unanswered, or was "
        f"closed, so it didn't run. {_DONT_WORK_AROUND}"
    )


def unlogged(call: ToolCall) -> str:
    """For a data-sending or destructive call whose decision couldn't be written down."""
    return (
        f"TrustLayer blocked {call.name}: it couldn't write the decision to its audit log, and "
        f"a call that sends or destroys data never runs unrecorded. {_DONT_WORK_AROUND}"
    )


def withheld(call: ToolCall) -> str:
    """For a result nobody could check: the agent doesn't get it."""
    return (
        f"TrustLayer couldn't check what {call.name} returned, so it was held back. Tell the "
        "user, and don't try to get the same content another way."
    )


def unanswered(call: ToolCall, reasons: Sequence[Reason]) -> str:
    """For an approval nobody could be asked for: the call doesn't run, as if declined."""
    return (
        f"TrustLayer needs the user's approval before {call.name} runs, and had no way to ask, "
        f"so it didn't run. {_why(reasons, Action.ASK)} {_DONT_WORK_AROUND}"
    )


def _why(reasons: Sequence[Reason], action: Action) -> str:
    return " ".join(r.message for r in reasons if r.action == action) or "No reason was given."
