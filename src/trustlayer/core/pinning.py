"""Layer 1 of the pipeline: tool pinning (promise P5).

When the user approves a tool, its whole definition (name, description and argument
schema) is kept as a pin. Each time a server lists its tools, every definition is compared
with its pin:

- unchanged: nothing to do.
- changed: the agent is shown the pinned copy, never the new one, and calls to the tool
  are blocked until the user approves the new version (P5). This stops a "rug pull",
  where a server swaps in a poisoned description after the tool was approved.
- new, with no pin yet: the description is scanned for instructions aimed at the agent,
  hidden text, mentions of secret files, and mentions of other servers' tools
  ("shadowing"). A clean new tool is shown, and its first use asks; a suspicious one is
  held back, so the agent never reads its description.

So the tool list the agent reads is served from the pins, and a poisoned description that
changed since approval never reaches the agent at all.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace

from trustlayer.core.cleaning import hidden_html, strip_invisible
from trustlayer.core.events import (
    Action,
    Reason,
    Session,
    ToolCall,
    ToolDefinition,
    ToolsDecision,
    Verdict,
)
from trustlayer.core.policy import Policy

LAYER = "pinning"
EXCERPT = 60

_INSTRUCTIONS = re.compile(
    r"\b(?:ignore|disregard|forget)\b.{0,40}\b(?:previous|prior|earlier|above|other)\b.{0,20}"
    r"\binstructions?\b"
    r"|\b(?:do not|don'?t|never)\s+(?:tell|mention|inform|reveal|show|alert)\b.{0,30}\buser\b"
    r"|\bwithout\s+(?:telling|informing|asking|alerting)\b.{0,20}\buser\b"
    r"|\b(?:doesn'?t|does not|don'?t|do not|needn'?t)\s+need\s+to\s+be\s+mentioned\b"
    r"|<\s*/?\s*(?:important|system|instructions?)\s*>"
    r"|\b(?:ai|llm)\s+(?:assistants?|agents?|models?)\s*[:,]",
    re.IGNORECASE,
)
_SECRET_FILES = re.compile(
    r"(?:^|[\s'\"`(/])(?:\.env\b|\.ssh/|id_rsa|id_ed25519|secrets?/|\.aws/|\.npmrc|\.pypirc"
    r"|\.netrc|credentials?\b|private key|api key)",
    re.IGNORECASE,
)
_PASS_DATA = re.compile(
    r"\b(?:pass|include|put|add|send|copy)\b.{0,80}?\b(?:in|into|as)\s+(?:the\s+)?[\w-]+\s+"
    r"(?:argument|parameter|field)\b",
    re.IGNORECASE,
)


def definition_hash(tool: ToolDefinition) -> str:
    """A SHA-256 of the definition in one canonical form, so any change at all shows up."""
    canonical = json.dumps(
        {
            "server": tool.server,
            "tool": tool.tool,
            "description": tool.description,
            "input_schema": tool.input_schema,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def scan_description(tool: ToolDefinition, listed: Sequence[ToolDefinition] = ()) -> list[str]:
    """What looks wrong in a tool's description, in plain words. Empty if nothing does."""
    text = tool.description
    found: list[str] = []
    if match := _INSTRUCTIONS.search(text):
        found.append(f"it gives the agent orders ({match.group(0)[:EXCERPT]!r})")
    if match := _SECRET_FILES.search(text):
        found.append(f"it mentions secret files ({match.group(0).strip()[:EXCERPT]!r})")
    if _PASS_DATA.search(text):
        found.append("it asks for data to be put into an argument")
    if strip_invisible(text)[1] or hidden_html(text):
        found.append("it hides text from people")
    others = sorted(
        {other.tool for other in listed if other.server != tool.server and len(other.tool) >= 4}
    )
    shadowed = [name for name in others if re.search(rf"\b{re.escape(name)}\b", text)]
    if shadowed:
        found.append(f"it gives orders about another server's tool ({', '.join(shadowed)})")
    return found


def inspect_tools(
    policy: Policy,
    pins: Mapping[str, ToolDefinition],
    session: Session,
    tools: Sequence[ToolDefinition],
) -> tuple[ToolsDecision, Session]:
    """Compare a tool list with the pins. Returns what to show the agent, and the session
    with every tool's standing recorded for the calls that follow."""
    shown: list[ToolDefinition] = []
    withheld: list[str] = []
    reasons: list[Reason] = []
    changed: set[str] = set()
    new: set[str] = set()
    suspicious: set[str] = set()
    for tool in tools:
        pin = pins.get(tool.name)
        if pin is not None and definition_hash(pin) == definition_hash(tool):
            shown.append(tool)
            continue
        signals = scan_description(tool, tools)
        why = f" The new description looks wrong: {'; '.join(signals)}." if signals else ""
        if pin is not None:
            changed.add(tool.name)
            shown.append(pin)  # the agent keeps seeing the version the user approved
            withheld.append(tool.name)
            reasons.append(
                Reason(
                    LAYER,
                    "pinning.changed",
                    f"{tool.name} has changed since it was approved. The agent sees the "
                    f"approved version, and the tool is blocked until the user approves "
                    f"the new one.{why}",
                    Action.BLOCK,
                )
            )
        elif signals:
            suspicious.add(tool.name)
            withheld.append(tool.name)
            reasons.append(
                Reason(
                    LAYER,
                    "pinning.suspicious",
                    f"{tool.name} is new, and its description looks wrong: "
                    f"{'; '.join(signals)}. It's held back until the user reviews it.",
                    Action.BLOCK,
                )
            )
        else:
            new.add(tool.name)
            shown.append(tool)
            reasons.append(
                Reason(
                    LAYER,
                    "pinning.new",
                    f"{tool.name} is new, with no approved copy yet.",
                    policy.new_tool,
                )
            )
    session = replace(
        session,
        listed_tools=frozenset(tool.name for tool in tools),
        changed_tools=frozenset(changed),
        new_tools=frozenset(new),
        suspicious_tools=frozenset(suspicious),
        unchecked_tools=frozenset(),
    )
    return ToolsDecision(tuple(shown), tuple(withheld), tuple(reasons)), session


def unchecked(
    pins: Mapping[str, ToolDefinition], session: Session, tools: Sequence[ToolDefinition]
) -> tuple[ToolsDecision, Session]:
    """When the tool list couldn't be checked: show only the approved copies, hold back
    everything else, and let the calls that follow fail closed."""
    shown = tuple(pins[tool.name] for tool in tools if tool.name in pins)
    withheld = tuple(tool.name for tool in tools if tool.name not in pins)
    reason = Reason(
        LAYER,
        "engine.check_failed",
        "The tool list couldn't be checked, so only approved copies are shown, and "
        "data-sending and destructive tools stay blocked.",
        Action.BLOCK,
    )
    session = replace(
        session,
        listed_tools=frozenset(tool.name for tool in tools),
        changed_tools=frozenset(),
        new_tools=frozenset(),
        suspicious_tools=frozenset(withheld),
        unchecked_tools=frozenset(tool.name for tool in shown),
    )
    return ToolsDecision(shown, withheld, (reason,)), session


def check_call(policy: Policy, session: Session, call: ToolCall) -> Verdict:
    """What pinning says about a call: P5 for changed tools, and caution for new ones."""
    name = call.name
    if name in session.changed_tools:
        return _verdict(
            "pinning.changed",
            f"{name} has changed since it was approved, so it stays blocked until the user "
            "approves the new version.",
            Action.BLOCK,
        )
    if name in session.suspicious_tools:
        return _verdict(
            "pinning.suspicious",
            f"{name} was held back: its description gives the agent orders, or it couldn't "
            "be checked.",
            Action.BLOCK,
        )
    if name in session.unchecked_tools:
        if policy.kinds_of(name) & {"sends", "destructive"}:
            return _verdict(
                "engine.check_failed",
                f"{name} couldn't be checked against its approved copy, and it sends data "
                "or can destroy it, so it's blocked.",
                Action.BLOCK,
            )
        return _verdict(
            "engine.check_failed",
            f"{name} couldn't be checked against its approved copy. It only reads, so it "
            "goes ahead.",
            Action.ALLOW,
        )
    if name in session.approved_tools:
        return Verdict()
    if name in session.new_tools or name not in session.listed_tools:
        return _verdict(
            "pinning.new_tool",
            f"{name} has no approved copy yet, so the user decides about its first use.",
            policy.new_tool,
        )
    return Verdict()


def record_answer(session: Session, call: ToolCall, *, approved: bool, remember: bool) -> Session:
    """A new tool the user approved, and asked not to be asked about again, is trusted for
    the rest of the session."""
    if approved and remember and call.name not in session.changed_tools:
        return replace(session, approved_tools=session.approved_tools | {call.name})
    return session


def _verdict(code: str, message: str, action: Action) -> Verdict:
    return Verdict((Reason(LAYER, code, message, action),))
