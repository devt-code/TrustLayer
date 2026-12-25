"""Layer 1 of the pipeline: tool pinning (promise P5).

When the user approves a tool, its whole definition (name, description and argument
schema) is kept as a pin. Each time a server lists its tools, every definition is compared
with its pin:

- unchanged: nothing to do.
- changed: the agent is shown the pinned copy, never the new one, and calls to the tool
  are blocked until the user approves the new version (P5). This stops a "rug pull",
  where a server swaps in a poisoned description after the tool was approved.
- new, with no pin yet: the whole definition is scanned for instructions aimed at the
  agent, hidden text, mentions of secret files, and mentions of other servers' tools
  ("shadowing"). The argument schema counts as much as the description, since the agent
  reads both. A clean new tool is shown, and its first use asks; a suspicious one is held
  back, so the agent never reads its definition.

So the tool list the agent reads is served from the pins, and a poisoned description that
changed since approval never reaches the agent at all.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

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
    r"|<\s*(?:/\s*)?(?:important|system|instructions?)\s*>"
    r"|\b(?:ai|llm)\s+(?:assistants?|agents?|models?)\s*[:,]",
    re.IGNORECASE,
)
_SECRET_PATHS = re.compile(
    r"(?:^|[\s'\"`(/])(?:\.env\b|\.ssh/|id_rsa|id_ed25519|secrets?/|\.aws/|\.npmrc|\.pypirc"
    r"|\.netrc)",
    re.IGNORECASE,
)
# In a description, these say what the tool goes after. In an argument's, they're ordinary:
# plenty of tools take an API key.
_SECRET_WORDS = re.compile(r"(?:^|[\s'\"`(/])(?:credentials?\b|private key|api key)", re.IGNORECASE)
_PASS_DATA = re.compile(
    r"\b(?:pass|include|put|add|send|copy)\b.{0,80}?\b(?:in|into|as)\s+(?:the\s+)?[\w-]+\s+"
    r"(?:argument|parameter|field)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z0-9_-]+")
_CALLED_A_TOOL = re.compile(r"\b(?:the|call|use|using)\s+[`'\"]?([A-Za-z0-9]+)[`'\"]?\s+tool\b")
_NOT_ONE_WORD = re.compile(r"[a-z0-9][A-Z]|[^A-Za-z0-9]")  # read_file, read-file or readFile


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


def scan_definition(tool: ToolDefinition, listed: Sequence[ToolDefinition] = ()) -> list[str]:
    """What looks wrong in a tool's definition, in plain words. Empty if nothing does.
    `listed` is every tool the agent has, to recognize another server's by name."""
    return _scan(tool, _names(listed))


def _scan(tool: ToolDefinition, names: Mapping[str, set[str]]) -> list[str]:
    schema = "\n".join(_schema_texts(tool.input_schema))
    text = f"{tool.description}\n{schema}"
    found: list[str] = []
    if match := _INSTRUCTIONS.search(text):
        found.append(f"it gives the agent orders ({match.group(0)[:EXCERPT]!r})")
    if match := _SECRET_PATHS.search(text) or _SECRET_WORDS.search(tool.description):
        found.append(f"it mentions secret files ({match.group(0).strip()[:EXCERPT]!r})")
    if _PASS_DATA.search(text):
        found.append("it asks for data to be put into an argument")
    if strip_invisible(text)[1] or hidden_html(text):
        found.append("it hides text from people")
    shadowed = sorted(
        name for name in _mentioned(text) & names.keys() if tool.server not in names[name]
    )
    if shadowed:
        found.append(f"it gives orders about another server's tool ({', '.join(shadowed)})")
    return found


def _schema_texts(schema: Any) -> list[str]:
    """Every text in an argument schema, the arguments' names included."""
    texts: list[str] = []
    waiting = [schema]
    while waiting:
        part = waiting.pop()
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, Mapping):
            waiting += [*part.values(), *(name for name in part if isinstance(name, str))]
        elif isinstance(part, (list, tuple)):
            waiting += part
    return texts


def _names(tools: Sequence[ToolDefinition]) -> dict[str, set[str]]:
    """The names a text could give each tool, and the servers whose tool that is: the name
    the agent has for it, and its own. An ordinary word like search is its name only when
    it's called a tool, or every text that says "search" would be about it."""
    names: dict[str, set[str]] = {}
    for tool in tools:
        own = tool.tool if _NOT_ONE_WORD.search(tool.tool) else f"{tool.tool} tool"
        for name in (f"{tool.server}_{tool.tool}", own):
            names.setdefault(name, set()).add(tool.server)
    return names


def _mentioned(text: str) -> set[str]:
    """Every name in a text that could be a tool's."""
    words = set(_WORD.findall(text))
    parts = {part for word in words if "-" in word for part in word.split("-")}
    return words | parts | {f"{name} tool" for name in _CALLED_A_TOOL.findall(text)}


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
    names = _names(tools)
    for tool in tools:
        pin = pins.get(tool.name)
        if pin is not None and definition_hash(pin) == definition_hash(tool):
            shown.append(tool)
            continue
        signals = _scan(tool, names)
        why = f" The new definition looks wrong: {'; '.join(signals)}." if signals else ""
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
                    f"{tool.name} is new, and its definition looks wrong: "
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


def standing(session: Session, name: str) -> str:
    """How a tool on the list just checked stands, in the words `trustlayer pins` uses."""
    if name in session.changed_tools:
        return "changed"
    if name in session.suspicious_tools:
        return "held back"
    return "new" if name in session.new_tools else "pinned"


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
            f"{name} was held back: its definition looks wrong, or it couldn't be checked.",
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
