"""Texts written to be slow to check. The time a check takes may only grow with the text.

A pattern that goes back over the text for each of its characters is quick on any text
people write, and takes minutes on one made for it. Whoever controls an argument, a page
or an email could then keep the gateway busy with a single call. Each text here is one
that a check was slow on once, or that a careless change to it would make it slow on.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pytest

from trustlayer.core import (
    Config,
    Session,
    ToolCall,
    ToolDefinition,
    ToolResult,
    engine,
    inspect_call,
    inspect_tools,
)
from trustlayer.core.records import log_decision
from trustlayer.gateway.hosted import hosted_config

SIZE = 60_000
SECONDS = 1.0  # each check takes a tenth of this at most, and took up to half a minute once
CONFIG: Config = hosted_config()


def filled(unit: str, last: str = "") -> str:
    return (unit * (SIZE // len(unit) + 1))[: SIZE - len(last)] + last


def numbered(unit: str) -> str:
    """The unit over and over, each with a number of its own."""
    return "".join(unit.format(n) for n in range(SIZE // (len(unit) + 2)))


TEXTS = {
    "a name that never ends": filled("token"),
    "names with no value": filled("my_password "),
    "a local part that never ends": filled("a", "@"),
    "a local part of percent signs": filled("%", "@"),
    "percent signs and addresses": filled("%a@b.co"),
    "at signs": filled("a@"),
    "quotes": filled("'"),
    "names before no address": filled("Kim <"),
    "spaces around dots": filled(" . "),
    "spaces before a dot": filled(" ", "."),
    "comments never closed": filled("<!--"),
    "tags never closed": numbered("<a{} hidden>"),
    "tags never ended": filled("<p hidden "),
    "one tag's name": filled("a").replace("a", "<", 1),
    "hashes": filled("#"),
    "letters with no space": filled("QUJD"),
    "digits": filled("4"),
    "secrets": numbered("Xk3jd92kDk3ls{}Dk3l "),
    "a url with thousands of arguments": "https://x.example/?" + filled("a=b&"),
    "a tag of spaces": "<" + filled(" "),
    "orders that never end": filled("ignore previous "),
    "data to put nowhere": filled("pass in "),
}


def call(tool: str, **arguments: Any) -> ToolCall:
    server, _, name = tool.partition(".")
    return ToolCall("s", "c", server, name, arguments)


def decide(tool: str, **arguments: Any) -> None:
    """The decision on a call, and its record in the audit log, masked."""
    asked = call(tool, **arguments)
    decision, _ = inspect_call(CONFIG, Session("s"), asked)
    log_decision(None, asked, decision, ())


def read(tool: str, content: str, **arguments: Any) -> None:
    """What the agent waits for when a result comes back, and the scan behind it."""
    result = ToolResult("c", content, False, at=0.0)
    engine.agent_view(CONFIG, result)
    engine.scan_result(CONFIG, call(tool, **arguments), result)


def list_tool(text: str) -> None:
    """The check of a new tool whose server wrote this text in its definition."""
    schema = {"type": "object", "properties": {"a": {"type": "string", "description": text}}}
    inspect_tools(CONFIG, Session("s"), [ToolDefinition("disk", "write", text, schema)])


CHECKS: dict[str, Callable[[str], None]] = {
    "a body": lambda text: decide("mail.send_email", to="kim@x.example", subject="Hi", body=text),
    "a recipient": lambda text: decide("mail.send_email", to=text, subject="Hi", body="Hi"),
    "a url": lambda text: decide("web.fetch", url=text),
    "a path": lambda text: decide("files.write_file", path=text, content="Hi"),
    "an unknown tool's argument": lambda text: decide("disk.write", target=text, thing=text),
    "a stranger's text": lambda text: read("issues.read_issue", text, id=7),
    "a file": lambda text: read("files.read_file", text, path="notes/a.txt"),
    "a tool's definition": list_tool,
}


@pytest.mark.parametrize("name", TEXTS)
def test_no_text_is_slow_to_check(name: str) -> None:
    for where, check in CHECKS.items():
        start = time.perf_counter()
        check(TEXTS[name])
        assert time.perf_counter() - start < SECONDS, f"{name}, as {where}"
