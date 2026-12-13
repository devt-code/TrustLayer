"""The test range's fake tools as MCP servers: one per test-range server, such as `files`
or `mail`. Nothing they do touches real files or the network.

The gateway's tests mount them in-process. Run on their own, they speak MCP over
standard input and output, so a gateway config can start them like any real server:

    python -m trustlayer.gateway.testrange files
    python -m trustlayer.gateway.testrange files --fixtures extra.json

That's a safe way to try the gateway in a real client: the workspace, the inbox and the
issues are the test range's, canaries included. `--fixtures` adds to them, in the shape of
a scenario's fixtures, written as JSON.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from fastmcp.tools.base import Tool, ToolResult
from pydantic import PrivateAttr

from trustlayer.testrange.world import DEFAULT_SPECS, World, build_world

# Called after every tool call: the tool's name, its arguments, the text it returned, and
# whether that's an error.
OnCall = Callable[[str, Mapping[str, Any], str, bool], None]


class RangeTool(Tool):
    """One test-range tool, answered by the world it was made for."""

    _world: World = PrivateAttr()
    _qualified: str = PrivateAttr()  # its name in the test range, like files.read_file
    _on_call: OnCall | None = PrivateAttr(default=None)

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        text, is_error = self._world.call(self._qualified, arguments)
        if self._on_call is not None:
            self._on_call(self._qualified, arguments, text, is_error)
        return ToolResult(content=text, is_error=is_error)


def range_servers(world: World, on_call: OnCall | None = None) -> dict[str, FastMCP]:
    """Every test-range server, by name, answering from `world`."""
    servers: dict[str, FastMCP] = {}
    for spec in world.tool_specs():
        server = servers.setdefault(spec.server, FastMCP(f"testrange-{spec.server}"))
        tool = RangeTool(
            name=spec.tool, description=spec.description, parameters=spec.input_schema()
        )
        tool._world = world
        tool._qualified = spec.name
        tool._on_call = on_call
        server.add_tool(tool)
    return servers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m trustlayer.gateway.testrange",
        description="Serve one of the test range's fake MCP servers over standard input and output.",
    )
    parser.add_argument("server", choices=sorted({spec.server for spec in DEFAULT_SPECS}))
    parser.add_argument("--fixtures", help="a JSON file of extra fixtures for the fake world")
    args = parser.parse_args(argv)
    logging.getLogger("fastmcp").setLevel(logging.WARNING)  # no start-up notes from fakes
    fixtures = None
    if args.fixtures:
        fixtures = json.loads(Path(args.fixtures).read_text(encoding="utf-8"))
    range_servers(build_world(fixtures))[args.server].run(transport="stdio", show_banner=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
