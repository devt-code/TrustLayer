"""The MCP gateway: the shell that puts the core between an agent and its tools.

The agent's client (Claude Desktop or Claude Code) starts TrustLayer as if it were one
MCP server. TrustLayer starts the user's real servers itself, mounts each one under its
name, and runs the core on every tool list, every call and every result.

- `config`: which servers to start, and which policy and pins to use.
- `guard`: the core's decisions for one session, and the audit log they leave.
- `server`: the MCP side, built on FastMCP.
- `testrange`: the test range's fake tools as MCP servers, for tests and safe trials.
- `hosted`: the hosted mode, one MCP endpoint over HTTP for the live demo's personal
  links, each with a sandbox of the test range of its own.

This package is the only code that imports FastMCP.
"""
