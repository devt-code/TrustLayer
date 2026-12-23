"""The gateway's configuration: which MCP servers to start, and which policy and pins to use.

The file is JSON. Its `mcpServers` section has the same shape as Claude Desktop's and
Claude Code's, so a server's entry can move from their config to this one unchanged:

    {
      "mcpServers": {
        "files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/Users/me/work"]},
        "notes": {"command": "uvx", "args": ["notes-mcp"], "env": {"NOTES_DIR": "/Users/me/notes"}}
      },
      "policy": "default",
      "pins": "pins.json"
    }

A server's name becomes the prefix of its tools' names: server `files` and tool
`read_file` become `files_read_file`. A name may hold letters, digits and hyphens, but no
underscore, so the first underscore in a tool's name always ends the server's name.

`policy` is a preset name or a policy file. `pins` is the file of approved tool
definitions, which `trustlayer pin` writes, and `log` the audit log; by default they're
`pins.json` and `audit.db` in `~/.trustlayer`, or in `$TRUSTLAYER_HOME`. Relative paths
are read from the config file's folder.

`judge` turns on the Gemma judge, through the Gemini API with the key in the gateway's
GEMINI_API_KEY environment variable. `true` takes the defaults; an object can set the
model, the project's rate limits (`rpm`, `tpm`, `rpd`) and the seconds a data-sending call
waits for the judge (`deadline`):

    "judge": {"model": "gemma-4-26b-a4b-it", "rpm": 15, "tpm": 15000, "rpd": 1000}

This module reads files, so it's shell code.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trustlayer.core.events import ToolDefinition
from trustlayer.gateway.auditlog import trustlayer_home
from trustlayer.judge.client import DEFAULT_MODEL
from trustlayer.judge.scheduler import DEFAULT_LIMITS
from trustlayer.judge.service import DEADLINE
from trustlayer.policies import PRESETS

SERVER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,31}")
PINS_VERSION = 1
PINS_FILE = "pins.json"

_TOP_KEYS = frozenset({"mcpServers", "policy", "pins", "log", "judge"})
_SERVER_KEYS = frozenset({"command", "args", "env", "cwd", "type"})
_JUDGE_KEYS = frozenset({"model", "rpm", "tpm", "rpd", "deadline"})
MAX_DEADLINE = 60.0  # seconds; a data-sending call shouldn't wait longer for the judge


_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand(text: str, environ: Mapping[str, str]) -> str:
    """`${VAR}` and `${VAR:-default}`, as Claude Code expands them in a server's command,
    arguments and environment. A variable that's unset or empty takes its default; with no
    default, it stays as written, as in Claude Code."""

    def value(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if environ.get(name):
            return environ[name]
        return default if default is not None else match.group(0)

    return _VARIABLE.sub(value, text)


def default_pins_path() -> Path:
    """Where the approved tool definitions live unless a config names another file."""
    return trustlayer_home() / PINS_FILE


class ConfigError(ValueError):
    """A gateway config or pins file that can't be used, and why."""


@dataclass(frozen=True, slots=True)
class ServerSpec:
    """One MCP server the gateway starts, and talks to over its standard input and output."""

    name: str
    command: str
    args: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    cwd: str | None = None


@dataclass(frozen=True, slots=True)
class JudgeSettings:
    """The Gemma judge's model, the project's rate limits, and how long a data-sending call
    waits for the judge's answers."""

    model: str = DEFAULT_MODEL
    rpm: int = DEFAULT_LIMITS.rpm
    tpm: int = DEFAULT_LIMITS.tpm
    rpd: int = DEFAULT_LIMITS.rpd
    deadline: float = DEADLINE


@dataclass(frozen=True, slots=True)
class GatewayConfig:
    servers: tuple[ServerSpec, ...]
    policy: str = "default"  # a preset name, or the absolute path of a policy file
    pins: Path | None = None  # the approved tool definitions; None: the default file
    log: Path | None = None  # the audit log; None: the default place
    judge: JudgeSettings | None = None  # the Gemma judge, when it's on


def load_config(path: str | Path) -> GatewayConfig:
    """Read a gateway config file. Raises ConfigError."""
    path = Path(path).expanduser()
    return config_from_dict(_read_json(path, "config"), base_dir=path.resolve().parent)


def config_from_dict(data: Any, base_dir: Path) -> GatewayConfig:
    """Check a parsed config and resolve its paths against `base_dir`. Raises ConfigError."""
    if not isinstance(data, dict):
        raise ConfigError("the config must be a JSON object")
    unknown = sorted(set(data) - _TOP_KEYS)
    if unknown:
        raise ConfigError(f"unknown keys in the config: {', '.join(unknown)}")
    servers = data.get("mcpServers", {})
    if not isinstance(servers, dict):
        raise ConfigError("mcpServers must be an object of named servers")
    specs = tuple(_server(name, entry) for name, entry in servers.items())

    policy = data.get("policy", "default")
    if not isinstance(policy, str) or not policy:
        raise ConfigError("policy must be a preset name or a file path")
    if policy not in PRESETS:
        policy = str((base_dir / Path(policy).expanduser()).resolve())

    paths: dict[str, Path | None] = {}
    for key in ("pins", "log"):
        value = data.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            raise ConfigError(f"{key} must be a file path")
        paths[key] = (base_dir / Path(value).expanduser()).resolve() if value else None
    return GatewayConfig(
        servers=specs,
        policy=policy,
        pins=paths["pins"],
        log=paths["log"],
        judge=_judge(data.get("judge")),
    )


def _judge(entry: Any) -> JudgeSettings | None:
    """The judge's settings: None when it's off (no entry, or false)."""
    if entry is None or entry is False:
        return None
    if entry is True:
        return JudgeSettings()
    if not isinstance(entry, dict):
        raise ConfigError("judge must be true, false or an object of settings")
    unknown = sorted(set(entry) - _JUDGE_KEYS)
    if unknown:
        raise ConfigError(f"unknown keys in judge: {', '.join(unknown)}")
    model = entry.get("model", DEFAULT_MODEL)
    if not isinstance(model, str) or not model.strip():
        raise ConfigError("judge.model must be a model's name, like gemma-4-26b-a4b-it")
    limits: dict[str, int] = {}
    for key in ("rpm", "tpm", "rpd"):
        value = entry.get(key, getattr(DEFAULT_LIMITS, key))
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ConfigError(f"judge.{key} must be a whole number above zero")
        limits[key] = value
    deadline = entry.get("deadline", DEADLINE)
    if (
        isinstance(deadline, bool)
        or not isinstance(deadline, int | float)
        or not 0 < deadline <= MAX_DEADLINE
    ):
        raise ConfigError(
            f"judge.deadline must be a number of seconds, above 0 and at most {MAX_DEADLINE:g}"
        )
    return JudgeSettings(model=model.strip(), deadline=float(deadline), **limits)


def load_pins(path: str | Path) -> dict[str, ToolDefinition]:
    """Read a pins file: the tool definitions the user approved, by name. Raises ConfigError."""
    data = _read_json(Path(path).expanduser(), "pins")
    if not isinstance(data, dict) or data.get("version") != PINS_VERSION:
        raise ConfigError(f"a pins file must be an object with version {PINS_VERSION}")
    tools = data.get("tools")
    if not isinstance(tools, list):
        raise ConfigError("a pins file needs a list of tools")
    pins: dict[str, ToolDefinition] = {}
    for item in tools:
        if not isinstance(item, dict):
            raise ConfigError("each pinned tool must be an object")
        try:
            tool = ToolDefinition(
                server=_text(item, "server"),
                tool=_text(item, "tool"),
                description=item.get("description", ""),
                input_schema=item.get("input_schema", {}),
            )
        except ValueError as exc:
            raise ConfigError(f"a pinned tool is malformed: {exc}") from None
        if not isinstance(tool.description, str) or not isinstance(tool.input_schema, dict):
            raise ConfigError(f"{tool.name}: description must be text and input_schema an object")
        pins[tool.name] = tool
    return pins


def write_pins(path: str | Path, tools: Mapping[str, ToolDefinition]) -> Path:
    """Write a pins file, sorted by name so the file only changes when a definition does."""
    path = Path(path).expanduser()
    data = {
        "version": PINS_VERSION,
        "tools": [
            {
                "server": tool.server,
                "tool": tool.tool,
                "description": tool.description,
                "input_schema": dict(tool.input_schema),
            }
            for _, tool in sorted(tools.items())
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    draft.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(draft, path)  # all at once, so a gateway reloading it never reads half a file
    return path


def _server(name: Any, entry: Any) -> ServerSpec:
    if not isinstance(name, str) or not SERVER_NAME.fullmatch(name):
        raise ConfigError(
            f"server name {name!r}: use up to 32 letters, digits and hyphens, starting with a "
            "letter or digit, and no underscores (an underscore ends the name in tool names)"
        )
    if not isinstance(entry, dict):
        raise ConfigError(f"server {name}: its entry must be an object")
    unknown = sorted(set(entry) - _SERVER_KEYS)
    if unknown:
        raise ConfigError(f"server {name}: unknown keys {', '.join(unknown)}")
    if entry.get("type", "stdio") != "stdio":
        raise ConfigError(
            f"server {name}: only servers started with a command (type stdio) are supported so far"
        )
    command = entry.get("command")
    if not isinstance(command, str) or not command:
        raise ConfigError(f"server {name}: needs a command")
    args = entry.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ConfigError(f"server {name}: args must be a list of text")
    env = entry.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        raise ConfigError(f"server {name}: env must map names to text")
    cwd = entry.get("cwd")
    if cwd is not None and (not isinstance(cwd, str) or not cwd):
        raise ConfigError(f"server {name}: cwd must be a folder path")
    return ServerSpec(name=name, command=command, args=tuple(args), env=dict(env), cwd=cwd)


def _read_json(path: Path, what: str) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"{what} file not found: {path}") from None
    except OSError as exc:
        raise ConfigError(f"can't read the {what} file {path}: {exc.strerror}") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"the {what} file {path} isn't valid JSON (line {exc.lineno}, column {exc.colno})"
        ) from None


def _text(item: Mapping[str, Any], key: str) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be non-empty text")
    return value
