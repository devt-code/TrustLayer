"""Putting TrustLayer in front of a client's MCP servers, and taking it out again.

    trustlayer init --client claude-desktop [--dry-run] [--testrange]
    trustlayer init --client claude-code [--project DIR] [--dry-run]
    trustlayer undo --client claude-desktop | claude-code [--project DIR] [--force]

`init`:
1. reads the client's config, and refuses one that isn't a JSON object, changing nothing;
2. copies the file, byte for byte, to `~/.trustlayer/backups/`, readable only by you;
3. moves every server TrustLayer can start itself (a command, over stdio) into a gateway
   config of its own, renaming any whose name TrustLayer can't use;
4. leaves remote servers where they are, and says they aren't protected;
5. puts one `trustlayer` entry in their place, which starts the gateway on that config;
6. writes each file whole, at once, keeping the original's permissions. Server entries
   can hold keys and tokens, so the gateway config and the backups are readable only by
   you, and nothing here ever prints an entry's arguments or environment.

`--testrange` adds the test range's fake servers too: a safe way to try the gateway in a
real client, canaries included, with one attack planted in the issues (see
`trustlayer.gateway.testrange`). The gateway config then uses the test range's policy.

`undo` puts the backup back, byte for byte, when the file holds what `init` wrote. Clients
save their own files again, though: Claude Desktop puts its settings in another order when
it starts, and Claude Code keeps its state in the same file as its servers. So the same
JSON in another order or spacing counts as unchanged, and when only the rest of the file
changed since `init`, undo puts back just the servers and keeps the rest. If the servers
themselves changed, say because one was added there, it says so and needs `--force`, which
puts back the servers from before `init` all the same.

Claude Code rewrites `~/.claude.json` while it runs, so quit every Claude Code session
before running `init` or `undo` for it. A project's `.mcp.json` has no such problem.

This module reads and writes files, so it's shell code. It never imports FastMCP.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trustlayer import __version__
from trustlayer.gateway.auditlog import trustlayer_home
from trustlayer.gateway.config import SERVER_NAME, ConfigError, config_from_dict
from trustlayer.testrange import POLICY_FILE
from trustlayer.testrange.world import DEFAULT_SPECS

ENTRY = "trustlayer"  # the one server entry init leaves in the client's config
CLIENTS = ("claude-desktop", "claude-code")
MANIFEST = "manifest.json"
_REMOTE_TYPES = frozenset({"http", "sse", "streamable-http", "streamableHttp", "ws"})
_STDIO_KEYS = frozenset({"command", "args", "env", "cwd", "type"})


class SetupError(Exception):
    """Something init or undo can't do, and why. Nothing was changed."""


@dataclass(frozen=True, slots=True)
class Target:
    """Where a client keeps the servers init takes over."""

    name: str  # names the gateway config and the backups, like claude-desktop
    label: str  # for people, like Claude Desktop
    path: Path  # the file holding the servers
    keys: tuple[str, ...]  # where its mcpServers object sits inside the file
    after: str  # what the user does next, for the client to notice
    client: str = ""  # as `--client` names it
    project: Path | None = None  # for a project's .mcp.json

    def undo_command(self, cli: str = "trustlayer") -> str:
        """The command that puts the client's file back, with `cli` running TrustLayer."""
        project = f" --project {shlex.quote(str(self.project))}" if self.project else ""
        return f"{cli} undo --client {self.client}{project}"

    @property
    def reload(self) -> str:
        """What the user does after undo, for the client to read its file again."""
        if self.client == "claude-desktop":
            return f"Quit {self.label} completely and open it again, so it reads the config."
        where = f" in {self.project}" if self.project else ""
        return f"Start a new {self.label} session{where}, so it reads the config."


def target_for(client: str, *, project: Path | None = None, config: Path | None = None) -> Target:
    """The file and place a client keeps its servers. `config` overrides the file."""
    if client == "claude-desktop":
        path = config or _desktop_config()
        after = "Quit Claude Desktop completely and open it again, so it reads the new config."
        return Target("claude-desktop", "Claude Desktop", path, ("mcpServers",), after, client)
    if client == "claude-code" and project is None:
        path = config or Path.home() / ".claude.json"
        after = "Start a new Claude Code session, so it reads the new config."
        return Target("claude-code", "Claude Code", path, ("mcpServers",), after, client)
    if client == "claude-code":
        root = project.expanduser().resolve()  # type: ignore[union-attr]
        slug = re.sub(r"[^A-Za-z0-9]+", "-", root.name).strip("-").lower() or "project"
        digest = hashlib.sha256(str(root).encode()).hexdigest()[:8]
        path = config or root / ".mcp.json"
        after = f"Start Claude Code in {root}; it asks you to trust the new trustlayer server."
        name = f"claude-code-{slug}-{digest}"
        return Target(name, "Claude Code", path, ("mcpServers",), after, client, root)
    raise SetupError(f"unknown client {client!r}; expected one of {', '.join(CLIENTS)}")


def _desktop_config() -> Path:
    if sys.platform == "darwin":
        return (
            Path.home()
            / "Library"
            / "Application Support"
            / "Claude"
            / "claude_desktop_config.json"
        )
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
        return base / "Claude" / "claude_desktop_config.json"
    return Path.home() / ".config" / "Claude" / "claude_desktop_config.json"


def gateway_command() -> list[str]:
    """How a client should start this TrustLayer, as absolute paths: clients start
    servers with a short PATH. Run from a throwaway `uvx` environment, it's `uvx` itself,
    since that environment can be cleared away later."""
    uvx = shutil.which("uvx")
    if uvx and "archive-v0" in sys.prefix:  # pinned, so a later release can't slip in
        return [uvx, f"mcp-trustlayer=={__version__}"]
    return [sys.executable, "-m", "trustlayer.cli"]


def cli_command() -> str:
    """How the user runs this TrustLayer's commands in a terminal, for the next steps init
    prints and a held call's code: plain `trustlayer` only when that's this copy on PATH.
    A development install and `uvx` put nothing there."""
    if "archive-v0" in sys.prefix:  # a throwaway uvx environment, as in gateway_command
        return f"uvx mcp-trustlayer=={__version__}"
    script = Path(sys.executable).parent / "trustlayer"
    found = shutil.which("trustlayer")
    if found and script.exists() and Path(found).resolve() == script.resolve():
        return "trustlayer"
    if script.exists():
        return _shown(script)
    return f"{_shown(Path(sys.executable))} -m trustlayer.cli"


def _shown(path: Path) -> str:
    """A path as a shell takes it, with the home folder written as ~."""
    try:
        return f"~/{shlex.quote(str(path.relative_to(Path.home())))}"
    except ValueError:
        return shlex.quote(str(path))


@dataclass
class Plan:
    """What init would change. Nothing is written until `apply`."""

    target: Target
    gateway: Path  # the gateway config the trustlayer entry starts
    original: bytes | None  # the client's file as it is now, or None if there's none
    moved: list[str] = field(default_factory=list)  # gateway names of the servers moved
    renamed: dict[str, str] = field(default_factory=dict)  # client name to gateway name
    left: dict[str, str] = field(default_factory=dict)  # client name to why it stays
    testrange: bool = False
    client_after: dict[str, Any] = field(default_factory=dict)
    gateway_after: dict[str, Any] = field(default_factory=dict)

    @property
    def changes(self) -> bool:
        return (
            self.original is None or _dump(self.client_after) != self.original or bool(self.moved)
        )


def plan_init(
    target: Target,
    *,
    home: Path | None = None,
    command: list[str] | None = None,
    testrange: bool = False,
) -> Plan:
    """Work out init's changes for one client. Raises SetupError."""
    home = home or trustlayer_home()
    gateway = home / f"{target.name}.json"
    original = target.path.read_bytes() if target.path.exists() else None
    data = _parse(original, target.path) if original is not None else {}
    servers = _servers(data, target)

    existing = _parse(gateway.read_bytes(), gateway) if gateway.exists() else {}
    gateway_servers: dict[str, Any] = dict(existing.get("mcpServers") or {})
    plan = Plan(target, gateway, original, testrange=testrange)

    kept: dict[str, Any] = {}
    for name, entry in servers.items():
        if name == ENTRY:
            continue  # ours, from an earlier init: it's replaced below
        why = _why_it_stays(entry)
        if why:
            plan.left[name] = why
            kept[name] = entry
            continue
        new_name = _usable_name(name, taken=set(gateway_servers))
        if new_name != name:
            plan.renamed[name] = new_name
        gateway_servers[new_name] = {k: v for k, v in entry.items() if k != "type"}
        plan.moved.append(new_name)

    if testrange:
        for server in sorted({spec.server for spec in DEFAULT_SPECS}):
            if server in gateway_servers and server not in plan.moved:
                continue  # added by an earlier --testrange
            if server in plan.moved:
                raise SetupError(
                    f"a server of yours is already called {server!r}; the test range needs that name"
                )
            gateway_servers[server] = {
                "command": sys.executable,
                "args": ["-m", "trustlayer.gateway.testrange", server, "--demo"],
            }
    if not gateway_servers:
        raise SetupError(
            f"{target.label} has no servers TrustLayer can start, so there is nothing to protect "
            "(add --testrange to try it with the test range's fake servers)"
        )

    plan.gateway_after = {**existing, "mcpServers": gateway_servers}
    if testrange:
        plan.gateway_after["policy"] = str(POLICY_FILE)
    try:  # the gateway must accept what init writes
        config_from_dict(plan.gateway_after, gateway.parent)
    except ConfigError as exc:
        raise SetupError(f"the gateway config would be wrong: {exc}") from None

    entry = command or gateway_command()
    ours = {"command": entry[0], "args": [*entry[1:], "serve", "--config", str(gateway)]}
    plan.client_after = copy.deepcopy(data)
    _set_servers(plan.client_after, target, {**kept, ENTRY: ours})
    return plan


def apply(plan: Plan, *, home: Path | None = None) -> Path | None:
    """Make init's changes: the backup, the gateway config, the client's file, the
    manifest. Returns the backup, or None when there was no file to back up."""
    home = home or trustlayer_home()
    backups = home / "backups"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = None
    mode = 0o600
    if plan.original is not None:
        mode = plan.target.path.stat().st_mode & 0o777
        backup = _free(backups / f"{plan.target.name}-{stamp}.json")
        _write(backup, plan.original, 0o600)
    _write(plan.gateway, _dump(plan.gateway_after), 0o600)
    written = _dump(plan.client_after)
    _write(plan.target.path, written, mode)
    manifest = _manifest(home)
    manifest.append(
        {
            "target": plan.target.name,
            "path": str(plan.target.path),
            "backup": None if backup is None else str(backup),
            "mode": mode,
            "written": hashlib.sha256(written).hexdigest(),
            "at": stamp,
        }
    )
    _write(backups / MANIFEST, _dump(manifest), 0o600)
    return backup


@dataclass(frozen=True, slots=True)
class Undone:
    path: Path
    how: str  # "restored": the backup, whole; "removed": init made the file; "servers": just those
    backup: Path | None
    forced: bool


def undo(target: Target, *, home: Path | None = None, force: bool = False) -> Undone:
    """Put back what init replaced. Raises SetupError."""
    home = home or trustlayer_home()
    manifest = _manifest(home)
    entries = [e for e in manifest if e["target"] == target.name and not e.get("undone")]
    if not entries:
        raise SetupError(f"init hasn't changed {target.label}'s config, so there's nothing to undo")
    entry = entries[-1]
    path = Path(entry["path"])
    backup = None if entry["backup"] is None else Path(entry["backup"])
    original = None if backup is None else backup.read_bytes()
    current = path.read_bytes() if path.exists() else None
    servers_kept, rest_kept, now = _since_init(current, original, entry, target)
    if not servers_kept and not force:
        raise SetupError(
            f"the servers in {path} changed since init, perhaps one was added there. Undo "
            "would put back the servers from before init and drop those changes; run it "
            "again with --force to do that anyway"
        )
    if now is None or rest_kept:  # nothing else to keep: the file as it was, whole
        if original is None:  # there was no file before init
            path.unlink(missing_ok=True)
            how = "removed"
        else:
            _write(path, original, int(entry["mode"]))
            how = "restored"
    else:  # the client changed the rest since init: keep that, and put back the servers
        _put_back_servers(now, original, target, path)
        _write(path, _dump(now), path.stat().st_mode & 0o777)
        how = "servers"
    entry["undone"] = time.strftime("%Y%m%d-%H%M%S")
    _write(home / "backups" / MANIFEST, _dump(manifest), 0o600)
    return Undone(path, how, backup, forced=not servers_kept)


def _since_init(
    current: bytes | None, original: bytes | None, entry: dict[str, Any], target: Target
) -> tuple[bool, bool, dict[str, Any] | None]:
    """How the client's file changed since init: whether its servers are still the ones
    init wrote, whether the rest is as it was before init (order and spacing aside), and
    the file as it is now, or None when it's gone or can't be read."""
    if current is None:
        return True, True, None  # gone, so putting the backup back loses nothing
    path = Path(entry["path"])
    try:
        now = _parse(current, path)
        servers = _servers(now, target)
        before = {} if original is None else _parse(original, path)
    except SetupError:
        return False, True, None
    written = copy.deepcopy(before)  # what init wrote, if these are still its servers
    _set_servers(written, target, copy.deepcopy(servers))
    servers_kept = hashlib.sha256(_dump(written)).hexdigest() == entry["written"]
    rest_kept = _canonical(_without_servers(now, target)) == _canonical(
        _without_servers(before, target)
    )
    return servers_kept, rest_kept, now


def _put_back_servers(
    now: dict[str, Any], original: bytes | None, target: Target, path: Path
) -> None:
    """Give the file as it is now the servers it had before init, or none if it had none."""
    found: Any = {} if original is None else _parse(original, path)
    for key in target.keys:
        found = found.get(key) if isinstance(found, dict) else None
    if found is None:
        _drop_servers(now, target)
    else:
        _set_servers(now, target, found)


def _without_servers(data: dict[str, Any], target: Target) -> dict[str, Any]:
    """A copy of the file without its servers: the part init leaves alone."""
    rest = copy.deepcopy(data)
    _drop_servers(rest, target)
    return rest


def _drop_servers(data: dict[str, Any], target: Target) -> None:
    holder: Any = data
    for key in target.keys[:-1]:
        holder = holder.get(key) if isinstance(holder, dict) else None
    if isinstance(holder, dict):
        holder.pop(target.keys[-1], None)


def _canonical(data: Any) -> str:
    """The same JSON gives the same text, whatever the order of its keys and its spacing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def format_plan(plan: Plan, *, dry_run: bool) -> str:
    """What init will change, or would in a dry run. Only server names: their arguments
    and environment can hold secrets."""
    verb = "Would change" if dry_run else "Will change"
    lines = [f"{verb} {plan.target.label}'s config, {plan.target.path}:"]
    if plan.moved:
        lines.append(f"  behind TrustLayer now: {', '.join(plan.moved)}")
    for old, new in plan.renamed.items():
        lines.append(f"  renamed {old} to {new}: TrustLayer's server names can't hold that")
    for name, why in plan.left.items():
        lines.append(f"  left as it is, and not protected: {name} ({why})")
    if plan.testrange:
        lines.append("  added the test range's fake servers, under the test range's policy")
    lines.append(f"  the gateway config: {plan.gateway}")
    if dry_run:
        lines.append("Nothing was written (dry run).")
    return "\n".join(lines)


def _why_it_stays(entry: Any) -> str:
    if not isinstance(entry, dict):
        return "its entry isn't an object"
    if "url" in entry or entry.get("type") in _REMOTE_TYPES:
        return "a remote server; TrustLayer starts local servers only"
    unknown = sorted(set(entry) - _STDIO_KEYS)
    if unknown:
        return f"it has settings TrustLayer doesn't know: {', '.join(unknown)}"
    if not isinstance(entry.get("command"), str) or not entry["command"]:
        return "it has no command"
    return ""


def _usable_name(name: str, taken: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9-]+", "-", name).strip("-")[:28] or "server"
    if not SERVER_NAME.fullmatch(base):
        base = f"s-{base}"[:28]
    candidate, n = base, 2
    while candidate in taken or candidate == ENTRY:
        candidate, n = f"{base}-{n}", n + 1
    return candidate


def _parse(raw: bytes, path: Path) -> dict[str, Any]:
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SetupError(f"{path} isn't valid JSON ({exc}), so nothing was changed") from None
    if not isinstance(data, dict):
        raise SetupError(f"{path} isn't a JSON object, so nothing was changed")
    return data


def _servers(data: dict[str, Any], target: Target) -> dict[str, Any]:
    found: Any = data
    for key in target.keys:
        found = found.get(key) if isinstance(found, dict) else None
        if found is None:
            return {}
    if not isinstance(found, dict):
        raise SetupError(f"{target.path}: mcpServers isn't an object, so nothing was changed")
    return found


def _set_servers(data: dict[str, Any], target: Target, servers: dict[str, Any]) -> None:
    holder = data
    for key in target.keys[:-1]:
        holder = holder.setdefault(key, {})
    holder[target.keys[-1]] = servers


def _manifest(home: Path) -> list[dict[str, Any]]:
    path = home / "backups" / MANIFEST
    if not path.exists():
        return []
    found = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(found, list):
        raise SetupError(f"{path} is damaged, so init and undo can't tell what they did")
    return found


def _dump(data: Any) -> bytes:
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _free(path: Path) -> Path:
    """A path nobody has used yet, so a second init in the same second keeps both backups."""
    candidate, n = path, 2
    while candidate.exists():
        candidate, n = path.with_name(f"{path.stem}-{n}{path.suffix}"), n + 1
    return candidate


def _write(path: Path, content: bytes, mode: int) -> None:
    """Write a file whole, at once, with the given permissions from the start."""
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
        os.chmod(draft, mode)
        os.replace(draft, path)
    except BaseException:
        if draft.exists():
            draft.unlink()
        raise
