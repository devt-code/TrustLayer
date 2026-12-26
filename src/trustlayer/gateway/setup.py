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
6. writes each file whole, at once, keeping the original's permissions, and a link stays
   a link. Server entries can hold keys and tokens, so the gateway config and the backups
   are readable only by you, and nothing here ever prints an entry's arguments or
   environment.

`init` can run again: to move servers added since, or to start another version of
TrustLayer. Servers that are behind it already stay there, under their names.

`--testrange` adds the test range's fake servers too: a safe way to try the gateway in a
real client, canaries included, with one attack planted in the issues (see
`trustlayer.gateway.testrange`). The gateway config then uses the test range's policy. Both
are only for trying it: the next `init` without `--testrange` takes them out again, so they
never end up beside real servers for good.

`undo` takes TrustLayer out of the client's file, however often `init` ran. It puts back
every server `init` moved and keeps everything else in the file as it is now: servers added
since, and what clients save there themselves, like Claude Code's state. When that comes to
the same JSON as before the first `init`, whatever its order and spacing (Claude Desktop
saves its settings in another order when it starts), the backup itself goes back, byte for
byte. `--force` puts back exactly the servers from before the first `init`, and the whole
backup when the file can't be read any more.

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
from trustlayer.core.cleaning import visible
from trustlayer.gateway.auditlog import make_folder, trustlayer_home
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
    tried: bool = False  # an earlier --testrange is taken out again
    updated: bool = False  # the entry from an earlier init starts this copy from now on
    replaced: bool = False  # the trustlayer entry there now starts something else
    client_before: dict[str, Any] = field(default_factory=dict)
    client_after: dict[str, Any] = field(default_factory=dict)
    gateway_before: dict[str, Any] = field(default_factory=dict)
    gateway_after: dict[str, Any] = field(default_factory=dict)

    @property
    def changes(self) -> bool:
        return (
            self.original is None
            or self.client_after != self.client_before
            or self.gateway_after != self.gateway_before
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

    before = _parse(gateway.read_bytes(), gateway) if gateway.exists() else {}
    if not isinstance(before.get("mcpServers", {}), dict):
        raise SetupError(f"{gateway}: mcpServers isn't an object, so nothing was changed")
    existing = _own_part(before, _given_back(home, target))
    gateway_servers: dict[str, Any] = existing["mcpServers"]
    plan = Plan(target, gateway, original, testrange=testrange)
    plan.client_before, plan.gateway_before = data, before
    plan.tried = not testrange and (
        _testrange_policy(before)
        or any(map(_from_testrange, before.get("mcpServers", {}).values()))
    )

    movable = {name: _spec(entry) for name, entry in _movable(servers).items()}
    already = _names_behind(movable, gateway_servers)
    kept: dict[str, Any] = {}
    for name, entry in servers.items():
        if name == ENTRY:
            continue  # replaced below
        why = _why_it_stays(entry)
        if why:
            plan.left[name] = why
            kept[name] = entry
            continue
        new_name = already.get(name) or _usable_name(name, taken=set(gateway_servers))
        if new_name != name:
            plan.renamed[name] = new_name
        gateway_servers[new_name] = movable[name]
        plan.moved.append(new_name)

    if testrange:
        if "policy" in existing:
            raise SetupError(
                f"{gateway} names a policy of its own, which the test range's would replace. Try "
                "the test range in another client, or in one project of Claude Code's (--project)"
            )
        for server in sorted({spec.server for spec in DEFAULT_SPECS}):
            if server in gateway_servers:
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
    if servers.get(ENTRY, ours) != ours:
        plan.updated = _starts(servers[ENTRY], gateway)
        plan.replaced = not plan.updated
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
            "written": hashlib.sha256(written).hexdigest(),  # for the undo of version 0.1.0
            "at": stamp,
        }
    )
    _write(backups / MANIFEST, _dump(manifest), 0o600)
    return backup


@dataclass(frozen=True, slots=True)
class Undone:
    path: Path
    how: str  # "restored": the first backup, whole; "removed": init made the file; "edited"
    backup: Path | None
    put_back: tuple[str, ...]  # the servers that are in the file again


def in_place(target: Target, *, home: Path | None = None) -> Path | None:
    """The file undo would change: one init changed and undo hasn't put back. None without
    one."""
    runs = _to_undo(_manifest(home or trustlayer_home()), target)
    return Path(runs[0]["path"]) if runs else None


def undo(target: Target, *, home: Path | None = None, force: bool = False) -> Undone:
    """Take TrustLayer out of the client's file again. Raises SetupError."""
    home = home or trustlayer_home()
    manifest = _manifest(home)
    runs = _to_undo(manifest, target)
    if not runs:
        raise SetupError(f"init hasn't changed {target.label}'s config, so there's nothing to undo")
    path = Path(runs[0]["path"])
    found = [_backup(run) for run in runs]  # what init found each time
    original = found[0] or {}
    try:
        now = _parse(path.read_bytes(), path) if path.exists() else None
        _servers(now or {}, target)
    except SetupError as exc:
        if not force:
            raise SetupError(f"{exc}. --force puts back the file from before init") from None
        now = None
    if now is None:  # gone, or unreadable: the last copy init made is what's left of it
        now = copy.deepcopy(found[-1] or {})
    here = _servers(now, target)
    after = _servers(original, target) if force else _servers_without_init(here, found, target)
    put_back = tuple(name for name, entry in after.items() if here.get(name) != entry)
    if after or _servers_key(original, target):
        _set_servers(now, target, copy.deepcopy(after))
    else:
        _drop_servers(now, target)

    backup = None if found[0] is None else Path(runs[0]["backup"])
    if backup is None and not now:  # there was no file before init, and nothing else is in it
        path.unlink(missing_ok=True)
        how = "removed"
    elif backup is not None and _canonical(now) == _canonical(original):
        _write(path, backup.read_bytes(), int(runs[0]["mode"]))
        how = "restored"
    else:
        mode = path.stat().st_mode & 0o777 if path.exists() else int(runs[0]["mode"])
        _write(path, _dump(now), mode)
        how = "edited"
    for run in runs:
        run["undone"] = time.strftime("%Y%m%d-%H%M%S")
    _write(home / "backups" / MANIFEST, _dump(manifest), 0o600)
    return Undone(path, how, backup, put_back)


def _to_undo(manifest: list[dict[str, Any]], target: Target) -> list[dict[str, Any]]:
    """Every init of the client's file that isn't undone yet, oldest first. Through
    --client-config two files can share a target's name: undo takes the one the target
    names, and otherwise the one init changed last."""
    runs = [run for run in manifest if run["target"] == target.name and not run.get("undone")]
    paths = [run["path"] for run in runs]
    path = str(target.path) if str(target.path) in paths else paths[-1] if paths else None
    return [run for run in runs if run["path"] == path]


def _backup(run: dict[str, Any]) -> dict[str, Any] | None:
    """The client's file as one init found it, or None when there was none."""
    if run["backup"] is None:
        return None
    path = Path(run["backup"])
    if not path.exists():
        raise SetupError(
            f"the backup {path} is gone, so undo can't tell what was in {run['path']}, and "
            f"changed nothing. The servers init moved are in the gateway config, "
            f"{path.parent.parent / run['target']}.json"
        )
    return _parse(path.read_bytes(), path)


def _starts(entry: Any, gateway: Path) -> bool:
    """Whether a trustlayer entry starts this gateway config, as init writes it."""
    args = entry.get("args") if isinstance(entry, dict) else None
    return isinstance(args, list) and args[-2:] == ["--config", str(gateway)]


def _servers_without_init(
    here: dict[str, Any], found: list[dict[str, Any] | None], target: Target
) -> dict[str, Any]:
    """The client's servers as they'd be if init had never run: every one it moved, and those
    in the file now. A moved server whose name another one has since taken gets the next free
    name, so none is lost."""
    after: dict[str, Any] = {name: entry for name, entry in here.items() if name != ENTRY}
    moved: list[tuple[str, Any]] = []
    for original in found:
        for server in _movable(_servers(original or {}, target)).items():
            if server not in moved:  # an installer can add its own again, and init move it again
                moved.append(server)
    for name, entry in moved:
        after.setdefault(name, entry)
    for name, entry in moved:
        if after[name] != entry:
            after[_next_free(name, after)] = entry
    first = _servers(found[0] or {}, target)
    if ENTRY in first:  # there before init: someone's own, or from another $TRUSTLAYER_HOME
        after[ENTRY] = first[ENTRY]
    # In their old order, with the later ones after them.
    return {name: after[name] for name in [*(n for n in first if n in after), *after]}


def _given_back(home: Path, target: Target) -> list[Any]:
    """The servers undo put back in the client's file, as the gateway config has them; none
    while an init is still in place."""
    runs = [run for run in _manifest(home) if run["target"] == target.name]
    if any(not run.get("undone") for run in runs):
        return []
    found = [_backup(run) for run in runs if run["backup"] and Path(run["backup"]).exists()]
    return [
        _spec(entry)
        for original in found
        for entry in _movable(_servers(original or {}, target)).values()
    ]


def _own_part(gateway: dict[str, Any], given_back: list[Any]) -> dict[str, Any]:
    """The part of the gateway config this init keeps: the user's settings, and the servers
    behind TrustLayer. What undo gave back isn't there any more: init moves it again, under
    its old name. And the test range is there only while init runs with --testrange."""
    kept = dict(gateway)
    if _testrange_policy(gateway):
        del kept["policy"]
    kept["mcpServers"] = {
        name: entry
        for name, entry in gateway.get("mcpServers", {}).items()
        if entry not in given_back and not _from_testrange(entry)
    }
    return kept


def _from_testrange(entry: Any) -> bool:
    args = entry.get("args") if isinstance(entry, dict) else None
    return isinstance(args, list) and args[:2] == ["-m", "trustlayer.gateway.testrange"]


def _testrange_policy(gateway: dict[str, Any]) -> bool:
    """Whether the policy is the test range's, wherever that copy of TrustLayer is installed."""
    return Path(str(gateway.get("policy", ""))).parts[-3:] == POLICY_FILE.parts[-3:]


def _movable(servers: dict[str, Any]) -> dict[str, Any]:
    """The servers init moves: every one TrustLayer can start, except TrustLayer itself."""
    return {n: entry for n, entry in servers.items() if n != ENTRY and not _why_it_stays(entry)}


def _spec(entry: dict[str, Any]) -> dict[str, Any]:
    """A client's server entry, as the gateway config has it."""
    return {key: value for key, value in entry.items() if key != "type"}


def _next_free(name: str, taken: dict[str, Any]) -> str:
    candidate, n = name, 2
    while candidate in taken:
        candidate, n = f"{name}-{n}", n + 1
    return candidate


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
    and environment can hold secrets. A project's file can come from anyone, so each line
    is made safe to print."""
    verb = "Would change" if dry_run else "Will change"
    lines = [f"{verb} {plan.target.label}'s config, {plan.target.path}:"]
    if plan.updated:
        lines.append(f"  the trustlayer entry starts this copy from now on: version {__version__}")
    if plan.replaced:
        lines.append(
            "  replaced: the trustlayer entry already there, which starts something else (undo puts "
            "it back)"
        )
    if plan.moved:
        lines.append(f"  behind TrustLayer now: {', '.join(plan.moved)}")
    for old, new in plan.renamed.items():
        taken = new != _usable_name(old, taken=set())
        why = "that name is taken there" if taken else "TrustLayer's server names can't hold that"
        lines.append(f"  renamed {old} to {new}: {why}")
    for name, why in plan.left.items():
        lines.append(f"  left as it is, and not protected: {name} ({why})")
    if plan.testrange:
        lines.append("  added the test range's fake servers, under the test range's policy")
        if any(not _from_testrange(entry) for entry in plan.gateway_after["mcpServers"].values()):
            lines.append("  that policy covers your own servers too, until init runs without it")
    if plan.tried:
        lines.append("  taken out again: the test range's fake servers and its policy")
    lines.append(f"  the gateway config: {plan.gateway}")
    if dry_run:
        lines.append("Nothing was written (dry run).")
    return "\n".join(visible(line) for line in lines)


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


def _names_behind(servers: dict[str, Any], behind: dict[str, Any]) -> dict[str, str]:
    """The names these servers have behind TrustLayer already, where they are: installers add
    theirs to the client's file again. Two can look alike, `files` and `files-2` with the
    same command, so this pairs as many as it can, or one of them would start twice."""
    could: dict[str, list[str]] = {}
    for name, spec in servers.items():
        usual = _usable_name(name, taken=set())
        numbered = re.compile(re.escape(usual) + r"(-\d+)?")
        same = [there for there, known in behind.items() if known == spec]
        could[name] = sorted(filter(numbered.fullmatch, same), key=lambda there: there != usual)
    whose: dict[str, str] = {}

    def pair(name: str, tried: set[str]) -> bool:
        """Finds this one a name, if need be by moving another one to its next best."""
        for there in could[name]:
            if there not in tried:
                tried.add(there)
                if there not in whose or pair(whose[there], tried):
                    whose[there] = name
                    return True
        return False

    for name in servers:
        pair(name, set())
    return {name: there for there, name in whose.items()}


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


def _servers_key(data: dict[str, Any], target: Target) -> bool:
    """Whether the file has a place for servers, even an empty one."""
    holder: Any = data
    for key in target.keys[:-1]:
        holder = holder.get(key) if isinstance(holder, dict) else None
    return isinstance(holder, dict) and target.keys[-1] in holder


def _set_servers(data: dict[str, Any], target: Target, servers: dict[str, Any]) -> None:
    holder = data
    for key in target.keys[:-1]:
        holder = holder.setdefault(key, {})
    holder[target.keys[-1]] = servers


def _manifest(home: Path) -> list[dict[str, Any]]:
    path = home / "backups" / MANIFEST
    if not path.exists():
        return []
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        found = None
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
    """Write a file whole, at once, with the given permissions from the start. A link stays
    one: the file it leads to is written."""
    make_folder(path.parent)
    path = Path(os.path.realpath(path))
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
