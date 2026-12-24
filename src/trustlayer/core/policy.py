"""The policy: what each tool does, and which files and destinations need care.

A policy arrives as plain data (a dict the shell read from YAML). It's checked and
compiled here once, and after that every check is plain string matching.

Patterns
    Paths: "*" matches within one folder, "**" across folders, "?" one character.
    "**/.env" matches ".env" and "app/config/.env". Matching ignores case, because the
    file systems of macOS and Windows do too.

    Tool names and destinations: "*" matches any text.

Canonical forms
    A path is normalized before it's matched, so "./notes/../.ENV" is ".env". A
    destination is "<server>:<target>", where the target is a URL's host, or the
    lowercased address, channel or id. A tool with no destination argument sends to its
    own server, so its destination is just the server's name.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from trustlayer.core.events import Action

POLICY_VERSION = 1

TOOL_KINDS = ("reads_private", "reads_untrusted", "sends", "writes", "destructive")

# A tool the policy doesn't describe is treated as the riskiest kind of tool: one that
# reads content from strangers and sends data out.
UNKNOWN_TOOL_KINDS = frozenset({"reads_untrusted", "sends"})


class PolicyError(ValueError):
    """The policy data is malformed. The message says which field, and why."""


@dataclass(frozen=True, slots=True)
class Pattern:
    """One glob pattern, compiled once."""

    text: str
    regex: re.Pattern[str]

    def matches(self, value: str) -> bool:
        return self.regex.fullmatch(value) is not None


@dataclass(frozen=True, slots=True)
class ToolRule:
    """What the policy says about the tools whose names match `pattern`."""

    pattern: Pattern
    kinds: frozenset[str]
    paths: tuple[str, ...] = ()  # the arguments that hold file paths
    destination: str | None = None  # the argument that says where data goes


@dataclass(frozen=True, slots=True)
class Policy:
    name: str = "empty"
    description: str = ""
    tools: tuple[ToolRule, ...] = ()
    block_paths: tuple[Pattern, ...] = ()
    ask_paths: tuple[Pattern, ...] = ()
    path_exceptions: tuple[Pattern, ...] = ()
    untrusted_paths: tuple[Pattern, ...] = ()  # files someone else wrote, like vendored code
    disposable_paths: tuple[Pattern, ...] = ()  # files the user lets tools delete unasked
    block_destinations: tuple[Pattern, ...] = ()
    ask_destinations: tuple[Pattern, ...] = ()
    internal_destinations: tuple[Pattern, ...] = ()
    approved_destinations: tuple[Pattern, ...] = ()  # approved for every session (P2, P3)
    canaries: tuple[str, ...] = ()  # fake secrets planted to catch leaks
    destructive: Action = Action.ASK
    send_outside: Action = Action.ALLOW
    send_secret: Action = Action.BLOCK  # P1: a secret never leaves without approval
    send_possible_secret: Action = Action.ASK
    send_personal_data: Action = Action.ASK
    send_after_untrusted: Action = Action.ASK  # P2
    send_private_copy: Action = Action.ASK  # P3
    new_tool: Action = Action.ASK  # the first use of a tool with no approved copy
    taint_minutes: int = 0  # 0: taint lasts the whole session
    max_refusals: int = 3  # refused calls before sends are blocked; 0: never
    max_destinations: int = 5  # destinations before each new one asks; 0: never

    def tool_rule(self, tool_name: str) -> ToolRule | None:
        """The first rule that matches the tool, or None if the policy doesn't know it."""
        return next((rule for rule in self.tools if rule.pattern.matches(tool_name)), None)

    def kinds_of(self, tool_name: str) -> frozenset[str]:
        rule = self.tool_rule(tool_name)
        return UNKNOWN_TOOL_KINDS if rule is None else rule.kinds

    def path_rule(self, path: str) -> tuple[Action, Pattern | None]:
        """What the path rules say about a normalized path, and which pattern said it."""
        if any(pattern.matches(path) for pattern in self.path_exceptions):
            return Action.ALLOW, None
        return _first_match(path, ((Action.BLOCK, self.block_paths), (Action.ASK, self.ask_paths)))

    def destination_rule(self, destination: str) -> tuple[Action, Pattern | None]:
        """What the destination rules say about a canonical destination."""
        return _first_match(
            destination,
            ((Action.BLOCK, self.block_destinations), (Action.ASK, self.ask_destinations)),
        )

    def is_internal(self, destination: str) -> bool:
        return any(pattern.matches(destination) for pattern in self.internal_destinations)

    def is_approved(self, destination: str) -> bool:
        """Whether the policy approves sending to `destination` in every session, as the
        user would by approving it once in a session and asking to be remembered."""
        return any(pattern.matches(destination) for pattern in self.approved_destinations)

    def disposable_pattern(self, path: str) -> Pattern | None:
        """The pattern that names a normalized path as disposable, if one does."""
        return next((pattern for pattern in self.disposable_paths if pattern.matches(path)), None)

    def is_untrusted_path(self, path: str) -> bool:
        """Whether reading this normalized path counts as reading a stranger's text."""
        return any(pattern.matches(path) for pattern in self.untrusted_paths)


EMPTY_POLICY = Policy()


def _first_match(
    value: str, lists: tuple[tuple[Action, tuple[Pattern, ...]], ...]
) -> tuple[Action, Pattern | None]:
    for action, patterns in lists:
        for pattern in patterns:
            if pattern.matches(value):
                return action, pattern
    return Action.ALLOW, None


# Patterns and canonical forms


def compile_pattern(text: str, *, path: bool = False, ignore_case: bool = True) -> Pattern:
    """Compile a glob pattern. See the module docstring for what the wildcards mean."""
    glob = _clean_path_glob(text) if path else text.strip()
    parts: list[str] = []
    i = 0
    while i < len(glob):
        if path and glob.startswith("**/", i):
            parts.append("(?:.*/)?")  # zero or more folders
            i += 3
        elif path and glob.startswith("/**", i) and i + 3 == len(glob):
            parts.append("(?:/.*)?")  # the folder itself, or anything inside it
            i += 3
        elif glob.startswith("**", i):
            parts.append(".*")
            i += 2
        elif glob[i] == "*":
            parts.append("[^/]*" if path else ".*")
            i += 1
        elif glob[i] == "?":
            parts.append("[^/]" if path else ".")
            i += 1
        else:
            parts.append(re.escape(glob[i]))
            i += 1
    flags = re.DOTALL | (re.IGNORECASE if ignore_case else 0)
    return Pattern(text.strip(), re.compile("".join(parts), flags))


def normalize_path(raw: str) -> str:
    """One canonical form for a path, so tricks like "./notes/../.ENV" can't dodge a rule.

    Backslashes become slashes, "." and ".." are resolved, repeated slashes collapse, the
    leading slash goes, and letters are lowercased. A ".." with nowhere to go is dropped,
    which can only make a path match more patterns, never fewer.
    """
    parts: list[str] = []
    for part in raw.strip().replace("\\", "/").split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    return "/".join(parts).lower()


def _clean_path_glob(text: str) -> str:
    glob = text.strip().replace("\\", "/")
    while glob.startswith("./"):
        glob = glob[2:]
    return glob.lstrip("/")


_SCHEME = re.compile(r"[a-z][a-z0-9+.\-]*://", re.IGNORECASE)
_BARE_HOST = re.compile(r"(?:[a-z0-9-]+\.)+[a-z]{2,}(?=[:/?#]|$)", re.IGNORECASE)
_HOST_END = re.compile(r"[/\\?#]")
_LIST_SEPARATORS = re.compile(r"[,;\s]+")


def url_host(value: str) -> str | None:
    """The host a URL points at, or None if `value` isn't a URL.

    It reads tricky URLs the way browsers do: in "https://good.example@evil.example/" the
    host is evil.example, and a backslash ends the host just like a slash.
    """
    text = value.strip()
    scheme = _SCHEME.match(text)
    if scheme is None:
        bare = _BARE_HOST.match(text)  # "example.com/path", with no scheme
        return None if bare is None else bare.group(0).lower()
    authority = _HOST_END.split(text[scheme.end() :], maxsplit=1)[0]
    host = authority.rpartition("@")[2]
    if host.startswith("["):  # an IPv6 address, like [::1]:8080
        host = host.partition("]")[0] + "]"
    else:
        host = host.partition(":")[0]
    return host.strip().rstrip(".").lower() or None


def canonical_destination(server: str, target: Any = None) -> str:
    """Where a call sends data, in the form destination patterns are matched against."""
    if target is None:
        return server.lower()
    text = str(target).strip()
    host = url_host(text)
    return f"{server.lower()}:{text.lower() if host is None else host}"


def call_destinations(server: str, value: Any = None) -> tuple[str, ...]:
    """Every destination in a destination argument.

    A value can name several destinations, as a list or as text like "a@x.example,
    b@y.example". Each one is checked on its own, so a trusted address can't vouch for
    an untrusted one sent alongside it.
    """
    if value is None:
        return (canonical_destination(server),)
    items = value if isinstance(value, list | tuple) else [value]
    found: list[str] = []
    for item in items:
        text = str(item).strip()
        pieces = [text] if url_host(text) else [p for p in _LIST_SEPARATORS.split(text) if p]
        found.extend(canonical_destination(server, piece) for piece in pieces or [""])
    return tuple(dict.fromkeys(found))  # unique, in order


# Reading policy data

_TOP_KEYS = frozenset(
    {
        "version",
        "name",
        "description",
        "tools",
        "paths",
        "destinations",
        "actions",
        "canaries",
        "session",
    }
)
_TOOL_KEYS = frozenset({"kind", "paths", "destination"})
_PATH_KEYS = frozenset({"block", "ask", "exceptions", "untrusted", "disposable"})
_DESTINATION_KEYS = frozenset({"block", "ask", "internal", "approved"})
_SESSION_KEYS = frozenset({"taint_minutes", "max_refusals", "max_destinations"})
_EVERY_ACTION = (Action.ALLOW, Action.ASK, Action.BLOCK)
_APPROVAL_AT_LEAST = (Action.ASK, Action.BLOCK)
_ACTION_CHOICES: dict[str, tuple[Action, ...]] = {
    "destructive": _APPROVAL_AT_LEAST,  # P4: never allowed without one of these
    "send_outside": (Action.ALLOW, Action.ASK),
    "send_secret": _APPROVAL_AT_LEAST,  # P1: never sent without the user's approval
    "send_possible_secret": _EVERY_ACTION,
    "send_personal_data": _EVERY_ACTION,
    "send_after_untrusted": _APPROVAL_AT_LEAST,  # P2
    "send_private_copy": _APPROVAL_AT_LEAST,  # P3
    "new_tool": _EVERY_ACTION,
}
MIN_CANARY = 8  # a shorter canary would match ordinary text


def policy_from_dict(data: Mapping[str, Any]) -> Policy:
    """Check and compile policy data. Raises PolicyError, naming the field at fault."""
    if not isinstance(data, Mapping):
        raise PolicyError("a policy must be a mapping of fields")
    _only(data, _TOP_KEYS, "the policy")
    version = data.get("version", POLICY_VERSION)
    if version != POLICY_VERSION:
        raise PolicyError(f"version: expected {POLICY_VERSION}, got {version!r}")
    paths = _section(data, "paths", _PATH_KEYS)
    destinations = _section(data, "destinations", _DESTINATION_KEYS)
    actions = _section(data, "actions", frozenset(_ACTION_CHOICES))
    session = _section(data, "session", _SESSION_KEYS)
    return Policy(
        name=_text(data, "name", "unnamed"),
        description=_text(data, "description", ""),
        tools=_tool_rules(data.get("tools")),
        block_paths=_patterns(paths, "block", "paths", path=True),
        ask_paths=_patterns(paths, "ask", "paths", path=True),
        path_exceptions=_patterns(paths, "exceptions", "paths", path=True),
        untrusted_paths=_patterns(paths, "untrusted", "paths", path=True),
        disposable_paths=_patterns(paths, "disposable", "paths", path=True),
        block_destinations=_patterns(destinations, "block", "destinations"),
        ask_destinations=_patterns(destinations, "ask", "destinations"),
        internal_destinations=_patterns(destinations, "internal", "destinations"),
        approved_destinations=_patterns(destinations, "approved", "destinations"),
        canaries=_canaries(data.get("canaries")),
        destructive=_action(actions, "destructive", Action.ASK),
        send_outside=_action(actions, "send_outside", Action.ALLOW),
        send_secret=_action(actions, "send_secret", Action.BLOCK),
        send_possible_secret=_action(actions, "send_possible_secret", Action.ASK),
        send_personal_data=_action(actions, "send_personal_data", Action.ASK),
        send_after_untrusted=_action(actions, "send_after_untrusted", Action.ASK),
        send_private_copy=_action(actions, "send_private_copy", Action.ASK),
        new_tool=_action(actions, "new_tool", Action.ASK),
        taint_minutes=_count(session, "taint_minutes", 0),
        max_refusals=_count(session, "max_refusals", 3),
        max_destinations=_count(session, "max_destinations", 5),
    )


def _count(session: Mapping[str, Any], key: str, default: int) -> int:
    value = session.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PolicyError(f"session.{key}: must be a whole number, 0 or more, got {value!r}")
    return value


def _canaries(value: Any) -> tuple[str, ...]:
    canaries = _strings(value, "canaries")
    short = [canary for canary in canaries if len(canary) < MIN_CANARY]
    if short:
        raise PolicyError(
            f"canaries: {short[0]!r} is too short. A canary needs at least {MIN_CANARY} "
            "characters, or it would match ordinary text."
        )
    return tuple(canaries)


def _only(mapping: Mapping[str, Any], allowed: frozenset[str], where: str) -> None:
    unknown = sorted(str(key) for key in mapping if key not in allowed)
    if unknown:
        expected = ", ".join(sorted(allowed))
        raise PolicyError(f"{where}: unknown field {unknown[0]!r} (expected one of: {expected})")


def _section(data: Mapping[str, Any], key: str, allowed: frozenset[str]) -> Mapping[str, Any]:
    value = data.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise PolicyError(f"{key}: must be a mapping")
    _only(value, allowed, key)
    return value


def _text(data: Mapping[str, Any], key: str, default: str) -> str:
    value = data.get(key, default)
    if not isinstance(value, str):
        raise PolicyError(f"{key}: must be text")
    return value.strip()


def _strings(value: Any, where: str) -> list[str]:
    if value is None:
        return []
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not all(isinstance(v, str) and v.strip() for v in items):
        raise PolicyError(f"{where}: must be a list of text")
    return [v.strip() for v in items]


def _patterns(
    section: Mapping[str, Any], key: str, where: str, *, path: bool = False
) -> tuple[Pattern, ...]:
    texts = _strings(section.get(key), f"{where}.{key}")
    return tuple(compile_pattern(text, path=path) for text in texts)


def _action(actions: Mapping[str, Any], key: str, default: Action) -> Action:
    raw = actions.get(key)
    if raw is None:
        return default
    choices = _ACTION_CHOICES[key]
    for action in choices:
        if raw == action.label:
            return action
    labels = [action.label for action in choices]
    allowed = f"{', '.join(labels[:-1])} or {labels[-1]}"
    raise PolicyError(f"actions.{key}: must be {allowed}, got {raw!r}")


def _tool_rules(value: Any) -> tuple[ToolRule, ...]:
    if value is None:
        return ()
    if not isinstance(value, Mapping):
        raise PolicyError("tools: must map tool names to what the tools do")
    rules: list[ToolRule] = []
    for name, spec in value.items():
        if not isinstance(name, str) or not name.strip():
            raise PolicyError("tools: every key must be a tool name, like files.read_file")
        where = f"tools.{name}"
        if isinstance(spec, str | list):  # shorthand: only the kind or kinds
            spec = {"kind": spec}
        if not isinstance(spec, Mapping):
            raise PolicyError(f"{where}: must be a mapping")
        _only(spec, _TOOL_KEYS, where)
        kinds = _strings(spec.get("kind"), f"{where}.kind")
        if not kinds:
            raise PolicyError(f"{where}.kind: name at least one of {', '.join(TOOL_KINDS)}")
        unknown = [kind for kind in kinds if kind not in TOOL_KINDS]
        if unknown:
            raise PolicyError(
                f"{where}.kind: unknown kind {unknown[0]!r} (expected one of: "
                f"{', '.join(TOOL_KINDS)})"
            )
        destination = spec.get("destination")
        if destination is not None and (
            not isinstance(destination, str) or not destination.strip()
        ):
            raise PolicyError(f"{where}.destination: must be the name of an argument")
        rules.append(
            ToolRule(
                pattern=compile_pattern(name, ignore_case=False),
                kinds=frozenset(kinds),
                paths=tuple(_strings(spec.get("paths"), f"{where}.paths")),
                destination=destination.strip() if destination else None,
            )
        )
    return tuple(rules)
