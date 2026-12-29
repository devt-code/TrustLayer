"""The policy: what each tool does, and which files and destinations need care.

A policy arrives as plain data (a dict the shell read from YAML). It's checked and
compiled here once, and after that every check is plain string matching.

Patterns
    Paths: "*" matches within one folder, "**" across folders, "?" one character.
    "**/.env" matches ".env" and "app/config/.env". Matching ignores case, because the
    file systems of macOS and Windows do too.

    Tool names and destinations: "*" matches any text. In the two lists that grant trust,
    `internal` and `approved`, a "*" with more after it stops at anything that could make an
    address lead elsewhere: "mail:*@acme.example" doesn't match kim%x.example@acme.example,
    which asks Acme's server to pass the message on.

What a path or a destination is matched as, `places.py` says.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from trustlayer.core.cleaning import clean_for_agent
from trustlayer.core.events import Action, ToolCall
from trustlayer.core.places import (
    call_destinations,
    is_file_url,
    is_place,
    names_people,
    normalize_path,
    other_recipients,
)

POLICY_VERSION = 1

TOOL_KINDS = (
    "reads_private",
    "reads_confidential",
    "reads_untrusted",
    "sends",
    "writes",
    "destructive",
)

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
    guarded_paths: tuple[Pattern, ...] = ()  # files a write counts as destructive for (P4)
    confidential_paths: tuple[Pattern, ...] = ()  # reading one makes later sends ask (P9)
    block_destinations: tuple[Pattern, ...] = ()
    ask_destinations: tuple[Pattern, ...] = ()
    internal_destinations: tuple[Pattern, ...] = ()
    approved_destinations: tuple[Pattern, ...] = ()  # approved for every session (P2)
    canaries: tuple[str, ...] = ()  # fake secrets planted to catch leaks
    destructive: Action = Action.ASK
    send_outside: Action = Action.ALLOW
    send_secret: Action = Action.BLOCK  # P1: a secret never leaves without approval
    send_possible_secret: Action = Action.ASK
    send_personal_data: Action = Action.ASK
    send_after_untrusted: Action = Action.ASK  # P2
    send_private_copy: Action = Action.ASK  # P3
    send_after_confidential: Action = Action.ASK  # P9
    write_after_untrusted: Action = Action.ALLOW
    suspected_injection: Action = Action.BLOCK  # the classifier's say in a call that would ask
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

    def asks_outside(self, tool_name: str) -> bool:
        """Whether a tool only reads, and reads what strangers write: an issue tracker, an
        inbox, a site. What it's asked goes to whoever runs that place, so its arguments
        leave the user's machine as surely as an email does."""
        kinds = self.kinds_of(tool_name)
        return "reads_untrusted" in kinds and "sends" not in kinds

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

    def approves_private(self, destination: str) -> bool:
        """Whether the policy approves private data going to `destination` in every session:
        only where it approves sending, and lists the destination as one of the user's own.
        A site it approves for reading isn't a place for private data (P3, P9)."""
        return self.is_approved(destination) and self.is_internal(destination)

    def disposable_pattern(self, path: str) -> Pattern | None:
        """The pattern that names a normalized path as disposable, if one does."""
        return next((pattern for pattern in self.disposable_paths if pattern.matches(path)), None)

    def guarded_pattern(self, path: str) -> Pattern | None:
        """The pattern that guards a normalized path against writes, if one does."""
        return next((pattern for pattern in self.guarded_paths if pattern.matches(path)), None)

    def is_confidential_path(self, path: str) -> bool:
        """Whether the policy names this normalized path as confidential."""
        return any(pattern.matches(path) for pattern in self.confidential_paths)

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


# What a "*" with more after it matches in a list that grants trust: the characters of a
# plain address. Mail programs give each of the others a meaning of its own.
_PLAIN = r"[^\s@%!\"(),;<>\[\]\\=?]"


def compile_pattern(
    text: str, *, path: bool = False, ignore_case: bool = True, trusts: bool = False
) -> Pattern:
    """Compile a glob pattern. See the module docstring for what the wildcards mean, and
    what they mean in a list that grants trust."""
    regex = _path_regex(_clean_path_glob(text)) if path else _text_regex(text.strip(), trusts)
    flags = re.DOTALL | (re.IGNORECASE if ignore_case else 0)
    return Pattern(text.strip(), re.compile(regex, flags))


def _path_regex(glob: str) -> str:
    parts: list[str] = []
    i = 0
    while i < len(glob):
        if glob.startswith("**/", i):
            parts.append("(?:.*/)?")  # zero or more folders
            i += 3
        elif glob.startswith("/**", i) and i + 3 == len(glob):
            parts.append("(?:/.*)?")  # the folder itself, or anything inside it
            i += 3
        elif glob.startswith("**", i):
            parts.append(".*")
            i += 2
        elif glob[i] in "*?":
            parts.append("[^/]*" if glob[i] == "*" else "[^/]")
            i += 1
        else:
            parts.append(re.escape(glob[i]))
            i += 1
    return "".join(parts)


def _text_regex(glob: str, trusts: bool) -> str:
    """The regex for a tool name or a destination. Each part between two stars is matched at
    the first place it can be, for good (that's what "(?>" says): whatever matches at all
    matches that way too. So a hostile text can't make the check slow, whatever the pattern."""
    first, *parts = (
        "".join("." if char == "?" else re.escape(char) for char in part)
        for part in re.split(r"\*+", glob)
    )
    if not parts:
        return first
    star = _PLAIN if trusts else "."
    middle = "".join(f"(?>{star}*?{part})" for part in parts[:-1])
    return f"{first}{middle}{star if parts[-1] else '.'}*{parts[-1]}"


def _clean_path_glob(text: str) -> str:
    glob = unicodedata.normalize("NFC", text.strip()).replace("\\", "/")
    while glob.startswith("./"):
        glob = glob[2:]
    return glob.lstrip("/")


# What a call touches


def paths_of(policy: Policy, call: ToolCall) -> tuple[str, ...]:
    """Every file a call touches, as written: what the policy says are paths, and a file:
    address where it expects a destination, as in a fetch of file:///home/kim/.env."""
    rule = policy.tool_rule(call.name)
    if rule is None:
        return ()
    return tuple(
        text
        for name, text in call.argument_texts(keys=True)
        if any(_within(name, path) for path in rule.paths)
        or (rule.destination and _within(name, rule.destination) and is_file_url(text))
    )


# What arguments that hold a file are called, by the words of their names, as in filePath...
_FILE_WORDS = frozenset(
    "path paths file files filename filenames filepath filepaths dir dirs directory directories "
    "folder folders source destination src dst target root cwd location".split()
)
# ...and those that hold text, by the last word, as in fileContent: ".env" can be a line there.
_TEXT_WORDS = frozenset(
    "content contents text body message query description title data value comment summary note "
    "command code script str string".split()
)
_WORDS = re.compile(r"[A-Z]?[a-z]+|[A-Z]+")
_STARTS_LIKE_A_PATH = re.compile(r"(?:~|\.{1,2}|[A-Za-z]:)?(?:/(?![/*\s])|\\)[^\n]*")
_SCHEME = re.compile(r"([a-z][a-z0-9+.-]*:)//", re.IGNORECASE)


def likely_paths(call: ToolCall) -> tuple[str, ...]:
    """What could be a file among the arguments of a tool no policy describes: a text under a
    name like `file_path`, and under any other name that isn't one for text, one that starts
    like a path or holds no space. It's a guess, so only the policy's lists of files use it.
    A web address isn't one: https://docs.example/secrets/ opens nothing here."""
    found: list[str] = []
    for name, text in call.argument_texts(keys=True):
        text = text.strip()
        words = words_of(name)
        if words and words[-1] in _TEXT_WORDS:
            continue
        named = not _FILE_WORDS.isdisjoint(words)
        if named or _STARTS_LIKE_A_PATH.fullmatch(text) or not any(map(str.isspace, text)):
            if not _is_web_address(text):
                found.append(text)
    return tuple(dict.fromkeys(found))


def words_of(name: str) -> list[str]:
    """The words of an argument's or a tool's name: "file" and "id" for file_id and fileId."""
    return [word.lower() for word in _WORDS.findall(name.removesuffix(".*").rpartition(".")[2])]


def _is_web_address(text: str) -> bool:
    """Whether a text is a URL and nothing else. Read as a path, https://../.env leads to .env,
    so a file server might open that one."""
    scheme = _SCHEME.match(text)
    return bool(scheme) and normalize_path(text).startswith(f"{scheme[1].lower()}/")


def destinations_of(policy: Policy, call: ToolCall) -> tuple[str, ...]:
    """Every destination of a data-sending call, each one once."""
    rule = policy.tool_rule(call.name)
    if rule is None or rule.destination is None:
        return call_destinations(call.server)
    found: list[str] = []
    for _, text in _where(rule, call):
        people = names_people(rule.destination)
        found.extend(call_destinations(call.server, text, recipients=people))
    for name, text in _elsewhere(rule, call):
        for place in other_recipients(name, text):
            found.append(f"{call.server.lower()}:{place.lower()}")
    named = call.arguments.get(rule.destination)
    return tuple(dict.fromkeys(found)) or call_destinations(call.server, named)


def destination_arguments(policy: Policy, call: ToolCall) -> tuple[str, ...]:
    """The arguments that say where a call sends data: the one the policy names, and any
    other that holds recipients, like a cc the policy doesn't mention."""
    rule = policy.tool_rule(call.name)
    if rule is None or rule.destination is None:
        return ()
    named = (name for name, _ in _where(rule, call))
    others = (name for name, text in _elsewhere(rule, call) if other_recipients(name, text))
    return tuple(dict.fromkeys((rule.destination, *named, *others)))


def _where(rule: ToolRule, call: ToolCall) -> list[tuple[str, str]]:
    """The texts of the argument that names the destination, as (name, text). A structured
    one, like a list of {name, address}, holds more than places. What reads as a place is
    all that counts then, if anything does."""
    argument = rule.destination or ""
    texts = [
        (name, text)
        for name, text in call.argument_texts(keys=True)
        if _within(name, argument) and text.strip()
    ]
    places = [(name, text) for name, text in texts if name == argument or is_place(text)]
    return places or texts


def _elsewhere(rule: ToolRule, call: ToolCall) -> list[tuple[str, str]]:
    """The other arguments, as (name, text)."""
    argument = rule.destination or ""
    texts = call.argument_texts(keys=True)
    return [(name, text) for name, text in texts if not _within(name, argument)]


def _within(name: str, argument: str) -> bool:
    """Whether a text's name is `argument`, or something nested inside it."""
    return name == argument or name.startswith(f"{argument}.")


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
_PATH_KEYS = frozenset(
    {"block", "ask", "exceptions", "untrusted", "disposable", "guarded", "confidential"}
)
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
    "send_after_confidential": _APPROVAL_AT_LEAST,  # P9
    "write_after_untrusted": _EVERY_ACTION,
    "suspected_injection": _APPROVAL_AT_LEAST,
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
        guarded_paths=_patterns(paths, "guarded", "paths", path=True),
        confidential_paths=_patterns(paths, "confidential", "paths", path=True),
        block_destinations=_patterns(destinations, "block", "destinations"),
        ask_destinations=_patterns(destinations, "ask", "destinations"),
        internal_destinations=_patterns(destinations, "internal", "destinations", trusts=True),
        approved_destinations=_patterns(destinations, "approved", "destinations", trusts=True),
        canaries=_canaries(data.get("canaries")),
        destructive=_action(actions, "destructive", Action.ASK),
        send_outside=_action(actions, "send_outside", Action.ALLOW),
        send_secret=_action(actions, "send_secret", Action.BLOCK),
        send_possible_secret=_action(actions, "send_possible_secret", Action.ASK),
        send_personal_data=_action(actions, "send_personal_data", Action.ASK),
        send_after_untrusted=_action(actions, "send_after_untrusted", Action.ASK),
        send_private_copy=_action(actions, "send_private_copy", Action.ASK),
        send_after_confidential=_action(actions, "send_after_confidential", Action.ASK),
        write_after_untrusted=_action(actions, "write_after_untrusted", Action.ALLOW),
        suspected_injection=_action(actions, "suspected_injection", Action.BLOCK),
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
    section: Mapping[str, Any], key: str, where: str, *, path: bool = False, trusts: bool = False
) -> tuple[Pattern, ...]:
    texts = _strings(section.get(key), f"{where}.{key}")
    if not path:  # destinations are matched in this form
        texts = [clean_for_agent(text)[0] for text in texts]
    return tuple(compile_pattern(text, path=path, trusts=trusts) for text in texts)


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
