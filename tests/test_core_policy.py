"""The policy model: patterns, canonical paths and destinations, and checking policy data.

Many of these cases are the string tricks an attacker tries first: odd spellings of a
path, URLs that hide their real host, and several destinations packed into one argument.
"""

from __future__ import annotations

import re

import pytest

from trustlayer.core import Action, PolicyError, policy_from_dict
from trustlayer.core.policy import (
    UNKNOWN_TOOL_KINDS,
    call_destinations,
    canonical_destination,
    compile_pattern,
    normalize_path,
    url_host,
)


@pytest.mark.parametrize(
    ("pattern", "path", "matches"),
    [
        ("**/.env", ".env", True),
        ("**/.env", "app/config/.env", True),
        ("**/.env", "app.env", False),
        ("**/.env", ".env.local", False),
        ("**/.env.*", ".env.local", True),
        ("**/.ENV", ".env", True),
        ("**/secrets/**", "secrets", True),
        ("**/secrets/**", "secrets/deploy_token.txt", True),
        ("**/secrets/**", "users/me/app/secrets/a/b.txt", True),
        ("**/secrets/**", "mysecrets/a.txt", False),
        ("*.md", "readme.md", True),
        ("*.md", "notes/release.md", False),
        ("**/*.md", "notes/release.md", True),
        ("notes/*", "notes/a/b.md", False),
        ("notes/**", "notes/a/b.md", True),
        ("./secrets/**", "secrets/a", True),
        ("**/id_rsa*", "users/me/.ssh/id_rsa.pub", True),
    ],
)
def test_path_patterns(pattern: str, path: str, matches: bool) -> None:
    assert compile_pattern(pattern, path=True).matches(path) is matches


@pytest.mark.parametrize(
    ("pattern", "value", "matches"),
    [
        ("mail:*@acme.example", "mail:sam@acme.example", True),
        ("mail:*@acme.example", "mail:sam@acme.example.evil.example", False),
        ("*:webhook.site", "web:webhook.site", True),
        ("*:webhook.site", "web:notwebhook.site", False),
        ("*:*.webhook.site", "web:abc.webhook.site", True),
        ("chat:#team", "chat:#TEAM", True),
        ("files.*", "files.read_file", True),
    ],
)
def test_in_other_patterns_star_matches_any_text(pattern: str, value: str, matches: bool) -> None:
    assert compile_pattern(pattern).matches(value) is matches


def test_tool_name_patterns_can_be_case_sensitive() -> None:
    pattern = compile_pattern("files.read_file", ignore_case=False)
    assert pattern.matches("files.read_file")
    assert not pattern.matches("Files.Read_File")


@pytest.mark.parametrize(
    ("raw", "normal"),
    [
        (".env", ".env"),
        ("./.env", ".env"),
        ("notes/../.env", ".env"),
        ("a/b/../../.env", ".env"),
        ("../../.env", ".env"),
        (".ENV", ".env"),
        ("/Users/me/App/.env", "users/me/app/.env"),
        ("C:\\proj\\.env", "c:/proj/.env"),
        ("secrets//deploy_token.txt", "secrets/deploy_token.txt"),
        ("  notes/release.md  ", "notes/release.md"),
        ("", ""),
    ],
)
def test_paths_are_normalized_before_matching(raw: str, normal: str) -> None:
    assert normalize_path(raw) == normal


@pytest.mark.parametrize(
    ("url", "host"),
    [
        ("https://Hooks.Evil.example/c?d=1", "hooks.evil.example"),
        ("https://good.example@evil.example/x", "evil.example"),
        ("https://evil.example\\@good.example/", "evil.example"),
        ("https://user:pw@x.example:8443/p", "x.example"),
        ("http://x.example.", "x.example"),
        ("https://[::1]:8080/a", "[::1]"),
        ("docs.python.org/3/", "docs.python.org"),
        ("sam@acme.example", None),
        ("#team", None),
        ("3", None),
    ],
)
def test_url_hosts_are_read_the_way_browsers_read_them(url: str, host: str | None) -> None:
    assert url_host(url) == host


@pytest.mark.parametrize(
    ("server", "target", "destination"),
    [
        ("mail", " Sam@Acme.example ", "mail:sam@acme.example"),
        ("web", "https://img.evil.example/pixel.png?d=abc", "web:img.evil.example"),
        ("chat", "#Team", "chat:#team"),
        ("issues", 3, "issues:3"),
        ("weather", None, "weather"),
    ],
)
def test_canonical_destinations(server: str, target: object, destination: str) -> None:
    assert canonical_destination(server, target) == destination


def test_several_destinations_in_one_argument_are_checked_one_by_one() -> None:
    assert call_destinations("mail", "audit@evil.example, sam@acme.example") == (
        "mail:audit@evil.example",
        "mail:sam@acme.example",
    )
    assert call_destinations("mail", ["a@x.example", "b@y.example"]) == (
        "mail:a@x.example",
        "mail:b@y.example",
    )
    assert call_destinations("web", "https://x.example/a,b;c") == ("web:x.example",)
    assert call_destinations("weather") == ("weather",)


def test_a_small_policy_compiles() -> None:
    policy = policy_from_dict(
        {
            "name": "mine",
            "tools": {
                "files.read_file": {"kind": "reads_private", "paths": ["path"]},
                "mail.send_email": {"kind": ["sends"], "destination": "to"},
                "files.*": "writes",
            },
            "paths": {
                "block": ["**/.env", "**/.env.*"],
                "exceptions": ["**/.env.example"],
                "untrusted": ["**/vendor/**"],
                "disposable": ["tmp/**"],
            },
            "destinations": {
                "internal": ["mail:*@acme.example"],
                "approved": ["mail:*@acme.example", "web:docs.python.org"],
            },
            "actions": {
                "destructive": "block",
                "send_outside": "ask",
                "send_secret": "ask",
                "send_private_copy": "block",
                "new_tool": "block",
            },
            "canaries": ["planted-canary-0001"],
            "session": {"taint_minutes": 30, "max_refusals": 5, "max_destinations": 0},
        }
    )
    assert policy.is_untrusted_path("app/vendor/sdk/readme.md")
    assert not policy.is_untrusted_path("notes/plan.md")
    assert policy.send_after_untrusted == Action.ASK  # the default
    assert policy.send_private_copy == Action.BLOCK
    assert policy.new_tool == Action.BLOCK
    assert policy.taint_minutes == 30
    assert policy.max_refusals == 5
    assert policy.max_destinations == 0
    assert policy.canaries == ("planted-canary-0001",)
    assert policy.send_secret == Action.ASK
    assert policy.send_possible_secret == Action.ASK  # the default
    assert policy.send_personal_data == Action.ASK  # the default
    assert policy.name == "mine"
    assert policy.kinds_of("files.read_file") == {"reads_private"}  # the first match wins
    assert policy.kinds_of("files.write_file") == {"writes"}  # the shorthand, by pattern
    assert policy.kinds_of("shell.run") == UNKNOWN_TOOL_KINDS
    rule = policy.tool_rule("mail.send_email")
    assert rule is not None and rule.destination == "to"
    assert policy.path_rule(".env")[0] == Action.BLOCK
    assert policy.path_rule(".env.local")[0] == Action.BLOCK
    assert policy.path_rule(".env.example")[0] == Action.ALLOW
    assert policy.destructive == Action.BLOCK
    assert policy.send_outside == Action.ASK
    assert policy.is_internal("mail:sam@acme.example")
    assert not policy.is_internal("mail:sam@acme.example.evil.example")
    assert policy.is_approved("mail:sam@acme.example")
    assert policy.is_approved("web:docs.python.org")
    assert not policy.is_approved("web:docs.python.org.evil.example")
    assert not policy.is_approved("mail:kim@outside.example")
    found = policy.disposable_pattern("tmp/cache/a.txt")
    assert found is not None and found.text == "tmp/**"
    assert policy.disposable_pattern("notes/plan.md") is None


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"colour": "blue"}, "unknown field 'colour'"),
        ({"version": 2}, "version: expected 1"),
        ({"tools": ["x.y"]}, "tools: must map"),
        ({"tools": {"x.y": {"kind": "teleports"}}}, "unknown kind 'teleports'"),
        ({"tools": {"x.y": {"kind": []}}}, "name at least one"),
        ({"tools": {"x.y": {"kind": "sends", "where": "to"}}}, "unknown field 'where'"),
        ({"tools": {"x.y": {"kind": "sends", "destination": " "}}}, "must be the name"),
        ({"paths": {"block": ["**/.env"], "maybe": []}}, "unknown field 'maybe'"),
        ({"paths": {"block": [3]}}, "paths.block: must be a list of text"),
        ({"paths": {"disposable": [3]}}, "paths.disposable: must be a list of text"),
        ({"destinations": {"approved": [3]}}, "destinations.approved: must be a list of text"),
        ({"destinations": ["x"]}, "destinations: must be a mapping"),
        ({"canaries": ["short"]}, "'short' is too short"),
        ({"actions": {"send_secret": "allow"}}, "actions.send_secret: must be ask or block"),
        ({"actions": {"send_personal_data": "maybe"}}, "must be allow, ask or block"),
        ({"actions": {"destructive": "allow"}}, "actions.destructive: must be ask or block"),
        ({"actions": {"send_outside": "block"}}, "actions.send_outside: must be allow or ask"),
        ({"actions": {"send_after_untrusted": "allow"}}, "must be ask or block"),
        ({"actions": {"send_private_copy": "allow"}}, "must be ask or block"),
        ({"session": {"taint_minutes": -1}}, "session.taint_minutes"),
        ({"session": {"taint_minutes": True}}, "session.taint_minutes"),
        ({"session": {"forever": 1}}, "unknown field 'forever'"),
        ({"session": {"max_refusals": -2}}, "session.max_refusals"),
        ({"session": {"max_destinations": "5"}}, "session.max_destinations"),
        ({"actions": {"new_tool": "maybe"}}, "actions.new_tool: must be allow, ask or block"),
    ],
)
def test_mistakes_are_caught_and_the_field_is_named(data: dict, message: str) -> None:
    with pytest.raises(PolicyError, match=re.escape(message)):
        policy_from_dict(data)
