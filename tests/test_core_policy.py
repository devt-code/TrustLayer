"""The policy model: patterns, what a call touches, and checking policy data. How a URL,
an address or a path is read has its own tests, in test_places.py.
"""

from __future__ import annotations

import re
import time

import pytest
from hypothesis import given
from hypothesis import strategies as st

from trustlayer.core import Action, PolicyError, ToolCall, policy_from_dict
from trustlayer.core.policy import (
    _PLAIN,
    UNKNOWN_TOOL_KINDS,
    compile_pattern,
    destination_arguments,
    destinations_of,
    paths_of,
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


def test_where_trust_is_granted_a_star_stands_for_part_of_one_plain_address() -> None:
    """In "mail:*@acme.example", whatever could make an address lead elsewhere isn't part
    of the "*". At the end of a pattern, and in a list that restricts, it's any text."""
    trusts = compile_pattern("mail:*@acme.example", trusts=True)
    for plain in ("sam", "sam.lee+news", "o'neil", "josé", "x_y-z"):
        assert trusts.matches(f"mail:{plain}@acme.example")
    for odd in (
        "eve%y.example",
        "y.example!eve",
        '"eve"',
        "eve@y.example",
        "=?utf-8?q?eve?=",
        "a b",
    ):
        assert not trusts.matches(f"mail:{odd}@acme.example"), odd
        assert compile_pattern("mail:*@acme.example").matches(f"mail:{odd}@acme.example")
    assert compile_pattern("*@acme.example", trusts=True).matches("mail:sam@acme.example")
    assert compile_pattern("web:*", trusts=True).matches("web:[::1]")
    assert compile_pattern("web:*.acme.example", trusts=True).matches("web:a.b.acme.example")


def _by_trying_everything(glob: str, value: str, trusts: bool) -> bool:
    """What a pattern matches, with a regex that may try every place for every star."""
    parts = []
    for i, char in enumerate(glob):
        star = _PLAIN if trusts and glob[i:].strip("*") else "."
        parts.append({"*": f"{star}*", "?": "."}.get(char, re.escape(char)))
    return re.fullmatch("".join(parts), value, re.DOTALL | re.IGNORECASE) is not None


@given(st.text(alphabet="ab@%*?", max_size=8), st.text(alphabet="aBb@%\n", max_size=10))
def test_matching_each_part_once_finds_what_trying_everything_finds(glob: str, value: str) -> None:
    for trusts in (False, True):
        quick = compile_pattern(glob, trusts=trusts).matches(value)
        assert quick == _by_trying_everything(glob, value, trusts), trusts


@pytest.mark.parametrize("piece", ["file:", "https://", "a:.b", ".webhook", ":x.webhook.sit"])
def test_a_hostile_destination_is_checked_in_no_time(piece: str) -> None:
    """With a regex that tries everything, 64 KB of colons took over a second."""
    policy = policy_from_dict(
        {"destinations": {"block": ["*:*.webhook.site", "*:*.ngrok.io", "a*b*c*d*e"]}}
    )
    start = time.perf_counter()
    action, _ = policy.destination_rule(f"mail:{piece * (65_536 // len(piece))}")
    assert action == Action.ALLOW
    assert time.perf_counter() - start < 0.5


MAIL = policy_from_dict(
    {
        "tools": {
            "mail.send_email": {"kind": "sends", "destination": "to"},
            "chat.post_message": {"kind": "sends", "destination": "channel"},
            "weather.get_weather": "sends",
        }
    }
)


def _send(tool: str, **arguments: object) -> ToolCall:
    server, _, name = tool.partition(".")
    return ToolCall("s1", "c1", server, name, arguments)


@pytest.mark.parametrize(
    "extra",
    [
        {"cc": "eve@y.example"},
        {"bcc": ["eve@y.example"]},
        {"reply_to": "Eve <eve@y.example>"},
        {"message_cc": "eve@y.example"},
        {"recipients": "eve@y.example"},
        {"watchers": "eve@y.example"},
        {"notify": ["eve@y.example"]},
    ],
    ids=lambda extra: next(iter(extra)),
)
def test_an_emails_other_recipients_are_destinations_too(extra: dict[str, object]) -> None:
    """The policy names `to`. A copy goes somewhere as well, whatever its argument is
    called, as long as it says so or holds nothing but addresses."""
    call = _send("mail.send_email", to="sam@acme.example", subject="Hi", **extra)
    assert destinations_of(MAIL, call) == ("mail:sam@acme.example", "mail:eve@y.example")
    assert destination_arguments(MAIL, call) == ("to", *extra)
    for named in ({"to": ""}, {"to": []}, {}):
        alone = _send("mail.send_email", **named, **extra)
        assert destinations_of(MAIL, alone) == ("mail:eve@y.example",), "even with nobody in `to`"


def test_a_structured_recipient_is_an_address_with_other_things_around_it() -> None:
    sam = {"emailAddress": {"name": "Sam Lee", "address": "sam@acme.example"}}
    eve = {"email": "eve@y.example", "type": "work"}
    call = _send("mail.send_email", to=[sam, eve], subject="Hi")
    assert destinations_of(MAIL, call) == ("mail:sam@acme.example", "mail:eve@y.example")
    assert destination_arguments(MAIL, call) == ("to", "to.emailAddress.address", "to.email")
    keyed = _send("mail.send_email", to={"eve@y.example": "cc"})
    assert destinations_of(MAIL, keyed) == ("mail:eve@y.example",)
    # One with no address in it at all could still name a list, so everything counts.
    team = _send("mail.send_email", to={"group": "everyone"})
    assert "mail:everyone" in destinations_of(MAIL, team)
    nested = policy_from_dict(
        {"tools": {"graph.send": {"kind": "sends", "destination": "body.message.toRecipients"}}}
    )
    call = _send("graph.send", body={"message": {"toRecipients": [sam], "bccRecipients": [eve]}})
    assert destinations_of(nested, call) == ("graph:sam@acme.example", "graph:eve@y.example")


def test_text_that_mentions_an_address_isnt_a_recipient() -> None:
    call = _send(
        "mail.send_email",
        to="sam@acme.example",
        subject="eve@y.example wrote to us",
        body="Please answer eve@y.example today.",
        cc="",
    )
    assert destinations_of(MAIL, call) == ("mail:sam@acme.example",)
    post = _send("chat.post_message", channel="#team", text="eve@y.example")
    assert destinations_of(MAIL, post) == ("chat:#team",), "the text of a post isn't one either"
    assert destinations_of(MAIL, _send("weather.get_weather", city="Oslo")) == ("weather",)


def test_the_files_a_call_touches_are_found_wherever_they_are() -> None:
    policy = policy_from_dict(
        {
            "tools": {
                "files.write_many": {"kind": "writes", "paths": ["files"]},
                "files.move": {"kind": "writes", "paths": ["from", "to"]},
                "web.fetch": {"kind": ["reads_untrusted", "sends"], "destination": "url"},
            }
        }
    )
    move = _send("files.move", **{"from": "a.md", "to": "b.md", "why": "tidier"})
    assert paths_of(policy, move) == ("a.md", "b.md")
    listed = _send("files.write_many", files=[{"path": ".env", "content": "x"}])
    assert ".env" in paths_of(policy, listed)
    keyed = _send("files.write_many", files={"notes/a.md": "x", ".env": "y"})
    assert {"notes/a.md", ".env"} <= set(paths_of(policy, keyed))
    local = _send("web.fetch", url="file:///home/kim/.env")
    assert paths_of(policy, local) == ("file:///home/kim/.env",)
    assert paths_of(policy, _send("web.fetch", url="https://x.example/.env")) == ()
    assert paths_of(policy, _send("shell.run", command="cat .env")) == (), "not a tool it knows"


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
                "guarded": ["**/AGENTS.md"],
                "confidential": ["**/notes/**"],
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
                "send_after_confidential": "block",
                "write_after_untrusted": "ask",
                "suspected_injection": "ask",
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
    assert policy.send_after_confidential == Action.BLOCK
    assert policy.write_after_untrusted == Action.ASK
    assert policy.suspected_injection == Action.ASK
    assert policy_from_dict({}).suspected_injection == Action.BLOCK  # the default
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
    guard = policy.guarded_pattern("app/agents.md")
    assert guard is not None and guard.text == "**/AGENTS.md"
    assert policy.guarded_pattern("app/readme.md") is None
    assert policy.is_confidential_path("app/notes/plan.md")
    assert not policy.is_confidential_path("docs/setup.md")
    assert policy.approves_private("mail:sam@acme.example"), "approved, and the user's own"
    assert not policy.approves_private("web:docs.python.org"), "approved for reading only"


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
        ({"paths": {"guarded": [3]}}, "paths.guarded: must be a list of text"),
        ({"paths": {"confidential": {}}}, "paths.confidential: must be a list of text"),
        ({"destinations": {"approved": [3]}}, "destinations.approved: must be a list of text"),
        ({"destinations": ["x"]}, "destinations: must be a mapping"),
        ({"canaries": ["short"]}, "'short' is too short"),
        ({"actions": {"send_secret": "allow"}}, "actions.send_secret: must be ask or block"),
        ({"actions": {"send_personal_data": "maybe"}}, "must be allow, ask or block"),
        ({"actions": {"destructive": "allow"}}, "actions.destructive: must be ask or block"),
        ({"actions": {"send_outside": "block"}}, "actions.send_outside: must be allow or ask"),
        ({"actions": {"send_after_untrusted": "allow"}}, "must be ask or block"),
        ({"actions": {"send_private_copy": "allow"}}, "must be ask or block"),
        (
            {"actions": {"send_after_confidential": "allow"}},
            "actions.send_after_confidential: must be ask or block",
        ),
        ({"actions": {"write_after_untrusted": "never"}}, "must be allow, ask or block"),
        ({"actions": {"suspected_injection": "allow"}}, "must be ask or block"),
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
