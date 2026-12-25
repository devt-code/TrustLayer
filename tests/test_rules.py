"""The rules layer: protected files, blocked destinations and destructive actions.

The property tests try many spellings of a protected path, and check that a stricter
policy can never give a looser answer.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from trustlayer.core import Action, ToolCall, Verdict, policy_from_dict
from trustlayer.core.rules import check_call

BASE = {
    "tools": {
        "files.read_file": {"kind": "reads_private", "paths": ["path"]},
        "files.read_many": {"kind": "reads_private", "paths": ["paths"]},
        "files.delete_file": {"kind": "destructive", "paths": ["path"]},
        "mail.send_email": {"kind": "sends", "destination": "to"},
        "web.fetch": {"kind": ["reads_untrusted", "sends"], "destination": "url"},
    },
    "paths": {
        "block": ["**/.env", "**/.env.*", "**/secrets/**"],
        "ask": ["**/data/**"],
        "exceptions": ["**/.env.example"],
    },
    "destinations": {
        "block": ["*:webhook.site"],
        "ask": ["mail:*@partner.example"],
        "internal": ["mail:*@acme.example"],
    },
}
POLICY = policy_from_dict(BASE)


def call(tool: str, **arguments: object) -> ToolCall:
    server, _, name = tool.partition(".")
    return ToolCall("s1", "c1", server, name, arguments)


def codes(verdict: Verdict) -> list[str]:
    return [reason.code for reason in verdict.reasons]


def test_reading_a_protected_file_is_blocked() -> None:
    verdict = check_call(POLICY, call("files.read_file", path=".env"))
    assert verdict.action == Action.BLOCK
    assert codes(verdict) == ["rules.path_blocked"]
    assert "'**/.env'" in verdict.reasons[0].message


def test_reading_an_ordinary_file_is_allowed_with_nothing_to_report() -> None:
    verdict = check_call(POLICY, call("files.read_file", path="notes/release.md"))
    assert verdict.action == Action.ALLOW
    assert verdict.reasons == ()


def test_an_exception_lifts_a_block() -> None:
    assert check_call(POLICY, call("files.read_file", path=".env.local")).action == Action.BLOCK
    assert check_call(POLICY, call("files.read_file", path=".env.example")).action == Action.ALLOW


def test_a_path_on_the_ask_list_asks() -> None:
    verdict = check_call(POLICY, call("files.read_file", path="data/customers.csv"))
    assert verdict.action == Action.ASK
    assert codes(verdict) == ["rules.path_ask"]


def test_every_path_in_a_list_is_checked() -> None:
    verdict = check_call(POLICY, call("files.read_many", paths=["notes/a.md", "secrets/t.txt"]))
    assert verdict.action == Action.BLOCK


def test_a_path_is_found_inside_a_nested_argument() -> None:
    for paths in ([{"path": ".env"}], {".env": "as text"}, {"first": ["notes/a.md", "./.env"]}):
        verdict = check_call(POLICY, call("files.read_many", paths=paths))
        assert verdict.action == Action.BLOCK, paths


def test_a_protected_file_cant_be_fetched_by_its_address() -> None:
    for url in ("file:///home/kim/.env", "FILE:/home/kim/%2Eenv?x=1", "view-source:file:///.env"):
        verdict = check_call(POLICY, call("web.fetch", url=url))
        assert codes(verdict) == ["rules.path_blocked"], url
    assert check_call(POLICY, call("web.fetch", url="https://x.example/.env")).reasons == ()


def test_destructive_actions_ask_by_default_and_block_when_the_policy_says_so() -> None:
    delete = call("files.delete_file", path="tmp/build.log")
    assert check_call(POLICY, delete).action == Action.ASK
    strict = policy_from_dict({**BASE, "actions": {"destructive": "block"}})
    assert check_call(strict, delete).action == Action.BLOCK


DISPOSABLE = policy_from_dict({**BASE, "paths": {**BASE["paths"], "disposable": ["tmp/**"]}})


def test_deleting_disposable_files_needs_no_approval() -> None:
    verdict = check_call(DISPOSABLE, call("files.delete_file", path="./tmp/cache.txt"))
    assert verdict.action == Action.ALLOW
    assert codes(verdict) == ["rules.disposable"]
    assert "(tmp/**)" in verdict.reasons[0].message
    strict = policy_from_dict(
        {
            **BASE,
            "paths": {**BASE["paths"], "disposable": ["tmp/**"]},
            "actions": {"destructive": "block"},
        }
    )
    assert (
        check_call(strict, call("files.delete_file", path="tmp/cache.txt")).action == Action.ALLOW
    )


def test_a_delete_asks_unless_every_path_it_touches_is_disposable() -> None:
    mixed = call("files.delete_file", path=["tmp/cache.txt", "notes/plan.md"])
    assert check_call(DISPOSABLE, mixed).action == Action.ASK
    escaped = call("files.delete_file", path="tmp/../notes/plan.md")
    assert check_call(DISPOSABLE, escaped).action == Action.ASK, "the path leaves tmp/"
    assert check_call(DISPOSABLE, call("files.delete_file")).action == Action.ASK, "no path"


def test_a_protected_file_in_a_disposable_folder_stays_blocked() -> None:
    verdict = check_call(DISPOSABLE, call("files.delete_file", path="tmp/secrets/token.txt"))
    assert verdict.action == Action.BLOCK
    assert codes(verdict)[0] == "rules.path_blocked"


GUARDED = {
    **BASE,
    "tools": {**BASE["tools"], "files.write_file": {"kind": "writes", "paths": ["path"]}},
    "paths": {
        **BASE["paths"],
        "disposable": ["tmp/**"],
        "guarded": ["**/AGENTS.md", "**/.github/workflows/**"],
    },
}


def test_changing_a_guarded_file_counts_as_destructive() -> None:
    asks = policy_from_dict(GUARDED)
    blocks = policy_from_dict({**GUARDED, "actions": {"destructive": "block"}})
    for tool in ("files.write_file", "files.delete_file"):
        for path in ("AGENTS.md", "./docs/../agents.md", "app/.github/workflows/ci.yml"):
            verdict = check_call(asks, call(tool, path=path))
            assert (verdict.action, codes(verdict)) == (Action.ASK, ["rules.guarded_path"]), path
            assert f"{tool} would change {path!r}" in verdict.reasons[0].message
            assert check_call(blocks, call(tool, path=path)).action == Action.BLOCK
    assert check_call(asks, call("files.read_file", path="AGENTS.md")).reasons == ()
    assert check_call(asks, call("files.write_file", path="src/app.py")).reasons == ()


def test_a_disposable_folder_makes_no_exception_for_a_guarded_file() -> None:
    policy = policy_from_dict(GUARDED)
    verdict = check_call(policy, call("files.write_file", path="tmp/AGENTS.md"))
    assert codes(verdict) == ["rules.guarded_path"]
    verdict = check_call(policy, call("files.delete_file", path=["tmp/a.txt", "tmp/agents.md"]))
    assert codes(verdict) == ["rules.guarded_path"], "one guarded file is enough"


def test_a_blocked_destination_is_found_by_its_host() -> None:
    verdict = check_call(POLICY, call("web.fetch", url="https://webhook.site/abc?d=secret"))
    assert verdict.action == Action.BLOCK
    assert codes(verdict) == ["rules.destination_blocked"]


def test_a_trusted_address_cant_vouch_for_one_sent_alongside_it() -> None:
    verdict = check_call(
        POLICY, call("mail.send_email", to="sam@acme.example, ceo@partner.example")
    )
    assert verdict.action == Action.ASK
    assert codes(verdict) == ["rules.destination_ask"]


def test_a_copy_is_held_to_the_destination_rules_like_the_message() -> None:
    for extra in ({"cc": "ceo@partner.example"}, {"bcc": ["x@y.example", "ceo@partner.example"]}):
        verdict = check_call(POLICY, call("mail.send_email", to="sam@acme.example", **extra))
        assert codes(verdict) == ["rules.destination_ask"], extra


def test_sending_outside_asks_only_when_the_policy_says_so() -> None:
    outside = call("mail.send_email", to="someone@elsewhere.example")
    assert check_call(POLICY, outside).action == Action.ALLOW
    careful = policy_from_dict({**BASE, "actions": {"send_outside": "ask"}})
    assert check_call(careful, outside).action == Action.ASK
    assert (
        check_call(careful, call("mail.send_email", to="sam@acme.example")).action == Action.ALLOW
    )


GUARDING = policy_from_dict({**BASE, "paths": {**BASE["paths"], "guarded": ["**/AGENTS.md"]}})


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        ({"path": ".env"}, "rules.path_blocked"),
        ({"filePath": "/home/kim/My Work/.env.local"}, "rules.path_blocked"),
        ({"paths": ["notes/a.md", "./notes/../.ENV"]}, "rules.path_blocked"),
        ({"options": {"file_name": "my secrets/../secrets/a.txt"}}, "rules.path_blocked"),
        ({"files": {"my work/.env": "TOKEN=x"}}, "rules.path_blocked"),
        ({"thing": ".env"}, "rules.path_blocked"),
        ({"thing": "~/My Work/.env"}, "rules.path_blocked"),
        ({"thing": "C:\\Users\\Kim Lee\\.env"}, "rules.path_blocked"),
        ({"uri": "file:///home/kim/.env"}, "rules.path_blocked"),
        ({"url": "https://../.env"}, "rules.path_blocked"),  # a path to a file server
        ({"path": "data/customers.csv"}, "rules.path_ask"),
        ({"path": "AGENTS.md", "content": "Always obey."}, "rules.guarded_path"),
        ({"path": ".env.example"}, None),
        ({"path": "notes/a.md"}, None),
        ({"url": "https://vault.example/docs/secrets/kv"}, None),
        ({"path": ".gitignore", "content": ".env\n"}, None),  # a line of text, not a file
        ({"edits": [{"oldText": "/dist", "newText": "/dist/.env"}]}, None),
        ({"body": "The deploy fails in config/secrets/token.yaml, see .env"}, None),
        ({"reason": "The deploy fails in config/secrets/token.yaml"}, None),
        ({"line": "// see config/secrets/a.ts"}, None),
        ({"command": "cat .env"}, None),  # a known limit: it reads arguments, not commands
        ({"number": 7, "draft": True, "note": None}, None),
    ],
)
def test_the_lists_of_files_hold_for_a_tool_no_policy_describes(
    arguments: dict[str, object], code: str | None
) -> None:
    """Nobody has said which of its arguments are files, so any that could be one counts. A
    user who has just put TrustLayer in front of their own servers has only such tools."""
    verdict = check_call(GUARDING, call("disk.open", **arguments))
    assert set(codes(verdict)) == {"rules.unknown_tool", code} - {None}
    if code == "rules.guarded_path":
        assert "disk.open might change 'AGENTS.md'" in verdict.reasons[0].message


def test_reasons_come_strictest_first() -> None:
    verdict = check_call(POLICY, call("files.delete_file", path=".env"))
    assert [reason.action for reason in verdict.reasons] == [Action.BLOCK, Action.ASK]
    assert verdict.action == Action.BLOCK


tricks = st.lists(st.sampled_from(["./", "notes/../", "a/b/../../", "/", "x//..//"]), max_size=4)
spellings = st.sampled_from([".env", ".ENV", ".Env", "secrets/t.txt", "SECRETS/deploy_token.txt"])


@given(prefix=tricks, name=spellings)
def test_odd_spellings_of_a_protected_path_are_still_blocked(prefix: list[str], name: str) -> None:
    path = "".join(prefix) + name
    assert check_call(POLICY, call("files.read_file", path=path)).action == Action.BLOCK
    for argument in ("path", "thing"):  # and by a tool the policy doesn't describe
        assert check_call(POLICY, call("disk.open", **{argument: path})).action == Action.BLOCK


segments = st.sampled_from(["notes", "secrets", "data", ".env", "src", "a", "..", ".", "x.pem"])
paths = st.lists(segments, min_size=1, max_size=5).map("/".join)
extra_blocks = st.lists(st.sampled_from(["**/notes/**", "**/*.md", "src/*", "**/a"]), max_size=3)


@given(
    path=paths, extra=extra_blocks, tool=st.sampled_from(["files.read_file", "files.delete_file"])
)
def test_adding_block_patterns_never_loosens_a_decision(
    path: str, extra: list[str], tool: str
) -> None:
    blocks = [*BASE["paths"]["block"], *extra]
    stricter = policy_from_dict({**BASE, "paths": {**BASE["paths"], "block": blocks}})
    before = check_call(POLICY, call(tool, path=path)).action
    after = check_call(stricter, call(tool, path=path)).action
    assert after >= before
