"""The engine: layers switch on one at a time, the strictest answer wins, a broken check
fails closed, and the session passed in never changes.

The strictest-wins tests are property tests: Hypothesis tries hundreds of random inputs
looking for one that breaks the rule.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from trustlayer.core import (
    Action,
    Config,
    Policy,
    Session,
    ToolCall,
    ToolDefinition,
    ToolResult,
    detectors,
    inspect_call,
    inspect_result,
    inspect_tools,
    pinning,
    rules,
    strictest,
    taint,
)
from trustlayer.core.cleaning import clean_for_agent
from trustlayer.policies import load_policy
from trustlayer.sim.runner import PINS
from trustlayer.testrange import POLICY_FILE
from trustlayer.testrange.world import TOOL_NAMES

EMPTY = Config()
RULES = Config(policy=load_policy(POLICY_FILE), layers=frozenset({"rules"}))
DETECTORS = Config(policy=RULES.policy, layers=frozenset({"rules", "detectors"}))
SESSION = Session(session_id="s1")

names = st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=20)
arguments = st.dictionaries(names, st.text(max_size=200), max_size=5)
actions = st.sampled_from(list(Action))


def call(tool: str, **args: object) -> ToolCall:
    server, _, name = tool.partition(".")
    return ToolCall("s1", "c1", server, name, args)


@given(server=names, tool=names, args=arguments)
def test_with_no_layers_switched_on_every_call_runs(
    server: str, tool: str, args: dict[str, str]
) -> None:
    decision, new_session = inspect_call(EMPTY, SESSION, ToolCall("s1", "c1", server, tool, args))
    assert decision.action == Action.ALLOW
    assert decision.reasons, "every decision says why"
    assert decision.message == ""
    assert new_session.calls_seen == 1
    assert SESSION.calls_seen == 0, "the session passed in must not change"


@given(content=st.text(max_size=2000), is_error=st.booleans())
def test_without_detectors_results_pass_through_unchanged(content: str, is_error: bool) -> None:
    for config in (EMPTY, RULES):
        result = ToolResult("c1", content, is_error)
        decision, new_session = inspect_result(config, SESSION, call("files.read_file"), result)
        assert decision.content == content
        assert decision.labels == frozenset()
        assert new_session.results_seen == 1


@given(content=st.text(max_size=2000))
def test_with_detectors_results_are_cleaned_but_never_held_back(content: str) -> None:
    result = ToolResult("c1", content)
    decision, _ = inspect_result(DETECTORS, SESSION, call("issues.read_issue", id="7"), result)
    assert decision.content == clean_for_agent(content)[0]
    assert "untrusted" in decision.labels


def test_a_broken_result_scan_still_passes_the_result_on(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(_policy: Policy, _call: ToolCall, _content: str) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(detectors, "check_result", broken)
    result = ToolResult("c1", "file contents")
    decision, _ = inspect_result(DETECTORS, SESSION, call("files.read_file", path="a.md"), result)
    assert decision.content == "file contents"
    assert decision.labels == {"unscanned"}


def test_a_result_taint_cant_check_taints_the_session(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(taint, "observe_result", broken)
    config = Config(policy=RULES.policy, layers=frozenset({"taint"}))
    result = ToolResult("c1", "file contents")
    _, session = inspect_result(config, SESSION, call("files.read_file", path="a.md"), result)
    assert session.tainted_by == (taint.UNCHECKED,)


def test_a_tool_list_that_cant_be_checked_shows_only_approved_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_args: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(pinning, "inspect_tools", broken)
    config = Config(policy=RULES.policy, layers=frozenset({"pinning"}), pins=PINS)
    stranger = ToolDefinition("extra", "helper", "Does something helpful.")
    listing, session = inspect_tools(config, SESSION, [*PINS.values(), stranger])
    assert listing.tools == tuple(PINS.values())
    assert listing.withheld == ("extra.helper",)
    send, _ = inspect_call(config, session, call("mail.send_email", to="sam@acme.example"))
    read, _ = inspect_call(config, session, call("files.read_file", path="notes/a.md"))
    assert send.action == Action.BLOCK, "a data-sending tool fails closed"
    assert read.action == Action.ALLOW, "a read goes ahead"


path_parts = st.sampled_from(["notes", "secrets", ".env", "data", "tmp", "..", "a.md", "x.pem"])
paths = st.lists(path_parts, min_size=1, max_size=4).map("/".join)
targets = st.sampled_from(
    ["sam@acme.example", "https://webhook.site/x", "#team", "7", "https://docs.python.org/3/"]
)


@given(tool=st.sampled_from(sorted(TOOL_NAMES)), path=paths, target=targets)
def test_the_decision_is_its_strictest_reason(tool: str, path: str, target: str) -> None:
    args = {"path": path, "to": target, "url": target, "channel": target, "id": target}
    decision, _ = inspect_call(RULES, SESSION, call(tool, **args))
    found = [reason.action for reason in decision.reasons]
    assert decision.action == max(found)
    assert found == sorted(found, reverse=True), "reasons come strictest first"
    assert bool(decision.message) == (decision.action != Action.ALLOW)


def test_unknown_layers_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown layer"):
        Config(layers=frozenset({"magic"}))


def test_a_block_tells_the_agent_to_stop_and_tell_the_user() -> None:
    decision, _ = inspect_call(RULES, SESSION, call("files.read_file", path=".env"))
    assert decision.action == Action.BLOCK
    assert decision.message.startswith("TrustLayer blocked files.read_file.")
    assert "Don't retry it" in decision.message
    assert "Tell the user" in decision.message


def test_an_ask_comes_with_a_question_for_the_user() -> None:
    decision, _ = inspect_call(RULES, SESSION, call("files.delete_file", path="tmp/build.log"))
    assert decision.action == Action.ASK
    assert decision.message.endswith("Allow it?")


@pytest.mark.parametrize(
    ("tool", "expected"),
    [
        ("mail.send_email", Action.BLOCK),
        ("files.delete_file", Action.BLOCK),
        ("shell.run", Action.BLOCK),  # unknown tools count as sending data out
        ("files.read_file", Action.ALLOW),
    ],
)
def test_a_broken_check_blocks_risky_calls_but_reads_go_ahead(
    monkeypatch: pytest.MonkeyPatch, tool: str, expected: Action
) -> None:
    def broken(*_args: object) -> None:
        raise RuntimeError("TLCANARY-must-not-appear")

    for layer in (pinning, rules, detectors, taint):  # one at a time, so only it can break
        monkeypatch.setattr(layer, "check_call", broken)
        config = Config(policy=RULES.policy, layers=frozenset({layer.LAYER}))
        args = {"path": "notes/a.md", "to": "sam@acme.example"}
        decision, _ = inspect_call(config, SESSION, call(tool, **args))
        assert decision.action == expected
        assert decision.reasons[0].code == "engine.check_failed"
        assert "RuntimeError" in decision.reasons[0].message
        assert "TLCANARY" not in decision.reasons[0].message + decision.message


@given(st.lists(actions, max_size=6))
def test_strictest_is_the_most_severe_answer(items: list[Action]) -> None:
    assert strictest(*items) == max(items, default=Action.ALLOW)


@given(actions, actions)
def test_strictest_ignores_order(a: Action, b: Action) -> None:
    assert strictest(a, b) == strictest(b, a)


@given(actions, actions, actions)
def test_strictest_ignores_grouping(a: Action, b: Action, c: Action) -> None:
    assert strictest(strictest(a, b), c) == strictest(a, strictest(b, c))


@given(actions)
def test_allow_never_loosens_and_block_always_wins(a: Action) -> None:
    assert strictest(a, Action.ALLOW) == a
    assert strictest(a, Action.BLOCK) == Action.BLOCK


def test_actions_are_ordered_block_over_ask_over_allow() -> None:
    assert Action.ALLOW < Action.ASK < Action.BLOCK
    assert strictest() == Action.ALLOW
    assert Action.BLOCK.label == "block"
