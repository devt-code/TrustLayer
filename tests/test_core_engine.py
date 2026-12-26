"""The engine: layers switch on one at a time, the strictest answer wins, a broken result
check never stops a read, and the session passed in never changes. A result checked in
two parts, as the gateway checks it (the agent's text first, the scan behind it), ends
exactly as one checked at once. And the texts a call holds, which every check reads.

How a broken check fails closed on a call is promise P7, in tests/test_promises.py.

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
    ToolResult,
    agent_view,
    apply_scan,
    detectors,
    engine,
    inspect_call,
    inspect_result,
    scan_result,
    strictest,
    taint,
)
from trustlayer.core.cleaning import clean_for_agent
from trustlayer.core.events import NAME
from trustlayer.models import load_injection
from trustlayer.policies import load_policy
from trustlayer.testrange import POLICY_FILE
from trustlayer.testrange.world import TOOL_NAMES

EMPTY = Config()
RULES = Config(policy=load_policy(POLICY_FILE), layers=frozenset({"rules"}))
DETECTORS = Config(policy=RULES.policy, layers=frozenset({"rules", "detectors"}))
SCANNED = Config(
    policy=RULES.policy,
    layers=frozenset({"rules", "detectors", "taint", "classifier"}),
    classifier=load_injection(),
)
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


@given(
    content=st.text(max_size=600),
    tool=st.sampled_from(sorted(TOOL_NAMES)),
    is_error=st.booleans(),
)
def test_a_result_checked_in_two_parts_ends_as_one_checked_at_once(
    content: str, tool: str, is_error: bool
) -> None:
    read = call(tool, path="notes/a.md", id="7")
    result = ToolResult("c1", content, is_error, at=1.0)
    for config in (EMPTY, DETECTORS, SCANNED):
        at_once = inspect_result(config, SESSION, read, result)
        apart = apply_scan(config, SESSION, read, result, scan_result(config, read, result))
        assert apart == at_once
        assert agent_view(config, result) == at_once[0].content, "the agent's text is the same"


@pytest.mark.parametrize("step", ["private_text", "note_result"])
def test_a_result_taint_cant_check_taints_the_session(
    monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    def broken(*_args: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(taint, step, broken)  # finding the fingerprints, or keeping them
    config = Config(policy=RULES.policy, layers=frozenset({"taint"}))
    result = ToolResult("c1", "file contents")
    _, session = inspect_result(config, SESSION, call("files.read_file", path="a.md"), result)
    assert session.tainted_by == (taint.UNCHECKED,)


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
    decision, _ = inspect_call(RULES, SESSION, call("files.delete_file", path="notes/old.md"))
    assert decision.action == Action.ASK
    assert decision.message.endswith("Allow it?")


def test_a_check_that_failed_as_a_whole_blocks_sends_and_lets_reads_go() -> None:
    error = RuntimeError("the arguments held hunter2")
    send = engine.failed_decision(RULES, call("mail.send_email", to="a@x.example"), error)
    read = engine.failed_decision(RULES, call("files.read_file", path="notes/a.md"), error)
    asks = engine.failed_decision(RULES, call("issues.read_issue", id="7"), error)
    unknown = engine.failed_decision(RULES, call("nosuch.tool"), error)
    assert send.action == Action.BLOCK
    assert send.message.startswith("TrustLayer blocked mail.send_email.")
    assert read.action == Action.ALLOW and read.message == ""
    assert asks.action == Action.ASK, "someone else's server would get what nothing has read"
    assert asks.message.startswith("The agent wants to run issues.read_issue.")
    assert unknown.action == Action.BLOCK, "a tool no policy describes counts as one that sends"
    messages = [reason.message for reason in (*send.reasons, *read.reasons, *asks.reasons)]
    assert all("RuntimeError" in m and "hunter2" not in m for m in messages), "only its type"


def test_a_result_nobody_could_check_taints_the_session_when_taint_is_on() -> None:
    tainting = Config(policy=RULES.policy, layers=frozenset({"rules", "taint"}))
    assert engine.unchecked_result(tainting, SESSION, at=3.0).tainted_by == (taint.UNCHECKED,)
    assert engine.unchecked_result(RULES, SESSION, at=3.0) == SESSION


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


def test_every_text_in_a_call_is_read_by_name() -> None:
    nested = call(
        "mail.send_email",
        to=["a@x.example", "b@x.example"],
        message={"to": [{"name": "Kim", "address": "k@x.example"}], "parts": (1, None, True)},
        body="Hi",
        cc=None,
    )
    texts = [
        ("to", "a@x.example"),
        ("to", "b@x.example"),
        ("message.to.name", "Kim"),
        ("message.to.address", "k@x.example"),
        ("message.parts", "1"),
        ("message.parts", "True"),
        ("body", "Hi"),
    ]
    assert list(nested.argument_texts()) == texts
    keys = [("message.*", "to"), ("message.to.*", "name"), ("message.to.*", "address")]
    with_keys = list(nested.argument_texts(keys=True))
    assert sorted(with_keys) == sorted([*texts, *keys, ("message.*", "parts")])
    assert list(call("files.list_files").argument_texts(keys=True)) == []
    names = [(NAME, name) for name in ("to", "message", "body", "cc")]
    assert list(nested.told()) == [*with_keys, *names], "what it tells a server ends with them"
