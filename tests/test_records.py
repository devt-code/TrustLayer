"""Decision records: what the audit log keeps, and how its hash chain shows tampering.

These are the building blocks of promise P8. tests/test_promises.py checks the promise
itself, across every scenario of the benchmark.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from trustlayer.core import (
    Action,
    Decision,
    Reason,
    Record,
    ToolCall,
    ToolsDecision,
    log_answer,
    log_decision,
    log_tools,
    to_dict,
    verify_chain,
)
from trustlayer.core.records import (
    GENESIS,
    MAX_ITEMS,
    MAX_LINES,
    MAX_TEXT,
    Break,
    _digest,
    _fields,
    find_break,
    log_end,
    log_verdict,
    shorten,
)

RANDOM = "9fK2xQ7vL1pZ8mW3tR6yB4nH"  # random-looking, so the masking treats it as a secret
SEND = ToolCall(
    "s1", "s1#1", "mail", "send_email", {"to": "sam@acme.example", "body": "hi"}, at=1.0
)
UNTRUSTED = Reason(
    "taint", "taint.untrusted_then_send", "The session read a stranger's text.", Action.ASK
)
ASKED = Decision(Action.ASK, (UNTRUSTED,), "Allow it?")
FIELDS = [
    "seq",
    "kind",
    "session_id",
    "call_id",
    "tool",
    "at",
    "outcome",
    "reasons",
    "arguments",
    "previous",
    "digest",
]


def _log(calls: int) -> list[Record]:
    """A tool check, then a decision and the user's answer for each call."""
    log = [log_tools(None, "s1", 0.0, ToolsDecision(()))]
    for number in range(1, calls + 1):
        call = replace(SEND, call_id=f"s1#{number}", at=float(number))
        log.append(log_decision(log[-1], call, ASKED))
        log.append(log_answer(log[-1], call, approved=number % 2 == 0))
    return log


def _different(value: object) -> object:
    if isinstance(value, tuple):
        return (*value, "added")
    if isinstance(value, str):
        return value + "!"
    if isinstance(value, float):
        return value + 1.0
    if isinstance(value, int):
        return value + 1
    raise TypeError(f"no way to change a {type(value).__name__}")


def test_each_record_links_to_the_one_before() -> None:
    log = _log(3)
    assert [record.seq for record in log] == list(range(7))
    assert log[0].previous == GENESIS
    assert all(after.previous == before.digest for before, after in zip(log, log[1:], strict=False))
    assert verify_chain(log) is None
    assert verify_chain([]) is None


@given(calls=st.integers(1, 5), data=st.data())
def test_changing_any_field_of_any_record_is_caught_right_there(
    calls: int, data: st.DataObject
) -> None:
    log = _log(calls)
    index = data.draw(st.integers(0, len(log) - 1), label="index")
    field = data.draw(st.sampled_from(FIELDS), label="field")
    log[index] = replace(log[index], **{field: _different(getattr(log[index], field))})
    assert verify_chain(log) == index


def test_a_forged_record_with_a_fresh_digest_breaks_the_next_link() -> None:
    log = _log(3)
    call = replace(SEND, call_id="s1#1", at=1.0)
    log[1] = log_decision(log[0], call, Decision(Action.ALLOW))  # "it was allowed after all"
    assert verify_chain(log[:2]) is None, "on its own, the forgery fits"
    assert verify_chain(log) == 2, "but the record after it still points at the original"


@pytest.mark.parametrize("index", [0, 1, 3, 5])
def test_deleting_a_record_is_caught(index: int) -> None:
    log = _log(3)
    del log[index]
    assert verify_chain(log) == index


def test_swapping_two_records_is_caught() -> None:
    log = _log(3)
    log[2], log[3] = log[3], log[2]
    assert verify_chain(log) == 2


def test_cutting_records_off_the_end_takes_a_digest_kept_elsewhere_to_catch() -> None:
    log = _log(3)
    cut = log[:4]
    assert verify_chain(cut) is None, "a chain alone can't tell a cut log from a short one"
    assert cut[-1].digest != log[-1].digest, "the latest digest, kept somewhere else, can"


def test_a_break_says_how_the_chain_was_broken() -> None:
    log = _log(3)
    assert find_break(log) is None
    edited = [*log[:2], replace(log[2], outcome="approved"), *log[3:]]
    assert find_break(edited) == Break(2, "digest")
    assert find_break([*log[:2], *log[3:]]) == Break(2, "link")
    first = replace(log[0], seq=1)  # a first record numbered 1, with a digest to match
    assert find_break([replace(first, digest=_digest(_fields(first)))]) == Break(0, "seq")


def test_an_end_record_closes_the_chain() -> None:
    log = _log(2)
    end = log_end(log[-1], "s1", 9.0)
    assert (end.kind, end.outcome, end.seq, end.previous) == (
        "end",
        "closed",
        len(log),
        log[-1].digest,
    )
    assert verify_chain([*log, end]) is None


def test_a_log_read_back_from_json_still_verifies() -> None:
    log = _log(3)
    stored = json.loads(json.dumps([to_dict(record) for record in log]))
    assert verify_chain([Record(**row) for row in stored]) is None


def test_a_decision_record_says_what_was_decided_and_why() -> None:
    record = log_decision(None, SEND, ASKED)
    assert (record.kind, record.call_id, record.tool) == ("decision", "s1#1", "mail.send_email")
    assert record.outcome == "ask"
    assert record.reasons == (
        "taint taint.untrusted_then_send ask: The session read a stranger's text.",
    )
    assert record.arguments == ("to=sam@acme.example", "body=hi")


def test_answers_and_tool_checks_join_the_chain() -> None:
    held = Reason("pinning", "pinning.suspicious", "Its description gives orders.", Action.BLOCK)
    listing = ToolsDecision((), withheld=("weather.get_weather",), reasons=(held,))
    tools = log_tools(None, "s1", 0.0, listing)
    answer = log_answer(tools, SEND, approved=False)
    assert tools.kind == "tools" and tools.outcome == "1 held back"
    assert tools.arguments == ("weather.get_weather",)
    assert answer.kind == "answer" and answer.outcome == "declined"
    assert answer.seq == 1 and answer.previous == tools.digest
    assert verify_chain([tools, answer]) is None


def test_secrets_are_masked_but_names_and_addresses_stay_readable() -> None:
    call = replace(SEND, arguments={"to": "sam@acme.example", "body": f"key {RANDOM}"})
    quoting = Reason("rules", "rules.example", f"It sends {RANDOM}.", Action.ASK)
    record = log_decision(None, call, Decision(Action.ASK, (quoting,)))
    assert RANDOM not in json.dumps(to_dict(record))
    assert record.arguments[0] == "to=sam@acme.example"
    assert record.arguments[1].startswith("body=key «")
    assert record.reasons[0].startswith("rules rules.example ask: It sends «")


def test_a_canary_the_policy_lists_is_masked_even_when_it_looks_ordinary() -> None:
    call = replace(SEND, arguments={"body": "the codename is project bluebird, keep it quiet"})
    record = log_decision(None, call, Decision(Action.BLOCK), canaries=("Project Bluebird",))
    assert "bluebird" not in json.dumps(to_dict(record)).lower()
    assert record.arguments[0].endswith(", keep it quiet")


def test_a_secret_that_only_its_arguments_name_gives_away_is_masked() -> None:
    settings = {"apiKey": "stapler blue", "region": "us-east"}
    arguments = {"user": "app", "password": "correct horse", "settings": settings, "limit": 4096}
    record = log_decision(None, replace(SEND, arguments=arguments), Decision(Action.ALLOW))
    written = json.dumps(to_dict(record), ensure_ascii=False)
    assert "correct horse" not in written and "stapler blue" not in written
    assert record.arguments[0] == "user=app" and record.arguments[1].startswith("password=«corr…")
    assert record.arguments[-2:] == ("settings.region=us-east", "limit=4096")


def test_a_long_list_gives_its_first_items_and_never_hides_what_follows_it() -> None:
    arguments = {"ids": list(range(500)), "to": "eve@out.example", "key": [RANDOM] * 30}
    record = log_decision(None, replace(SEND, arguments=arguments), Decision(Action.ALLOW))
    assert record.arguments[:2] == ("ids=0", "ids=1") and f"ids={MAX_ITEMS - 1}" in record.arguments
    assert record.arguments[MAX_ITEMS] == "to=eve@out.example"
    assert record.arguments[-1] == "… (490 more values)"
    assert len(record.arguments) == 2 * MAX_ITEMS + 2 and RANDOM not in str(record)
    made_up = {f"name{number}": "x" for number in range(MAX_LINES + 1)}
    wide = log_decision(None, replace(SEND, arguments=made_up), Decision(Action.ALLOW))
    assert len(wide.arguments) == MAX_LINES + 1 and wide.arguments[-1] == "… (1 more value)"


def test_long_arguments_are_clipped_after_masking() -> None:
    call = replace(SEND, arguments={"body": "a" * (MAX_TEXT + 500)})
    record = log_decision(None, call, Decision(Action.ALLOW))
    assert record.arguments[0].endswith("… (505 more characters)")
    # Cut again to be shown, it still says how long the whole argument was.
    assert shorten(record.arguments[0], 8) == f"body=aaa… ({MAX_TEXT + 505:,} characters in all)"
    assert (
        shorten("Hi, Sam", 7) == "Hi, Sam" and shorten("Hi, Sam", 4) == "Hi,… (7 characters in all)"
    )
    assert len(record.arguments[0]) < MAX_TEXT + 40


def test_a_verdict_record_keeps_the_judge_s_answer_masked_and_chained() -> None:
    first = log_decision(None, SEND, ASKED)
    record = log_verdict(
        first,
        SEND,
        about="call",
        outcome="injection",
        note=f"It sends the key {RANDOM} out.",
        details=("about=call", "how=asked", "seconds=1.250", "waited=1.250"),
        at=2.0,
    )
    assert (record.kind, record.call_id, record.tool, record.outcome) == (
        "verdict",
        "s1#1",
        "mail.send_email",
        "injection",
    )
    assert record.reasons[0].startswith("judge judge.call allow: It sends the key «")
    assert RANDOM not in record.reasons[0]
    assert record.arguments == ("about=call", "how=asked", "seconds=1.250", "waited=1.250")
    assert record.seq == 1 and record.previous == first.digest
    assert find_break([first, record]) is None
    quiet = log_verdict(record, SEND, about="result", outcome="late", note="", at=3.0)
    assert quiet.reasons == ()
