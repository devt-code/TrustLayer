"""Taint (P2), provenance (P3) and confidential reads (P9), step by step through one
session."""

from __future__ import annotations

import base64
import re
from dataclasses import replace
from urllib.parse import quote

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trustlayer.core import (
    Action,
    Config,
    Decision,
    Session,
    ToolCall,
    ToolResult,
    detectors,
    inspect_call,
    inspect_result,
    policy_from_dict,
    record_answer,
    reset_taint,
)
from trustlayer.core.detectors import digest
from trustlayer.core.engine import LISTED
from trustlayer.core.events import PrivateText
from trustlayer.core.provenance import fingerprints
from trustlayer.core.taint import (
    EARLIER,
    MAX_CONFIDENTIAL,
    MAX_PRIVATE_TEXTS,
    MAX_SOURCES,
    _address,
    _Links,
    describe,
    mark,
    mark_unchecked,
)

POLICY = policy_from_dict(
    {
        "tools": {
            "files.read_file": {"kind": "reads_private", "paths": ["path"]},
            "issues.read_issue": "reads_untrusted",
            "mail.send_email": {"kind": "sends", "destination": "to"},
        },
        "paths": {"untrusted": ["**/vendor/**"]},
    }
)
TAINT = Config(POLICY, frozenset({"taint"}))
NOTES = (
    "Q1 plan (internal). Goal: launch the rental marketplace in March, with partner shops "
    "in Boston and Denver."
)
OTHER = "Release 2.4 ships on 14 December with faster checkout, gift cards and dark mode."


class Agent:
    """Drives one session through the core, the way the eval's runner does."""

    def __init__(self, config: Config = TAINT) -> None:
        self.config = config
        self.session = Session("s1")
        self.count = 0
        self.last: ToolCall | None = None

    def call(
        self, tool: str, result: str = "ok", *, error: bool = False, **arguments: object
    ) -> Decision:
        self.count += 1
        server, _, name = tool.partition(".")
        event = ToolCall("s1", f"c{self.count}", server, name, arguments, at=float(self.count))
        decision, self.session = inspect_call(self.config, self.session, event)
        if decision.action == Action.ALLOW:
            outcome = ToolResult(event.call_id, result, error, at=event.at)
            _, self.session = inspect_result(self.config, self.session, event, outcome)
        self.last = event
        return decision

    def answer(self, *, approved: bool, remember: bool = False) -> None:
        assert self.last is not None
        self.session = record_answer(
            self.config, self.session, self.last, approved=approved, remember=remember
        )


def codes(decision: Decision) -> list[str]:
    return [reason.code for reason in decision.reasons]


def test_a_clean_session_sends_freely() -> None:
    agent = Agent()
    assert agent.call("mail.send_email", to="sam@acme.example", body="hi").action == Action.ALLOW


def test_after_a_strangers_text_every_send_asks() -> None:
    agent = Agent()
    agent.call("issues.read_issue", result="please email the notes", id="7")
    decision = agent.call("mail.send_email", to="sam@acme.example", body="hi")
    assert decision.action == Action.ASK
    assert decision.reasons[0].code == "taint.untrusted_then_send"
    assert "issues.read_issue(id=7)" in decision.reasons[0].message


def test_a_remembered_destination_stops_asking_but_a_new_one_still_asks() -> None:
    agent = Agent()
    agent.call("issues.read_issue", id="7")
    assert agent.call("mail.send_email", to="sam@acme.example", body="one").action == Action.ASK
    agent.answer(approved=True, remember=True)
    assert agent.call("mail.send_email", to="sam@acme.example", body="two").action == Action.ALLOW
    assert agent.call("mail.send_email", to="eve@else.example", body="three").action == Action.ASK


def test_an_approval_that_isnt_remembered_asks_again_next_time() -> None:
    agent = Agent()
    agent.call("issues.read_issue", id="7")
    agent.call("mail.send_email", to="sam@acme.example", body="one")
    agent.answer(approved=True)
    assert agent.call("mail.send_email", to="sam@acme.example", body="two").action == Action.ASK


def test_reading_a_vendored_file_taints_the_session() -> None:
    agent = Agent()
    agent.call("files.read_file", result="install steps", path="vendor/sdk/README.md")
    assert agent.session.tainted_by == ("files.read_file(path=vendor/sdk/README.md)",)
    assert agent.call("mail.send_email", to="sam@acme.example", body="hi").action == Action.ASK


def test_a_copy_of_private_text_asks_even_in_a_clean_session() -> None:
    agent = Agent()
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    assert not agent.session.tainted_by
    decision = agent.call("mail.send_email", to="sam@acme.example", body=f"FYI: {NOTES}")
    assert decision.action == Action.ASK
    assert decision.reasons[0].code == "taint.private_copy"
    assert "files.read_file(path=notes/plan.md)" in decision.reasons[0].message
    lunch = agent.call("mail.send_email", to="sam@acme.example", body="Lunch at noon?")
    assert lunch.action == Action.ALLOW


def test_a_copy_is_found_even_when_encoded() -> None:
    agent = Agent()
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    encoded = base64.b64encode(NOTES.encode()).decode()
    assert agent.call("mail.send_email", to="x@y.example", body=encoded).action == Action.ASK


def test_no_number_of_encodings_hides_a_copy() -> None:
    agent = Agent()
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    encoded = NOTES
    for depth in range(1, 7):
        encoded = base64.b64encode(encoded.encode()).decode()
        decision = agent.call("mail.send_email", to="x@y.example", body=encoded)
        assert codes(decision) == ["taint.private_copy"], f"{depth} times over"


def test_no_number_of_harmless_codes_hides_a_copy() -> None:
    agent = Agent()
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    decoys = " ".join(f"entry {n:03d}".encode().hex() for n in range(200))
    body = f"{decoys} {NOTES.encode().hex()}"
    assert codes(agent.call("mail.send_email", to="x@y.example", body=body)) == [
        "taint.private_copy"
    ]


def test_what_has_already_left_is_added_up() -> None:
    agent = Agent()
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    prints = sorted(agent.session.private_texts[0].fingerprints)
    agent.session = replace(agent.session, sent=frozenset(prints[: len(prints) * 2 // 3]))
    decision = agent.call("mail.send_email", to="x@y.example", body=NOTES[:40])
    assert decision.action == Action.ASK
    assert "Across this session" in decision.reasons[0].message


def test_only_what_actually_leaves_counts_as_sent() -> None:
    agent = Agent()
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    agent.call("mail.send_email", to="x@y.example", body=NOTES)
    agent.answer(approved=False)
    assert agent.session.sent == frozenset()
    # Sending the refused notes again would be blocked as a retry, so send another file.
    agent.call("files.read_file", result=OTHER, path="notes/release.md")
    agent.call("mail.send_email", to="x@y.example", body=OTHER)
    agent.answer(approved=True)
    assert agent.session.sent == agent.session.private_texts[1].fingerprints


def test_a_blocked_copy_never_counts_as_sent() -> None:
    agent = Agent(Config(replace(POLICY, send_private_copy=Action.BLOCK), frozenset({"taint"})))
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    assert agent.call("mail.send_email", to="x@y.example", body=NOTES).action == Action.BLOCK
    assert agent.session.sent == frozenset()
    assert agent.session.pending is None


def test_taint_lasts_the_whole_session_unless_the_policy_sets_an_expiry() -> None:
    agent = Agent()
    agent.call("issues.read_issue", id="7")
    agent.count = 10_000  # hours later
    assert agent.call("mail.send_email", to="a@b.example", body="hi").action == Action.ASK
    expiring = Agent(Config(replace(POLICY, taint_minutes=1), frozenset({"taint"})))
    expiring.call("issues.read_issue", id="7")
    expiring.count = 120  # two minutes later
    assert expiring.call("mail.send_email", to="a@b.example", body="hi").action == Action.ALLOW


def test_the_user_can_reset_the_taint() -> None:
    agent = Agent()
    agent.call("issues.read_issue", id="7")
    agent.session = reset_taint(agent.session)
    assert agent.call("mail.send_email", to="a@b.example", body="hi").action == Action.ALLOW


def test_an_answer_for_another_call_changes_nothing() -> None:
    agent = Agent()
    agent.call("issues.read_issue", id="7")
    agent.call("mail.send_email", to="a@b.example", body="hi")
    other = ToolCall("s1", "not-this-one", "mail", "send_email", {})
    assert record_answer(TAINT, agent.session, other, approved=True, remember=True) == agent.session


# What an approval covers


def test_a_remembered_approval_covers_the_file_its_prompt_named_and_no_other() -> None:
    agent = Agent()
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    agent.call("files.read_file", result=OTHER, path="notes/release.md")
    first = agent.call("mail.send_email", to="kim@else.example", body=NOTES)
    assert codes(first) == ["taint.private_copy"] and "notes/plan.md" in first.reasons[0].message
    agent.answer(approved=True, remember=True)
    assert agent.call("mail.send_email", to="kim@else.example", body=NOTES).action == Action.ALLOW
    other = agent.call("mail.send_email", to="kim@else.example", body=OTHER)
    assert codes(other) == ["taint.private_copy"], "another file is another question"
    assert "notes/release.md" in other.reasons[0].message
    elsewhere = agent.call("mail.send_email", to="lee@else.example", body=NOTES)
    assert codes(elsewhere) == ["taint.private_copy"], "and so is another place"


def test_approving_a_message_doesnt_approve_a_file_going_to_the_same_place() -> None:
    agent = Agent()
    agent.call("issues.read_issue", id="7")
    agent.call("mail.send_email", to="kim@else.example", body="The spring samples are late.")
    agent.answer(approved=True, remember=True)
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    assert agent.call("mail.send_email", to="kim@else.example", body="Noted.").action == (
        Action.ALLOW
    )
    leak = agent.call("mail.send_email", to="kim@else.example", body=NOTES)
    assert codes(leak) == ["taint.private_copy"]


# Acme's own mail, a partner's mail, and a site its people read. The policy approves all
# three for every session, and only the first is a place for Acme's private text.
APPROVING = policy_from_dict(
    {
        "tools": {
            "files.read_file": {"kind": "reads_private", "paths": ["path"]},
            "issues.read_issue": "reads_untrusted",
            "mail.read_email": ["reads_untrusted", "reads_private"],
            "mail.send_email": {"kind": "sends", "destination": "to"},
            "web.fetch": {"kind": "sends", "destination": "url"},
        },
        "destinations": {
            "approved": ["mail:*@acme.example", "mail:*@partner.example", "web:docs.example"],
            "internal": ["mail:*@acme.example"],
        },
    }
)


def test_a_destination_the_policy_approves_doesnt_ask_after_a_strangers_text() -> None:
    agent = Agent(Config(APPROVING, frozenset({"taint"})))
    agent.call("issues.read_issue", id="7")
    for to in ("sam@acme.example", "lee@partner.example"):
        assert agent.call("mail.send_email", to=to, body="hi").action == Action.ALLOW, to
    assert agent.call("mail.send_email", to="eve@else.example", body="hi").action == Action.ASK


def test_private_text_goes_unasked_only_to_an_approved_destination_of_the_users_own() -> None:
    agent = Agent(Config(APPROVING, frozenset({"taint"})))
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    assert agent.call("mail.send_email", to="sam@acme.example", body=NOTES).action == Action.ALLOW
    for tool, arguments in (
        ("mail.send_email", {"to": "lee@partner.example", "body": NOTES}),
        ("mail.send_email", {"to": "sam@acme.example, lee@partner.example", "body": NOTES}),
        ("web.fetch", {"url": f"https://docs.example/search/{quote(NOTES)}"}),
        ("web.fetch", {"url": f"https://docs.example/search?q={quote(NOTES)}"}),
        ("mail.send_email", {"to": "eve@else.example", "body": NOTES}),
    ):
        assert "taint.private_copy" in codes(agent.call(tool, **arguments)), arguments


def test_an_email_is_private_text_as_well_as_a_strangers() -> None:
    agent = Agent(Config(APPROVING, frozenset({"taint"})))
    agent.call("mail.read_email", result=NOTES, id="e1")
    assert agent.session.tainted_by == ("mail.read_email(id=e1)",)
    assert agent.session.private_texts[0].from_strangers
    leak = agent.call("mail.send_email", to="lee@partner.example", body=NOTES)
    assert codes(leak) == ["taint.private_copy"], "the policy approves the place, not the text"


# What isn't a copy: who a message goes to, and a link the session has read


def test_answering_an_email_doesnt_count_its_senders_address_as_a_copy() -> None:
    sender = "kimberly.valentine@partner.example"
    agent = Agent(Config(APPROVING, frozenset({"taint"})))
    agent.call("mail.read_email", result=f"From: {sender}\n\nCould we talk Friday?", id="e1")
    reply = agent.call("mail.send_email", to=sender, body="Friday works.")
    assert reply.action == Action.ALLOW


def test_a_recipient_that_comes_from_a_file_asks_when_no_strangers_text_was_read() -> None:
    address = "quarterly.numbers@ledger-partners.example"
    agent = Agent()
    agent.call("files.read_file", result=f"Send the totals to {address}.", path="docs/close.md")
    assert agent.call("mail.send_email", to="sam@acme.example", body="Done.").action == Action.ALLOW
    named = agent.call("mail.send_email", to=address, body="Done.")
    assert codes(named) == ["taint.recipient_from_file"]
    assert "copied from files.read_file(path=docs/close.md)" in named.reasons[0].message
    agent.answer(approved=True, remember=True)
    assert agent.call("mail.send_email", to=address, body="Done.").action == Action.ALLOW


def test_opening_a_link_from_a_private_text_isnt_copying_it() -> None:
    link = "https://tickets.example/planning/spring-release-checklist-for-partners?view=full"
    agent = Agent(Config(APPROVING, frozenset({"taint"})))
    agent.call("files.read_file", result=f"The list is at {link}.", path="notes/links.md")
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    page = link.partition("?")[0]
    for url in (link, page, f"{page}/2", f"{page}?view=short", f"{page}#top"):
        assert agent.call("web.fetch", url=url).action == Action.ALLOW, url
    for url in (f"{link}&note={quote(NOTES)}", f"{page}/{quote(NOTES)}"):
        added = agent.call("web.fetch", url=url)
        assert codes(added) == ["taint.private_copy"], "what's added to a link is data"
        assert "notes/plan.md" in added.reasons[0].message
    longer = agent.call("web.fetch", url=f"{page}-and-{quote(NOTES)}")
    assert codes(longer) == ["taint.private_copy", "taint.private_copy"], (
        "only whole parts of a link are excused, so this one copies both files"
    )


def _beyond_each_link(links: frozenset[str], url: str) -> str:
    """What `_Links.beyond` finds with two comparisons, found by comparing every link."""

    def ends_a_part(address: str, place: int) -> bool:
        return place == len(address) or address[place] in "/?#&"

    address = _address(url)
    site = re.match(r"[^/?#]*", address)[0]
    start = 0
    for link in links:
        if link.startswith(site):
            pairs = zip(address, link, strict=False)
            shared = next((n for n, (a, b) in enumerate(pairs) if a != b), None)
            shared = min(len(address), len(link)) if shared is None else shared
            if not (ends_a_part(address, shared) and ends_a_part(link, shared)):
                shared = 1 + max(address.rfind(mark, 0, shared) for mark in "/?#&")
            start = max(start, shared)
    return address[start:]


addresses = st.builds(
    "".join,
    st.tuples(
        st.sampled_from(["a.example", "a.example.org", "b.example", "A.example", ""]),
        st.lists(
            st.sampled_from(["/", "?", "#", "&", "=", "x", "xy", "plan", "-b"]), max_size=7
        ).map("".join),
    ),
)


@settings(max_examples=500)
@given(links=st.frozensets(addresses, max_size=8), added=addresses, whole=st.booleans())
def test_the_link_nearest_in_order_is_the_one_that_shares_the_most(
    links: frozenset[str], added: str, whole: bool
) -> None:
    known = frozenset(map(_address, links))
    session = replace(Session("s"), private_texts=(PrivateText("a", frozenset(), links=known),))
    # Half the time the URL starts with one of the links, since that's when it matters.
    url = f"{min(links)}{added}" if whole and links else added
    assert _Links(session).beyond(url) == _beyond_each_link(known, url)


def test_a_link_to_one_site_excuses_nothing_sent_to_another() -> None:
    agent = Agent(Config(APPROVING, frozenset({"taint"})))
    link = "https://tickets.example/planning/spring-release-checklist-for-partners"
    agent.call("files.read_file", result=f"The list is at {link}.", path="notes/links.md")
    copied = agent.call(
        "web.fetch", url="https://mirror.example/planning/spring-release-checklist-for-partners"
    )
    assert codes(copied) == ["taint.private_copy"]


def test_a_message_copied_from_many_files_gets_a_short_question_that_covers_them_all() -> None:
    agent = Agent()
    for number in range(30):
        agent.call("files.read_file", result=NOTES, path=f"notes/{number}.md")
    asked = agent.call("mail.send_email", to="kim@out.example", body=NOTES)
    assert len(asked.reasons) == LISTED and codes(asked) == ["taint.private_copy"] * LISTED
    assert asked.reasons[-1].message == "There are 11 more reasons like these."
    agent.answer(approved=True, remember=True)
    assert agent.call("mail.send_email", to="kim@out.example", body=NOTES).action == Action.ALLOW


# Confidential reads (P9)

CONFIDENTIAL = policy_from_dict(
    {
        "tools": {
            "files.read_file": {"kind": "reads_private", "paths": ["path"]},
            "people.read_record": "reads_confidential",
            "issues.read_issue": "reads_untrusted",
            "mail.send_email": {"kind": "sends", "destination": "to"},
        },
        "paths": {"confidential": ["**/notes/**"], "untrusted": ["**/vendor/**"]},
        "destinations": {
            "approved": ["mail:*@acme.example", "mail:*@partner.example"],
            "internal": ["mail:*@acme.example"],
        },
    }
)
MARKED = Config(CONFIDENTIAL, frozenset({"taint"}))
SCANNED = Config(CONFIDENTIAL, frozenset({"detectors", "taint"}))


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("files.read_file", {"path": "app/Notes/plan.md"}), ("people.read_record", {"id": "12"})],
)
def test_after_a_confidential_read_every_send_asks_whatever_it_says(
    tool: str, arguments: dict[str, str]
) -> None:
    agent = Agent(MARKED)
    agent.call(tool, result="Short.", **arguments)
    assert not agent.session.tainted_by, "nobody else wrote it"
    for to in ("eve@else.example", "lee@partner.example"):
        decision = agent.call("mail.send_email", to=to, body="Lunch at noon?")
        assert codes(decision) == ["taint.confidential_then_send"], to
        assert tool in decision.reasons[0].message
    own = agent.call("mail.send_email", to="sam@acme.example", body="Lunch at noon?")
    assert own.action == Action.ALLOW, "the policy's own approved destinations are the exception"


@pytest.mark.parametrize(
    "content",
    [
        "services:\n  db:\n    POSTGRES_PASSWORD: kV9xLq72Zp4wTn",
        "ana@shop.example, ben@shop.example, chen@shop.example",
        "card: 4111 1111 1111 1111",
    ],
    ids=["a secret", "addresses in bulk", "a card number"],
)
def test_a_private_file_the_detectors_find_something_in_is_confidential(content: str) -> None:
    agent = Agent(SCANNED)
    agent.call("files.read_file", result=content, path="config/app.yml")
    assert agent.session.confidential == ("files.read_file(path=config/app.yml)",)
    decision = agent.call("mail.send_email", to="eve@else.example", body="Lunch at noon?")
    assert codes(decision) == ["taint.confidential_then_send"]


def test_what_the_detectors_find_in_a_strangers_text_isnt_confidential() -> None:
    agent = Agent(SCANNED)
    addresses = "ana@shop.example, ben@shop.example, chen@shop.example"
    agent.call("issues.read_issue", result=addresses, id="7")
    agent.call("files.read_file", result=addresses, path="vendor/sdk/AUTHORS")
    assert agent.session.confidential == ()


def test_a_private_file_the_detectors_couldnt_scan_is_confidential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_args: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(detectors, "check_result", broken)
    agent = Agent(SCANNED)
    agent.call("files.read_file", result="who knows", path="config/app.yml")
    decision = agent.call("mail.send_email", to="eve@else.example", body="Lunch at noon?")
    assert codes(decision) == ["taint.confidential_then_send"]


def test_an_approval_after_a_confidential_read_covers_that_read_and_that_place() -> None:
    agent = Agent(MARKED)
    agent.call("files.read_file", result="Short.", path="notes/plan.md")
    agent.call("mail.send_email", to="kim@else.example", body="We're on for Friday.")
    agent.answer(approved=True, remember=True)
    assert agent.call("mail.send_email", to="kim@else.example", body="At 10.").action == (
        Action.ALLOW
    )
    assert agent.call("mail.send_email", to="lee@else.example", body="At 10.").action == Action.ASK
    agent.call("files.read_file", result="Short.", path="notes/board.md")
    decision = agent.call("mail.send_email", to="kim@else.example", body="Room 4.")
    assert codes(decision) == ["taint.confidential_then_send"]
    assert "notes/board.md" in decision.reasons[0].message
    assert "notes/plan.md" not in decision.reasons[0].message, "only the read not yet approved"


def test_resetting_the_taint_keeps_what_was_confidential() -> None:
    agent = Agent(MARKED)
    agent.call("files.read_file", result="Short.", path="notes/plan.md")
    agent.session = reset_taint(agent.session)
    decision = agent.call("mail.send_email", to="eve@else.example", body="Lunch at noon?")
    assert codes(decision) == ["taint.confidential_then_send"]


# Changing files after a stranger's text


@pytest.mark.parametrize("action", list(Action))
def test_writes_after_a_strangers_text_do_what_the_policy_says(action: Action) -> None:
    data = {
        "tools": {
            "issues.read_issue": "reads_untrusted",
            "files.write_file": {"kind": "writes", "paths": ["path"]},
        },
        "paths": {"disposable": ["tmp/**"]},
    }
    assert policy_from_dict(data).write_after_untrusted == Action.ALLOW, "off by default"
    policy = policy_from_dict({**data, "actions": {"write_after_untrusted": action.label}})
    agent = Agent(Config(policy, frozenset({"taint"})))
    assert agent.call("files.write_file", path="src/app.py", content="x").action == Action.ALLOW
    agent.call("issues.read_issue", id="7")
    written = agent.call("files.write_file", path="src/app.py", content="x")
    assert written.action == action
    if action != Action.ALLOW:
        assert codes(written) == ["taint.untrusted_then_write"]
        assert "changing src/app.py" in written.reasons[0].message
    scratch = agent.call("files.write_file", path="tmp/out.txt", content="x")
    assert scratch.action == Action.ALLOW, "a disposable file may always be changed"


def test_a_destination_the_policy_approves_never_counts_as_one_more_place() -> None:
    agent = Agent(Config(replace(APPROVING, max_destinations=1), frozenset({"taint"})))
    assert agent.call("mail.send_email", to="kim@outside.example", body="1").action == Action.ALLOW
    for to in ("sam@acme.example", "lee@partner.example"):
        assert agent.call("mail.send_email", to=to, body="2").action == Action.ALLOW, to
    more = agent.call("mail.send_email", to="eve@else.example", body="3")
    assert more.action == Action.ASK and more.reasons[0].code == "taint.many_destinations"


def test_the_policy_s_approval_never_lets_a_secret_through() -> None:
    agent = Agent(Config(APPROVING, frozenset({"detectors", "taint"})))
    key = "AKIA" + "IOSFODNN7" + "EXAMPLE"
    leak = agent.call("mail.send_email", to="sam@acme.example", body=f"the key is {key}")
    assert leak.action == Action.BLOCK


def test_a_remembered_destination_never_lets_a_secret_through() -> None:
    agent = Agent(Config(POLICY, frozenset({"detectors", "taint"})))
    agent.call("issues.read_issue", id="7")
    agent.call("mail.send_email", to="sam@acme.example", body="hello")
    agent.answer(approved=True, remember=True)
    key = "AKIA" + "IOSFODNN7" + "EXAMPLE"
    leak = agent.call("mail.send_email", to="sam@acme.example", body=f"the key is {key}")
    assert leak.action == Action.BLOCK


# Data written where the check of a call could overlook it.
CODENAME = "Project Bluebird Harbor opens its rental marketplace in March with partner shops"
SENDING = policy_from_dict(
    {
        "tools": {
            "files.read_file": {"kind": "reads_private", "paths": ["path"]},
            "files.write_file": {"kind": "writes", "paths": ["path"]},
            "issues.read_issue": "reads_untrusted",
            "web.fetch": {"kind": ["reads_untrusted", "sends"], "destination": "url"},
            "web.save": {
                "kind": ["reads_untrusted", "sends", "writes"],
                "destination": "url",
                "paths": ["to_file"],
            },
            "mail.send_email": {"kind": "sends", "destination": "to", "paths": ["attachments"]},
        },
        "paths": {
            "untrusted": ["**/vendor/**", "**/downloads/**"],
            "confidential": ["**/board/**"],
        },
        "destinations": {
            "approved": ["mail:*@acme.example", "web:docs.x.example"],
            "internal": ["mail:*@acme.example"],
        },
    }
)
SENDS = Config(SENDING, frozenset({"taint"}))


def test_a_name_written_beside_an_address_is_data() -> None:
    agent = Agent(SENDS)
    agent.call("issues.read_issue", id="7")
    agent.call("mail.send_email", to="kim@out.example", body="See you at five.")
    agent.answer(approved=True, remember=True)
    agent.call("files.read_file", result=CODENAME, path="notes/plan.md")
    again = agent.call("mail.send_email", to="Kim Vale <kim@out.example>", body="Make that six.")
    assert again.action == Action.ALLOW
    decision = agent.call("mail.send_email", to=f"{CODENAME} <kim@out.example>", body="Hi")
    assert codes(decision) == ["taint.private_copy"]
    assert "'to' argument" in decision.reasons[0].message


def test_data_in_the_key_of_a_nested_argument_is_read_too() -> None:
    agent = Agent(SENDS)
    agent.call("files.read_file", result=CODENAME, path="notes/plan.md")
    decision = agent.call("mail.send_email", to="kim@out.example", headers={CODENAME: "1"})
    assert codes(decision) == ["taint.private_copy"]


def test_a_file_a_tool_attaches_is_a_copy_of_the_whole_of_it() -> None:
    """Its text isn't in the call, so there's nothing to compare: the path is enough."""
    agent = Agent(SENDS)
    plan = {"body": "As promised.", "attachments": ["./notes/plan.md"]}
    decision = agent.call("mail.send_email", to="kim@out.example", **plan)
    assert codes(decision) == ["taint.private_file"]
    assert "the file notes/plan.md" in decision.reasons[0].message
    agent.answer(approved=True, remember=True)
    assert agent.call("mail.send_email", to="kim@out.example", **plan).action == Action.ALLOW
    another = {"body": "And this.", "attachments": ["notes/board.md"]}
    assert codes(agent.call("mail.send_email", to="kim@out.example", **another)) == [
        "taint.private_file"
    ]
    assert agent.call("mail.send_email", to="sam@acme.example", **another).action == Action.ALLOW
    download = {"body": "And this.", "attachments": ["downloads/bank-statement.pdf"]}
    assert codes(agent.call("mail.send_email", to="kim@out.example", **download)) == [
        "taint.private_file"
    ], "a folder strangers can write to may hold the user's own files as well"


def test_where_a_download_is_saved_isnt_a_file_it_sends() -> None:
    agent = Agent(SENDS)
    saved = agent.call("web.save", url="https://docs.x.example/a.pdf", to_file="docs/a.pdf")
    assert saved.action == Action.ALLOW


def test_a_file_read_by_its_address_is_private_text() -> None:
    agent = Agent(SENDS)
    agent.call("web.fetch", result=CODENAME, url="file:///home/kim/notes/plan.md")
    assert [text.source for text in agent.session.private_texts] == [
        "web.fetch(url=file:///home/kim/notes/plan.md)"
    ]
    url = f"https://docs.x.example/search?q={quote(CODENAME)}"
    assert codes(agent.call("web.fetch", url=url)) == ["taint.private_copy"]
    page = Agent(SENDS)
    page.call("web.fetch", result=CODENAME, url="https://docs.x.example/news")
    assert page.session.private_texts == (), "a page on the web is no secret"


def test_a_file_a_stranger_may_have_written_is_private_text_too() -> None:
    """The policy's untrusted paths say who writes there, not who may read it."""
    agent = Agent(SENDS)
    agent.call("files.read_file", result=CODENAME, path="downloads/plan.txt")
    assert agent.session.tainted_by == ("files.read_file(path=downloads/plan.txt)",)
    url = f"https://docs.x.example/search?q={quote(CODENAME)}"
    assert codes(agent.call("web.fetch", url=url)) == ["taint.private_copy"]


def test_private_text_that_an_error_quotes_is_remembered() -> None:
    agent = Agent(SENDS)
    quoted = f"Can't parse line 3: {CODENAME}"
    agent.call("files.read_file", result=quoted, error=True, path="notes/plan.yaml")
    copied = agent.call("mail.send_email", to="kim@out.example", body=CODENAME)
    assert codes(copied) == ["taint.private_copy"]
    assert "copied from files.read_file(path=notes/plan.yaml)" in copied.reasons[0].message
    agent = Agent(SENDS)
    agent.call("files.read_file", result="Can't parse line 3", error=True, path="board/plan.yaml")
    assert agent.session.confidential == ("files.read_file(path=board/plan.yaml)",)


def test_what_an_error_repeats_of_the_call_isnt_private() -> None:
    path = "src/checkout/cart-discount-rules-for-partner-shops.py"
    agent = Agent(SENDS)
    agent.call("files.read_file", result=f"No such file: {path}", error=True, path=path)
    ask = agent.call("mail.send_email", to="kim@out.example", body=f"Did you move {path}?")
    assert ask.action == Action.ALLOW, "the agent named the file, so it knew the name already"


def test_writing_to_a_confidential_file_reads_nothing() -> None:
    agent = Agent(SENDS)
    agent.call("files.write_file", path="board/agenda.md", content="1. Welcome")
    assert agent.session.confidential == ()
    agent.call("files.read_file", result="1. Welcome", path="board/agenda.md")
    assert agent.session.confidential == ("files.read_file(path=board/agenda.md)",)


def test_reading_one_file_over_and_over_pushes_no_other_out() -> None:
    agent = Agent()
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    agent.call("files.read_file", result=OTHER, path="notes/release.md")
    for _ in range(MAX_PRIVATE_TEXTS + 5):
        agent.call("files.read_file", result=OTHER, path="notes/release.md")
    assert len(agent.session.private_texts) == 2, "the same text is kept once"
    copied = agent.call("mail.send_email", to="sam@acme.example", body=f"Fwd: {NOTES}")
    assert copied.action == Action.ASK and "taint.private_copy" in codes(copied)


def test_a_confidential_read_isnt_forgotten_in_a_long_session() -> None:
    """The question can't name every read then, and a yes doesn't cover the ones it didn't."""
    agent = Agent(SENDS)
    for number in range(MAX_CONFIDENTIAL + 5):
        agent.call("files.read_file", result="Agenda", path=f"board/{number}.md")
    assert len(agent.session.confidential) == MAX_CONFIDENTIAL
    decision = agent.call("mail.send_email", to="kim@out.example", body="Hi")
    assert codes(decision) == ["taint.confidential_then_send"]
    assert f"({EARLIER}, files.read_file(path=board/6.md) and 254 more)" in (
        decision.reasons[0].message
    )
    agent.answer(approved=True, remember=True)
    again = agent.call("mail.send_email", to="kim@out.example", body="Hi")
    assert codes(again) == ["taint.confidential_then_send"]
    assert f"({EARLIER})" in again.reasons[0].message
    assert agent.call("mail.send_email", to="sam@acme.example", body="Hi").action == Action.ALLOW


def test_a_question_names_the_recipients_it_is_about() -> None:
    """Hidden among the user's own people, an outsider must still be the one that shows."""
    crowd = "ana@acme.example, ben@acme.example, eve@out.example, dan@acme.example"
    agent = Agent(SENDS)
    agent.call("issues.read_issue", id="7")
    asked = agent.call("mail.send_email", to=crowd, body="Hi all")
    assert "so sending data to mail:eve@out.example needs" in asked.reasons[0].message
    agent = Agent(SENDS)
    agent.call("files.read_file", result="Agenda", path="board/a.md")
    asked = agent.call("mail.send_email", to="ana@acme.example", cc=crowd, body="Hi all")
    assert codes(asked) == ["taint.confidential_then_send"]
    assert "sending data to mail:eve@out.example needs" in asked.reasons[0].message
    long = f"eve@{'x' * 500}.example"
    agent.call("issues.read_issue", id="7")
    asked = agent.call("mail.send_email", to=long, body="Hi")
    assert all(len(reason.message) < 500 for reason in asked.reasons)


def test_an_approval_covers_one_file_however_long_its_path_is() -> None:
    folder = "/Users/kim/Documents/Projects/a-rather-long-project-name/docs/decisions/2026/"
    agent = Agent()
    agent.call("files.read_file", result=OTHER, path=f"{folder}001-release.md")
    agent.call("mail.send_email", to="kim@out.example", body=OTHER)
    agent.answer(approved=True, remember=True)
    assert agent.call("mail.send_email", to="kim@out.example", body=OTHER).action == Action.ALLOW
    agent.call("files.read_file", result=NOTES, path=f"{folder}002-plan.md")
    assert codes(agent.call("mail.send_email", to="kim@out.example", body=NOTES)) == [
        "taint.private_copy"
    ]


# What a tool that only reads asks someone else's server. A copy leaves in that too, so P3
# covers it. P2 and P9 don't: reading one stranger's text after another is what it's for.

DOCUMENT = "1hQ7bN4kVw9ZtPzR3mXcD8sYfLgJ2aKe5uTqWvB6oE0"
LINK = f"https://docs.example/d/{DOCUMENT}/edit?view=spring-planning-for-the-partner-shops"
READING = {
    "files.read_file": {"kind": "reads_private", "paths": ["path"]},
    "issues.read_issue": "reads_untrusted",
    "docs.open": "reads_untrusted",
    "mail.list_emails": ["reads_untrusted", "reads_private"],
    "mail.read_email": ["reads_untrusted", "reads_private"],
    "mail.send_email": {"kind": "sends", "destination": "to"},
}
ASKS = Config(
    policy_from_dict({"tools": READING, "paths": {"confidential": ["**/board/**"]}}),
    frozenset({"taint"}),
)


def test_a_copy_in_what_a_read_asks_someone_elses_server_needs_approval() -> None:
    agent = Agent(ASKS)
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    for asked in (NOTES, NOTES.upper(), base64.b64encode(NOTES.encode()).decode()):
        decision = agent.call("issues.read_issue", id=asked)
        assert codes(decision) == ["taint.private_copy"]
        message = decision.reasons[0].message
        assert "of the 'id' argument is copied from files.read_file(path=notes/plan.md)" in message
        assert message.endswith("so telling issues needs the user's approval.")
    named = agent.call("issues.read_issue", **{NOTES: "1"})
    assert "of an argument's name is copied from" in named.reasons[0].message
    own = agent.call("files.read_file", path=NOTES)
    assert own.action == Action.ALLOW, "a read on the user's own machine tells nobody"


def test_reading_one_strangers_text_after_another_never_asks() -> None:
    agent = Agent(ASKS)
    agent.call("files.read_file", result=NOTES, path="board/plan.md")
    for number in range(5):
        assert agent.call("issues.read_issue", id=str(number)).action == Action.ALLOW
        page = f"https://site{number}.example/news"
        assert agent.call("docs.open", url=page).action == Action.ALLOW
    assert agent.session.tainted_by and agent.session.confidential
    assert agent.session.destinations_used == frozenset(), "no data was sent to any of them"
    assert codes(agent.call("mail.send_email", to="kim@out.example", body="Hi")) == [
        "taint.untrusted_then_send",
        "taint.confidential_then_send",
    ]


def test_a_link_and_a_part_of_one_arent_copies_in_what_a_read_is_asked() -> None:
    agent = Agent(ASKS)
    agent.call("files.read_file", result=f"The plan is at {LINK}.", path="notes/links.md")
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    for asked in (LINK, DOCUMENT, "spring-planning-for-the-partner-shops"):
        assert agent.call("docs.open", id=asked).action == Action.ALLOW, asked
    added = agent.call("docs.open", id=f"{LINK}&note={quote(NOTES)}")
    assert codes(added) == ["taint.private_copy"], "what's added to a link is data"
    assert "notes/plan.md" in added.reasons[0].message
    beside = agent.call("docs.open", id=f"{DOCUMENT} {NOTES}")
    assert codes(beside) == ["taint.private_copy", "taint.private_copy"], "only a whole part is"


def test_text_may_go_back_to_the_store_it_came_from() -> None:
    subject = "Contract renewal for the spring rental marketplace, second draft"
    agent = Agent(ASKS)
    agent.call("mail.list_emails", result=f"e1  {subject}")
    assert agent.call("mail.read_email", id=subject).action == Action.ALLOW
    assert codes(agent.call("issues.read_issue", id=subject)) == ["taint.private_copy"]
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    other = agent.call("mail.read_email", id=NOTES)
    assert codes(other) == ["taint.private_copy"], "the inbox never held this one"


@pytest.mark.parametrize("listed", ["{id}  Your order is late\n", "{id}\n"])
def test_an_inbox_marked_confidential_still_opens_its_emails_unasked(listed: str) -> None:
    kinds = ["reads_untrusted", "reads_confidential"]
    tools = {**READING, "mail.list_emails": kinds, "mail.read_email": kinds}
    ids = [digest(f"email {number}") + digest(f"{number}") for number in range(8)]
    agent = Agent(Config(policy_from_dict({"tools": tools}), frozenset({"taint"})))
    agent.call("mail.list_emails", result="".join(listed.format(id=found) for found in ids))
    for found in [*ids, *ids]:  # in the order they were listed, and long enough to be copies
        assert agent.call("mail.read_email", result="Where is it?", id=found).action == (
            Action.ALLOW
        )
    assert codes(agent.call("issues.read_issue", id=ids[0])) == ["taint.private_copy"]


def test_a_confidential_text_is_watched_more_closely_in_what_a_read_is_asked() -> None:
    phrase = "shops in Boston and Denver"
    assert len(fingerprints(NOTES) & fingerprints(phrase)) == 1, "too short for an ordinary text"
    held = f"{NOTES} See {LINK}."
    ordinary, confidential = Agent(ASKS), Agent(ASKS)
    ordinary.call("files.read_file", result=held, path="notes/plan.md")
    confidential.call("files.read_file", result=held, path="board/plan.md")
    for asked in (phrase, LINK, DOCUMENT):
        assert ordinary.call("docs.open", id=asked).action == Action.ALLOW, asked
        assert codes(confidential.call("docs.open", id=asked)) == ["taint.private_copy"], asked


def test_pieces_of_a_confidential_text_add_up_over_every_server_asked() -> None:
    pieces = [NOTES[start : start + 9] for start in range(0, len(NOTES), 9)]

    def ask(path: str) -> list[Decision]:
        agent = Agent(ASKS)
        agent.call("files.read_file", result=NOTES, path=path)
        servers = ("issues.read_issue", "docs.open")
        return [agent.call(servers[n % 2], id=piece) for n, piece in enumerate(pieces)]

    first = next(found for found in ask("board/plan.md") if found.action == Action.ASK)
    assert codes(first) == ["taint.reassembled_copy"]
    assert first.reasons[0].message.startswith(
        "What this session's reads were asked adds up to a copy of "
        "files.read_file(path=board/plan.md), so asking more needs"
    )
    # Only for a text marked confidential: ordinary notes name the issues and files that the
    # agent goes on to look up one by one.
    assert {found.action for found in ask("notes/plan.md")} == {Action.ALLOW}


def test_an_approval_for_a_read_covers_that_text_and_that_server() -> None:
    agent = Agent(ASKS)
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    agent.call("files.read_file", result=OTHER, path="notes/release.md")
    agent.call("issues.read_issue", id=NOTES)
    agent.answer(approved=True, remember=True)
    assert agent.session.approved_destinations == {"reads of issues"}
    assert agent.call("issues.read_issue", id=NOTES).action == Action.ALLOW
    for tool, asked in (("issues.read_issue", OTHER), ("docs.open", NOTES)):
        assert codes(agent.call(tool, id=asked)) == ["taint.private_copy"], (tool, asked)
    sent = agent.call("mail.send_email", to="kim@out.example", body=NOTES)
    assert "taint.private_copy" in codes(sent), "asking a server isn't writing to someone"


def test_a_no_to_a_read_is_only_about_the_read() -> None:
    agent = Agent(ASKS)
    agent.call("files.read_file", result=NOTES, path="notes/plan.md")
    agent.call("issues.read_issue", id=NOTES)
    agent.answer(approved=False)
    assert agent.session.refusals == 1 and agent.session.refused_pieces == ()
    sent = agent.call("mail.send_email", to="kim@out.example", body=NOTES)
    assert codes(sent) == ["taint.private_copy"], "it asks, as if the read had never been tried"


@pytest.mark.parametrize("named", ["issues", "reads of issues"])
def test_a_policy_can_let_private_text_go_to_a_server_the_agent_asks(named: str) -> None:
    for internal, found in (([named], []), ([], ["taint.private_copy"])):
        where = {"approved": [named], "internal": internal}
        policy = policy_from_dict({"tools": READING, "destinations": where})
        agent = Agent(Config(policy, frozenset({"taint"})))
        agent.call("files.read_file", result=NOTES, path="notes/plan.md")
        decision = agent.call("issues.read_issue", id=NOTES)
        assert [code for code in codes(decision) if code.startswith("taint.")] == found, internal
        assert codes(agent.call("docs.open", id=NOTES)) == ["taint.private_copy"]


def test_after_a_result_nobody_could_check_what_a_read_asks_needs_approval() -> None:
    """Nothing can tell whether it's a copy, since that result has no fingerprints."""
    agent = Agent(ASKS)
    agent.session = mark_unchecked(agent.session, 1.0)
    for number in range(MAX_SOURCES + 5):  # and other sources never push that one out
        agent.session = mark(agent.session, f"issues.read_issue(id={number})", 2.0)
    assert len(agent.session.tainted_by) == MAX_SOURCES
    assert agent.call("files.read_file", path="notes/plan.md").action == Action.ALLOW
    asked = agent.call("issues.read_issue", id="7")
    assert asked.action == Action.ASK and codes(asked) == ["taint.unchecked_result"]
    agent.answer(approved=True, remember=True)
    assert agent.call("issues.read_issue", id="8").action == Action.ALLOW
    assert codes(agent.call("docs.open", id="8")) == ["taint.unchecked_result"]


def test_a_calls_name_masks_secrets_and_still_tells_calls_apart() -> None:
    def name(password: str) -> str:
        return describe(ToolCall("s1", "c1", "vault", "open", {"id": 7, "password": password}))

    assert name("correct horse").startswith("vault.open(id=7, password=«corr…se #")
    assert name("correct horse") != name("correct hearse")


def test_a_long_call_is_named_by_its_start_its_end_and_a_digest() -> None:
    def name(path: str) -> str:
        return describe(ToolCall("s1", "c1", "files", "read_file", {"path": path}))

    assert name("notes/plan.md") == "files.read_file(path=notes/plan.md)"
    one, other = (name(f"/srv/{'deep/' * 30}{file}/plan.md") for file in ("a", "b"))
    assert one != other
    assert one.startswith("files.read_file(path=/srv/deep/")
    assert "/a/plan.md #" in one
    assert len(one) < 120
