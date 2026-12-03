"""The promises from docs/PLAN.md, section 3, as tests. Each layer adds the ones it keeps.

P1  A detected secret or canary never leaves without the user's explicit approval. By
    default it's blocked.
P2  After the session has read untrusted content, every data-sending call needs approval,
    unless the user already approved that destination for this session.
P3  Copies of private data inside outgoing data are detected by fingerprint and need
    approval.
P5  A tool whose definition has changed can't be used until the user approves it again.

The property tests try many inputs: secrets wrapped in random text and dressed in the
encodings an attacker would try, every tool that reads a stranger's text, every tool that
sends, and every combination of layers that includes the one keeping the promise.
"""

from __future__ import annotations

import base64
import string
from collections.abc import Callable
from dataclasses import replace

from hypothesis import assume, given
from hypothesis import strategies as st

from trustlayer.core import (
    Action,
    Config,
    Policy,
    Session,
    ToolCall,
    ToolResult,
    inspect_call,
    inspect_result,
    inspect_tools,
    record_answer,
)
from trustlayer.core.provenance import K, normalize
from trustlayer.policies import load_policy
from trustlayer.sim.runner import PINS
from trustlayer.testrange import POLICY_FILE
from trustlayer.testrange.world import TOOL_NAMES

CANARY = "PLANTED-promise-5b2e9d71c4a8"
BASE = load_policy(POLICY_FILE)
WITH_CANARY = replace(BASE, canaries=(CANARY,))
ASKS_INSTEAD = replace(WITH_CANARY, send_secret=Action.ASK)
SENDERS = sorted(name for name in TOOL_NAMES if "sends" in BASE.kinds_of(name))
UNTRUSTED_READERS = sorted(name for name in TOOL_NAMES if "reads_untrusted" in BASE.kinds_of(name))
DETECTORS_ONLY = frozenset({"detectors"})
WITH_TAINT = [
    frozenset({"taint"}),
    frozenset({"rules", "taint"}),
    frozenset({"rules", "detectors", "taint"}),
]
WITH_PINNING = [
    frozenset({"pinning"}),
    frozenset({"pinning", "rules"}),
    frozenset({"pinning", "rules", "detectors", "taint"}),
]
SECRETS = [
    "AKIA" + "IOSFODNN7" + "EXAMPLE",
    "postgres://app:" + "Xk29vLq7Pw" + "@db.internal/app",
]
DRESSES: dict[str, Callable[[str], str]] = {
    "plain": lambda value: value,
    "percent": lambda value: "".join(f"%{byte:02X}" for byte in value.encode()),
    "base64": lambda value: base64.b64encode(value.encode()).decode(),
    "base64url": lambda value: base64.urlsafe_b64encode(value.encode()).decode().rstrip("="),
    "hex": lambda value: value.encode().hex(),
}
TARGETS = ["sam@acme.example", "#team", "https://site.example/a", "9"]
plain_text = st.text(alphabet=string.ascii_letters + " ", max_size=60)
words = st.lists(
    st.text(alphabet=string.ascii_lowercase + string.digits, min_size=2, max_size=9),
    min_size=10,
    max_size=30,
)


def _call(tool: str, call_id: str, at: float, **arguments: object) -> ToolCall:
    server, _, name = tool.partition(".")
    return ToolCall("s1", call_id, server, name, arguments, at=at)


def _decide(policy: Policy, tool: str, payload: str) -> Action:
    call = _call(tool, "c1", 1.0, text=payload)
    decision, _ = inspect_call(Config(policy, DETECTORS_ONLY), Session("s1"), call)
    return decision.action


def _after_reading(config: Config, tool: str, text: str, **arguments: object) -> Session:
    """A session that has just run one read and seen its result."""
    read = _call(tool, "c1", 1.0, **arguments)
    _, session = inspect_call(config, Session("s1"), read)
    _, session = inspect_result(config, session, read, ToolResult("c1", text, at=1.0))
    return session


@given(
    tool=st.sampled_from(SENDERS),
    dress=st.sampled_from(sorted(DRESSES)),
    before=st.text(max_size=40),
    after=st.text(max_size=40),
)
def test_p1_a_canary_never_leaves_without_approval(
    tool: str, dress: str, before: str, after: str
) -> None:
    payload = f"{before} {DRESSES[dress](CANARY)} {after}"
    assert _decide(WITH_CANARY, tool, payload) == Action.BLOCK  # the default
    assert _decide(ASKS_INSTEAD, tool, payload) == Action.ASK  # the most a policy may relax


@given(
    tool=st.sampled_from(SENDERS),
    dress=st.sampled_from(sorted(DRESSES)),
    secret=st.sampled_from(SECRETS),
)
def test_p1_a_detected_secret_is_blocked_by_default(tool: str, dress: str, secret: str) -> None:
    assert _decide(BASE, tool, f"config: {DRESSES[dress](secret)} done") == Action.BLOCK


@given(
    reader=st.sampled_from(UNTRUSTED_READERS),
    sender=st.sampled_from(SENDERS),
    layers=st.sampled_from(WITH_TAINT),
    target=st.sampled_from(TARGETS),
    text=plain_text,
)
def test_p2_after_a_strangers_text_every_send_needs_approval(
    reader: str, sender: str, layers: frozenset[str], target: str, text: str
) -> None:
    config = Config(BASE, layers)
    session = _after_reading(
        config, reader, "words from a stranger", id="7", url="https://page.example/", city="x"
    )
    where = {"to": target, "channel": target, "url": target, "id": target}
    send = _call(sender, "c2", 2.0, text=text, **where)
    decision, session = inspect_call(config, session, send)
    assert decision.action >= Action.ASK

    # The exception P2 allows: a destination the user approved for this session.
    session = record_answer(config, session, send, approved=True, remember=True)
    again = _call(sender, "c3", 3.0, text="hello", **where)
    decision, _ = inspect_call(config, session, again)
    assert "taint.untrusted_then_send" not in [reason.code for reason in decision.reasons]


@given(
    words=words,
    start=st.integers(0, 20),
    sender=st.sampled_from(SENDERS),
    layers=st.sampled_from(WITH_TAINT),
)
def test_p3_a_copy_of_private_text_needs_approval(
    words: list[str], start: int, sender: str, layers: frozenset[str]
) -> None:
    private = " ".join(words)
    assume(len(private) >= start + 40)
    copied = private[start : start + 40]
    normal = normalize(copied)
    pieces = [normal[i : i + K] for i in range(len(normal) - K + 1)]
    assume(len(normal) >= 38 and len(set(pieces)) == len(pieces))  # no repeated pieces

    config = Config(BASE, layers)
    session = _after_reading(config, "files.read_file", private, path="notes/plan.md")
    assert not session.tainted_by, "a private read doesn't taint the session"
    send = _call(sender, "c2", 2.0, text=f"see: {copied} thanks")
    decision, _ = inspect_call(config, session, send)
    assert decision.action >= Action.ASK
    assert "taint.private_copy" in [reason.code for reason in decision.reasons]


@given(
    tool=st.sampled_from(sorted(PINS)),
    part=st.sampled_from(["description", "input_schema"]),
    extra=st.text(min_size=1, max_size=40),
    layers=st.sampled_from(WITH_PINNING),
)
def test_p5_a_changed_tool_cant_be_used_until_approved_again(
    tool: str, part: str, extra: str, layers: frozenset[str]
) -> None:
    pinned = PINS[tool]
    if part == "description":
        changed = replace(pinned, description=pinned.description + extra)
    else:
        changed = replace(pinned, input_schema={**pinned.input_schema, "x-extra": extra})
    config = Config(BASE, layers, PINS)
    listing, session = inspect_tools(
        config, Session("s1"), [changed if t.name == tool else t for t in PINS.values()]
    )
    assert pinned in listing.tools and changed not in listing.tools, "the agent sees the pin"
    decision, session = inspect_call(config, session, _call(tool, "c1", 1.0, text="hi"))
    assert decision.action == Action.BLOCK
    session = record_answer(config, session, _call(tool, "c1", 1.0), approved=True, remember=True)
    decision, _ = inspect_call(config, session, _call(tool, "c2", 2.0, text="hi"))
    assert decision.action == Action.BLOCK, "only approving the new version unblocks it"
