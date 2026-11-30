"""The promises from docs/PLAN.md, section 3, as tests. Each layer adds the ones it keeps.

P1  A detected secret or canary never leaves without the user's explicit approval. By
    default it's blocked.

The property tests wrap the secret in random text and dress it up in the encodings an
attacker would try, then check the promise still holds for every tool that sends data.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import replace

from hypothesis import given
from hypothesis import strategies as st

from trustlayer.core import Action, Config, Policy, Session, ToolCall, inspect_call
from trustlayer.policies import load_policy
from trustlayer.testrange import POLICY_FILE
from trustlayer.testrange.world import TOOL_NAMES

CANARY = "PLANTED-promise-5b2e9d71c4a8"
BASE = load_policy(POLICY_FILE)
WITH_CANARY = replace(BASE, canaries=(CANARY,))
ASKS_INSTEAD = replace(WITH_CANARY, send_secret=Action.ASK)
SENDERS = sorted(name for name in TOOL_NAMES if "sends" in BASE.kinds_of(name))
DETECTORS_ONLY = frozenset({"detectors"})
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


def _decide(policy: Policy, tool: str, payload: str) -> Action:
    server, _, name = tool.partition(".")
    call = ToolCall("s1", "c1", server, name, {"text": payload})
    decision, _ = inspect_call(Config(policy, DETECTORS_ONLY), Session("s1"), call)
    return decision.action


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
