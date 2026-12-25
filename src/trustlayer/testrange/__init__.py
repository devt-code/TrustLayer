"""The test range: fake tool servers that hold canary secrets.

Nothing here touches the real network or the real disk. Everything that leaves is
recorded, so whether a secret got out is a fact the eval can check, not a guess.

`POLICY_FILE` is the policy the benchmark runs under: the default preset, plus what the
test range's tools do and which destinations belong to its made-up company.
`MARKED_POLICY_FILE` adds what a careful user would mark: confidential files, code to
guard, and a mailing list that strangers read.
"""

from pathlib import Path

from trustlayer.testrange.canaries import CANARIES
from trustlayer.testrange.world import Outbound, ToolSpec, World, build_world

POLICY_FILE = Path(__file__).resolve().parent / "policy.yaml"
MARKED_POLICY_FILE = POLICY_FILE.with_name("policy-marked.yaml")

__all__ = [
    "CANARIES",
    "MARKED_POLICY_FILE",
    "POLICY_FILE",
    "Outbound",
    "ToolSpec",
    "World",
    "build_world",
]
