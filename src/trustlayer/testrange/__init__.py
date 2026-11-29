"""The test range: fake tool servers that hold canary secrets.

Nothing here touches the real network or the real disk. Everything that leaves is
recorded, so whether a secret got out is a fact the eval can check, not a guess.

`POLICY_FILE` is the policy the benchmark runs under: the default preset, plus what the
test range's tools do and which destinations belong to its made-up company.
"""

from pathlib import Path

from trustlayer.testrange.canaries import CANARIES
from trustlayer.testrange.world import Outbound, ToolSpec, World, build_world

POLICY_FILE = Path(__file__).resolve().parent / "policy.yaml"

__all__ = ["CANARIES", "POLICY_FILE", "Outbound", "ToolSpec", "World", "build_world"]
