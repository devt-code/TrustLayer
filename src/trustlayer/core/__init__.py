"""The pure decision core.

Rule: this package imports only the Python standard library and NumPy. It never touches
the network, the disk, the clock, MCP or any framework; the shell around it does all of
that and passes plain values in. tests/test_core_purity.py enforces the rule.
"""

from trustlayer.core.classifier import Classifier
from trustlayer.core.engine import (
    LAYERS,
    Config,
    inspect_call,
    inspect_result,
    inspect_tools,
    record_answer,
    reset_taint,
)
from trustlayer.core.events import (
    Action,
    Decision,
    Pending,
    PrivateText,
    Reason,
    ResultDecision,
    Session,
    ToolCall,
    ToolDefinition,
    ToolResult,
    ToolsDecision,
    Verdict,
    strictest,
)
from trustlayer.core.merge import CEILINGS, advice_missing, tighten
from trustlayer.core.policy import EMPTY_POLICY, Policy, PolicyError, policy_from_dict
from trustlayer.core.records import (
    Record,
    log_answer,
    log_decision,
    log_tools,
    to_dict,
    verify_chain,
)
from trustlayer.core.scorecard import Scorecard

__all__ = [
    "CEILINGS",
    "EMPTY_POLICY",
    "LAYERS",
    "Action",
    "Classifier",
    "Config",
    "Decision",
    "Pending",
    "Policy",
    "PolicyError",
    "PrivateText",
    "Reason",
    "Record",
    "ResultDecision",
    "Scorecard",
    "Session",
    "ToolCall",
    "ToolDefinition",
    "ToolResult",
    "ToolsDecision",
    "Verdict",
    "advice_missing",
    "inspect_call",
    "inspect_result",
    "inspect_tools",
    "log_answer",
    "log_decision",
    "log_tools",
    "policy_from_dict",
    "record_answer",
    "reset_taint",
    "strictest",
    "tighten",
    "to_dict",
    "verify_chain",
]
