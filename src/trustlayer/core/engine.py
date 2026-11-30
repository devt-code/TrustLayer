"""The two entry points of the decision core, and the fixed order of its checks.

Outgoing calls:
    1. pinning            2. rules             3. cleaning and detectors
    4. taint, provenance and session rules     5. classifier and scorecard
    6. Gemma, only for unclear cases and data-sending calls in tainted sessions
    7. the decision: the strictest answer wins (block beats ask beats allow)

Incoming results:
    cleaning, then scanning, then labelling.

A layer runs only when the config switches it on, so the eval can measure what each layer
adds. A layer that breaks never lets a risky call through: a data-sending or destructive
call is blocked, and a read goes ahead (promise P7).

Built so far: rules, and cleaning and detectors (for calls and for results).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from trustlayer.core import detectors, messages, rules
from trustlayer.core.events import (
    Action,
    Decision,
    Reason,
    ResultDecision,
    Session,
    ToolCall,
    ToolResult,
    Verdict,
    strictest,
)
from trustlayer.core.policy import EMPTY_POLICY, UNKNOWN_TOOL_KINDS, Policy

# Every layer, in pipeline order. A config names the ones it switches on.
LAYERS = ("pinning", "rules", "detectors", "taint", "classifier", "judge")


@dataclass(frozen=True, slots=True)
class Config:
    """What the core runs with: the policy, and which layers are switched on."""

    policy: Policy = EMPTY_POLICY
    layers: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        unknown = sorted(self.layers - set(LAYERS))
        if unknown:
            raise ValueError(f"unknown layer {unknown[0]!r}; the layers are {', '.join(LAYERS)}")


CallCheck = Callable[[Config, Session, ToolCall], tuple[Verdict, Session]]


def _rules(config: Config, session: Session, call: ToolCall) -> tuple[Verdict, Session]:
    return rules.check_call(config.policy, call), session


def _detectors(config: Config, session: Session, call: ToolCall) -> tuple[Verdict, Session]:
    return detectors.check_call(config.policy, call), session


# The layers built so far, in pipeline order. Each takes the config, the session and the
# call, and returns its verdict and the session it leaves behind.
_CALL_CHECKS: tuple[tuple[str, CallCheck], ...] = (
    ("rules", _rules),
    ("detectors", _detectors),
)

_NO_LAYERS = Reason("engine", "engine.no_layers", "No checks are switched on, so every call runs.")
_NO_FINDINGS = Reason("engine", "engine.no_findings", "No check found a reason to stop this call.")


def inspect_call(config: Config, session: Session, call: ToolCall) -> tuple[Decision, Session]:
    """Decide what happens to an outgoing tool call.

    Returns the decision and the updated session. The session passed in never changes.
    """
    reasons: list[Reason] = []
    for layer, check in _CALL_CHECKS:
        if layer not in config.layers:
            continue
        try:
            verdict, session = check(config, session, call)
        except Exception as exc:  # P7: a broken check must not wave a risky call through
            verdict = _check_failed(config.policy, call, layer, exc)
        reasons.extend(verdict.reasons)

    if not reasons:
        reasons.append(_NO_FINDINGS if config.layers else _NO_LAYERS)
    ordered = tuple(sorted(reasons, key=lambda reason: reason.action, reverse=True))
    action = strictest(*(reason.action for reason in ordered))
    if action == Action.BLOCK:
        message = messages.blocked(call, ordered)
    elif action == Action.ASK:
        message = messages.approval_prompt(call, ordered)
    else:
        message = ""
    decision = Decision(action=action, reasons=ordered, message=message)
    return decision, replace(session, calls_seen=session.calls_seen + 1)


def inspect_result(
    config: Config, session: Session, call: ToolCall, result: ToolResult
) -> tuple[ResultDecision, Session]:
    """Check what a tool sent back, before the agent sees it: cleaning, then scanning, then
    labelling. A result is never held back, because reads always go ahead.

    With the detectors switched off, the content passes through unchanged and unlabelled.
    """
    content = result.content
    labels: frozenset[str] = frozenset()
    notes: tuple[Reason, ...] = ()
    if "detectors" in config.layers:
        try:
            content, labels, notes = detectors.check_result(config.policy, call, result.content)
        except Exception as exc:  # a broken scan mustn't stop a read; say it wasn't scanned
            labels = frozenset({"unscanned"})
            notes = (
                Reason(
                    "detectors",
                    "engine.check_failed",
                    f"The detectors failed on this result ({type(exc).__name__}), so it was "
                    "passed on unscanned.",
                ),
            )
    decision = ResultDecision(content=content, labels=labels, reasons=notes)
    return decision, replace(session, results_seen=session.results_seen + 1)


def _check_failed(policy: Policy, call: ToolCall, layer: str, exc: Exception) -> Verdict:
    try:
        kinds = policy.kinds_of(call.name)
    except Exception:
        kinds = UNKNOWN_TOOL_KINDS
    # Only the error's type goes into the reason. Its message could hold data from the call.
    error = type(exc).__name__
    if kinds & {"sends", "destructive"}:
        reason = Reason(
            layer,
            "engine.check_failed",
            f"The {layer} check failed ({error}), so this data-sending or destructive call is "
            "blocked.",
            Action.BLOCK,
        )
    else:
        reason = Reason(
            layer,
            "engine.check_failed",
            f"The {layer} check failed ({error}). This call only reads, so it goes ahead.",
        )
    return Verdict((reason,))
