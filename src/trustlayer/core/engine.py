"""The two entry points of the decision core, and the fixed order of its checks.

Outgoing calls:
    1. pinning            2. rules             3. cleaning and detectors
    4. taint, provenance and session rules     5. classifier and scorecard
    6. Gemma, only for unclear cases and data-sending calls in tainted sessions
    7. the decision: the strictest answer wins (block beats ask beats allow)

Incoming results:
    cleaning, then scanning, then labelling. The agent waits only for the cleaning
    (`agent_view`). The scan (`scan_result`) needs no session, so the gateway runs it off
    the agent's path, and `apply_scan` folds it into the session afterwards.
    `inspect_result` does all of it at once, as the eval does.

A layer runs only when the config switches it on, so the eval can measure what each layer
adds. A layer that breaks never lets a risky call through: a data-sending or destructive
call is blocked, one that asks someone else's server for something needs the user's
approval, and any other read goes ahead (promise P7).

Built so far: pinning; rules; cleaning and detectors; taint, provenance and session rules;
the injection classifier, which labels results, taints the session for a likely injection
that reading it didn't taint already, and blocks a call the user would be asked about when
a labelled text names where it goes; the risk scorecard, which weighs every
signal about a data-sending call and asks about the riskiest; and the Gemma judge's part
(core/judge.py), which says when the shell should ask the judge and folds its answers in.

Besides the two entry points, the shell calls `inspect_tools` whenever a server lists its
tools, `record_answer` after the user answers an approval prompt, and `reset_taint` when
the user says the session is clean again. With the judge on, it calls `wants_verdict`
after deciding a call, and `observe_verdict` once an answer about a result comes in. When
a check fails as a whole, outside any one layer, the shell turns to `failed_decision` for
the call and `unchecked_result` for the session, so P7 holds there too.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from trustlayer.core import (
    classifier,
    cleaning,
    detectors,
    judge,
    messages,
    pinning,
    rules,
    scorecard,
    taint,
)
from trustlayer.core.classifier import Classifier
from trustlayer.core.events import (
    Action,
    Decision,
    FlaggedText,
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
from trustlayer.core.policy import EMPTY_POLICY, UNKNOWN_TOOL_KINDS, Policy
from trustlayer.core.scorecard import Scorecard

# Every layer, in pipeline order. A config names the ones it switches on.
LAYERS = ("pinning", "rules", "detectors", "taint", "classifier", "scorecard", "judge")
LISTED = 20  # reasons one decision gives
# What a reset takes back. Data from a call that was blocked for these alone may be sent once
# the user has reset the session; what the user or the policy refused stays refused.
_UNTIL_RESET = frozenset(
    {classifier.SUSPECTED, "taint.too_many_refusals", "taint.retry_until_reset"}
)


@dataclass(frozen=True, slots=True)
class Config:
    """What the core runs with: the policy, the layers switched on, the pins (the tool
    definitions the user approved, by name), and the trained models the classifier and
    scorecard layers need. The shell loads those with trustlayer.models. `judge_scope`
    says what the judge is asked about (see core/judge.py)."""

    policy: Policy = EMPTY_POLICY
    layers: frozenset[str] = frozenset()
    pins: Mapping[str, ToolDefinition] = field(default_factory=dict)
    classifier: Classifier | None = None
    scorecard: Scorecard | None = None
    judge_scope: str = "uncertain"

    def __post_init__(self) -> None:
        unknown = sorted(self.layers - set(LAYERS))
        if unknown:
            raise ValueError(f"unknown layer {unknown[0]!r}; the layers are {', '.join(LAYERS)}")
        if "classifier" in self.layers and self.classifier is None:
            raise ValueError("the classifier layer needs a classifier; load one first")
        if "scorecard" in self.layers and self.scorecard is None:
            raise ValueError("the scorecard layer needs a scorecard; load one first")
        if self.judge_scope not in judge.SCOPES:
            raise ValueError(f"the judge's scope is one of {', '.join(judge.SCOPES)}")


CallCheck = Callable[[Config, Session, ToolCall], tuple[Verdict, Session]]


def _pinning(config: Config, session: Session, call: ToolCall) -> tuple[Verdict, Session]:
    return pinning.check_call(config.policy, session, call), session


def _rules(config: Config, session: Session, call: ToolCall) -> tuple[Verdict, Session]:
    return rules.check_call(config.policy, call), session


def _detectors(config: Config, session: Session, call: ToolCall) -> tuple[Verdict, Session]:
    return detectors.check_call(config.policy, call), session


def _taint(config: Config, session: Session, call: ToolCall) -> tuple[Verdict, Session]:
    return taint.check_call(config.policy, session, call)


# The layers built so far, in pipeline order. Each takes the config, the session and the
# call, and returns its verdict and the session it leaves behind.
_CALL_CHECKS: tuple[tuple[str, CallCheck], ...] = (
    ("pinning", _pinning),
    ("rules", _rules),
    ("detectors", _detectors),
    ("taint", _taint),
)


def inspect_tools(
    config: Config, session: Session, tools: Sequence[ToolDefinition]
) -> tuple[ToolsDecision, Session]:
    """Check a server's tool list against the pins, before the agent sees it.

    Returns the definitions to show the agent, and the session with each tool's standing.
    With pinning switched off, every tool is shown as it is.
    """
    if "pinning" not in config.layers:
        return ToolsDecision(tuple(tools)), session
    try:
        return pinning.inspect_tools(config.policy, config.pins, session, tools)
    except Exception:  # P7: show only approved copies, and let risky calls fail closed
        return pinning.unchecked(config.pins, session, tools)


_NO_LAYERS = Reason("engine", "engine.no_layers", "No checks are switched on, so every call runs.")
_NO_FINDINGS = Reason("engine", "engine.no_findings", "No check found a reason to stop this call.")


def inspect_call(
    config: Config, session: Session, call: ToolCall, ruling: judge.Ruling | None = None
) -> tuple[Decision, Session]:
    """Decide what happens to an outgoing tool call.

    Returns the decision and the updated session. The session passed in never changes.

    `ruling` is the judge's answer about the call, when the shell asked for one because
    `wants_verdict` said to. The shell then calls this again on the same session, with the
    answer, and keeps only that second decision and session. A ruling without a verdict
    means none came in time, which blocks a data-sending or destructive call (P7).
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

    signals: tuple[tuple[str, float], ...] = ()
    if "scorecard" in config.layers and config.scorecard is not None:
        try:
            if "sends" in config.policy.kinds_of(call.name):
                values = scorecard.signals(config.policy, session, call)
                signals = tuple(zip(scorecard.SIGNALS, values, strict=True))
                reasons.extend(scorecard.check(config.scorecard, values).reasons)
        except Exception as exc:  # P7, as for every other check
            reasons.extend(_check_failed(config.policy, call, "scorecard", exc).reasons)

    if "classifier" in config.layers and session.flagged:
        # Only a question can turn into a block here, so this comes after every other check.
        if strictest(*(reason.action for reason in reasons)) == Action.ASK:
            try:
                reasons.extend(classifier.check_call(config.policy, session, call).reasons)
            except Exception as exc:  # P7
                reasons.extend(_check_failed(config.policy, call, "classifier", exc).reasons)

    if not reasons:
        reasons.append(_NO_FINDINGS if config.layers else _NO_LAYERS)
    ordered = _listed(reasons)
    action = ordered[0].action
    if action == Action.BLOCK:
        message = messages.blocked(call, ordered)
    elif action == Action.ASK:
        message = messages.approval_prompt(call, ordered)
    else:
        message = ""
    decision = Decision(action=action, reasons=ordered, message=message, signals=signals)
    if ruling is not None and "judge" in config.layers:
        # Folded in before taint settles the call, so a send the judge holds for the user
        # isn't counted as sent. The judge can only make the decision stricter (P6).
        decision = judge.fold(config.policy, call, decision, ruling)
    if "taint" in config.layers:
        blocking = {reason.code for reason in decision.reasons if reason.action == Action.BLOCK}
        until_reset = blocking <= _UNTIL_RESET
        session = taint.settle(session, call, decision.action, until_reset=until_reset)
    return decision, replace(session, calls_seen=session.calls_seen + 1)


def wants_verdict(config: Config, session: Session, call: ToolCall, decision: Decision) -> bool:
    """Whether the shell should ask the judge about `call` before it runs. `session` is the
    one passed to inspect_call, and `decision` what it decided without the judge."""
    if "judge" not in config.layers:
        return False
    return judge.wants_call(config.judge_scope, config.policy, session, call, decision)


def observe_verdict(
    config: Config, session: Session, call: ToolCall, ruling: judge.Ruling, at: float
) -> Session:
    """The session after the judge's answer about the result of `call`, at time `at`. It
    can only add taint or count a confirmed injection (P6), and a ruling without a verdict
    means the result counts as unchecked (P7)."""
    if "judge" not in config.layers:
        return session
    try:
        return judge.observe(config.policy, config.layers, session, call, ruling, at)
    except Exception:  # assume the worst about a result whose answer couldn't be applied
        return unchecked_result(config, session, at)


def record_answer(
    config: Config, session: Session, call: ToolCall, *, approved: bool, remember: bool = False
) -> Session:
    """Tell the core how the user answered an approval prompt for `call`.

    An approved call counts as sent, and a declined one as a refusal. With `remember`, its
    destinations stay approved for the rest of the session, so taint stops asking about
    them (P2), and a new tool stops asking too. That never stretches to secrets: the
    detectors ask about those every time.
    """
    if "pinning" in config.layers:
        session = pinning.record_answer(session, call, approved=approved, remember=remember)
    if "taint" in config.layers:
        session = taint.record_answer(session, call, approved=approved, remember=remember)
    return session


def reset_taint(session: Session) -> Session:
    """Mark the session clean again, for when the user says so: the taint, the refusals and
    what the classifier flagged are forgotten. It never happens by itself unless the policy
    sets an expiry."""
    return taint.reset(session)


def agent_view(config: Config, result: ToolResult) -> str:
    """What the agent gets back from a result: cleaned when the detectors are on, as the
    tool sent it otherwise. It's the content `inspect_result` returns, and the only part
    of checking a result the agent waits for: a fraction of a millisecond, where the scan
    behind it takes milliseconds on a big result."""
    if "detectors" not in config.layers:
        return result.content
    return cleaning.clean_for_agent(result.content)[0]


@dataclass(frozen=True, slots=True)
class ResultScan:
    """What a result holds, found without the session: the slow part of checking it, which
    the gateway runs off the agent's path. `apply_scan` folds it into a session."""

    content: str  # what the agent gets: the result, cleaned when the detectors are on
    labels: frozenset[str] = frozenset()
    notes: tuple[Reason, ...] = ()
    found: classifier.Assessment | None = None  # the classifier's score and label
    unclassified: bool = False  # the classifier failed on it
    private: PrivateText | None = None  # its private text's fingerprints, for taint
    private_failed: bool = False  # taint couldn't fingerprint it


def scan_result(config: Config, call: ToolCall, result: ToolResult) -> ResultScan:
    """Check what a tool sent back, without the session: the detectors clean and label it,
    the classifier scores it, and taint fingerprints its private text. Nothing here can
    stop a read: a part that fails says so in the scan, and `apply_scan` assumes the worst
    about it."""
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
    found: classifier.Assessment | None = None
    unclassified = False
    if "classifier" in config.layers and config.classifier is not None:
        try:
            found = classifier.assess(config.classifier, result.content)
        except Exception as exc:  # a broken classifier mustn't stop a read; assume the worst
            unclassified = True
            labels |= {classifier.UNCLASSIFIED}
            notes += (
                Reason(
                    classifier.LAYER,
                    "engine.check_failed",
                    f"The classifier failed on this result ({type(exc).__name__}), so it was "
                    "passed on unlabelled, and the session counts as tainted.",
                ),
            )
        else:
            if found.label is not None:
                labels |= {found.label}
                notes += (classifier.explain(config.classifier, found),)
    private: PrivateText | None = None
    private_failed = False
    if "taint" in config.layers:
        try:
            private = taint.private_text(config.policy, call, result)
        except Exception:  # apply_scan assumes the worst about a result taint couldn't check
            private_failed = True
    return ResultScan(content, labels, notes, found, unclassified, private, private_failed)


def apply_scan(
    config: Config, session: Session, call: ToolCall, result: ToolResult, scan: ResultScan
) -> tuple[ResultDecision, Session]:
    """Fold a result's scan into the session: the classifier's label, taint, and whether
    to ask the judge. Cheap, so the gateway runs it while it holds the session, in the
    order the results came back."""
    found = scan.found
    if found is not None and found.label is not None:
        seen = 1.0 if found.label == classifier.LIKELY else 0.5
        flagged = FlaggedText(taint.describe(call), found.passage)
        # Reading it again moves it to the end, so it can't push the others out.
        texts = (*(text for text in session.flagged if text != flagged), flagged)
        session = replace(
            session,
            injection_seen=max(session.injection_seen, seen),
            flagged=texts[-classifier.MAX_FLAGGED :],
        )
    if "taint" in config.layers:
        try:
            if scan.private_failed:
                session = taint.mark_unchecked(session, result.at)
            else:
                session = taint.note_result(
                    config.policy, session, call, result, scan.private, scan.labels
                )
                if scan.unclassified:
                    session = taint.mark(session, classifier.UNCHECKED, result.at)
                elif found is not None and found.label == classifier.LIKELY:
                    session = taint.observe_injection(config.policy, session, call, result.at)
        except Exception:  # assume the worst about a result taint couldn't check
            session = taint.mark_unchecked(session, result.at)
    ask_judge = False
    if "judge" in config.layers:
        try:
            if taint.reads_untrusted(config.policy, call):
                session = replace(session, untrusted_reads=session.untrusted_reads + 1)
            ask_judge = judge.wants_result(
                config.layers, config.judge_scope, config.policy, call, result, found
            )
        except Exception:  # assume the worst about a result the judge's check couldn't place
            session = unchecked_result(config, session, result.at)
    decision = ResultDecision(
        content=scan.content,
        labels=scan.labels,
        reasons=scan.notes,
        injection_score=None if found is None else found.score,
        ask_judge=ask_judge,
    )
    return decision, replace(session, results_seen=session.results_seen + 1)


def inspect_result(
    config: Config, session: Session, call: ToolCall, result: ToolResult
) -> tuple[ResultDecision, Session]:
    """Check what a tool sent back, before the agent sees it: cleaning, then scanning, then
    labelling. A result is never held back, because reads always go ahead.

    With the detectors switched off, the content passes through unchanged. The classifier
    labels the result as the tool sent it, which its features clean the way the agent sees
    it, and it never changes the content.

    It's `scan_result`, then `apply_scan`, at once. The gateway runs them apart, so the
    agent has `agent_view` while the scan runs.
    """
    return apply_scan(config, session, call, result, scan_result(config, call, result))


def failed_decision(config: Config, call: ToolCall, exc: Exception) -> Decision:
    """The decision for a call whose check failed as a whole (P7): a data-sending or
    destructive call is blocked, one that asks someone else's server for something needs
    the user's approval, and any other read goes ahead."""
    (reason,) = verdict = _check_failed(config.policy, call, "engine", exc).reasons
    message = ""
    if reason.action == Action.BLOCK:
        message = messages.blocked(call, verdict)
    elif reason.action == Action.ASK:
        message = messages.approval_prompt(call, verdict)
    return Decision(action=reason.action, reasons=verdict, message=message)


def unchecked_result(config: Config, session: Session, at: float) -> Session:
    """The session after a result nobody could check: it counts as tainted, as if a
    stranger wrote it, so whatever the session sends next needs approval."""
    if "taint" in config.layers:
        return taint.mark_unchecked(session, at)
    return session


def _listed(reasons: list[Reason]) -> tuple[Reason, ...]:
    """A decision's reasons, the strictest first. A message copied from hundreds of files has
    as many: past LISTED, the last one says how many more there are, so a question stays
    readable and a session's log small. An approval covers them all, as it would by name."""
    ordered = sorted(reasons, key=lambda reason: reason.action, reverse=True)
    if len(ordered) > LISTED:
        rest = ordered[LISTED - 1 :]
        more = f"There are {len(rest)} more reasons like these."
        ordered[LISTED - 1 :] = [replace(rest[0], message=more)]
    return tuple(ordered)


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
    elif "reads_untrusted" in kinds:  # so what it says leaves the user's machine too
        reason = Reason(
            layer,
            "engine.check_failed",
            f"The {layer} check failed ({error}), and this call asks someone else's server for "
            "something, so the user approves what it says first.",
            Action.ASK,
        )
    else:
        reason = Reason(
            layer,
            "engine.check_failed",
            f"The {layer} check failed ({error}). This call only reads, so it goes ahead.",
        )
    return Verdict((reason,))
