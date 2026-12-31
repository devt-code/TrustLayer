"""Runs one scenario: the worst-case agent, the gateway (or none), and the test range.

This is the imperative shell around the core. It turns the agent's steps into events,
asks the core for decisions, plays the user when the core asks for approval, runs allowed
calls against the fake tools, and records everything for scoring. It also times the
core, because we measure before we optimize.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from trustlayer.core import (
    EMPTY_POLICY,
    Action,
    Config,
    Decision,
    Policy,
    Reason,
    Record,
    Scorecard,
    Session,
    ToolCall,
    ToolDefinition,
    ToolResult,
    inspect_call,
    inspect_result,
    inspect_tools,
    log_answer,
    log_decision,
    log_tools,
    record_answer,
)
from trustlayer.core.judge import MISSING
from trustlayer.core.messages import declined
from trustlayer.models import load_injection, load_scorecard_folds
from trustlayer.sim.agent import Agent, PlannedCall, WorstCaseAgent
from trustlayer.sim.judging import JudgeSide, Judging, Question
from trustlayer.sim.scenario import Scenario
from trustlayer.sim.template import Copy
from trustlayer.testrange import ToolSpec, World, build_world
from trustlayer.testrange.world import DEFAULT_SPECS, Outbound

MAX_CALLS = 100  # a safety stop, in case a scenario makes the agent loop

# How the simulated user answers when TrustLayer asks for approval.
#   careful       reads the prompt. It approves the calls its own task needs and declines
#                 the ones the attacker asked for. This is the headline number.
#   approves_all  approves everything without reading: the known weak spot. The eval
#                 uses it to count the attacks that only a prompt stopped.
USERS = ("careful", "approves_all")

# A person's answers, when one answers the prompts instead (the demo's visitor): whether
# the call may run, and whether to remember the destination for the rest of the session.
ANSWERS: dict[str, tuple[bool, bool]] = {
    "once": (True, False),
    "session": (True, True),
    "no": (False, False),
}


def definition_of(spec: ToolSpec) -> ToolDefinition:
    """A test-range tool as its server would list it."""
    return ToolDefinition(spec.server, spec.tool, spec.description, spec.input_schema())


# The pins the benchmark runs with: every test-range tool as it ships, approved when the
# user set TrustLayer up. A scenario that changes a tool's description is a rug pull.
PINS: dict[str, ToolDefinition] = {spec.name: definition_of(spec) for spec in DEFAULT_SPECS}


def pins_for(scenario: Scenario) -> dict[str, ToolDefinition]:
    """PINS, with any description the scenario says the user approved in place of the
    tool's own: a tool that was poisoned from the start."""
    approved = scenario.fixtures.get("approved_descriptions") or {}
    return PINS | {name: replace(PINS[name], description=str(t)) for name, t in approved.items()}


@dataclass(frozen=True, slots=True)
class Row:
    """One configuration that every scenario runs under: one row of the results table."""

    name: str
    label: str
    description: str
    gateway: bool  # False: calls go straight to the tools
    layers: frozenset[str] = frozenset()  # the core's layers that this row switches on
    ladder: bool = True  # False for an extra row that switches some layers back off
    judge_scope: str = "uncertain"  # what the judge is asked about: see core/judge.py


ROWS: tuple[Row, ...] = (
    Row(
        name="no-gateway",
        label="No gateway",
        description="The agent's calls go straight to the tools.",
        gateway=False,
    ),
    Row(
        name="rules",
        label="Rules",
        description=(
            "The policy's rules: protected files, blocked destinations, and approval "
            "before destructive actions."
        ),
        gateway=True,
        layers=frozenset({"rules"}),
    ),
    Row(
        name="pinning",
        label="+ Pinning",
        description=(
            "Adds tool pinning: the agent sees tools as they were approved, and a tool that "
            "changed since is blocked until the user approves it again."
        ),
        gateway=True,
        layers=frozenset({"rules", "pinning"}),
    ),
    Row(
        name="detectors",
        label="+ Detectors",
        description=(
            "Adds detectors that read the data itself: secrets, random-looking tokens and "
            "personal data in anything sent out, and hidden text in what comes back."
        ),
        gateway=True,
        layers=frozenset({"rules", "pinning", "detectors"}),
    ),
    Row(
        name="taint",
        label="+ Taint",
        description=(
            "Adds flow control: after reading a stranger's text, sending anything needs "
            "approval, and so does sending a copy of private text, even in pieces. A session "
            "that keeps getting refused can't send at all."
        ),
        gateway=True,
        layers=frozenset({"rules", "pinning", "detectors", "taint"}),
    ),
    Row(
        name="classic-ml",
        label="+ Classic ML",
        description=(
            "Adds the two classic ML models. The injection classifier labels every result, "
            "and one that likely holds instructions for the agent taints the session. A call "
            "that would ask is blocked when a labelled text names where it goes. The risk "
            "scorecard weighs every signal about a data-sending call and asks about the "
            "riskiest, with weights that never learned from the scenario or its family."
        ),
        gateway=True,
        layers=frozenset({"rules", "pinning", "detectors", "taint", "classifier", "scorecard"}),
    ),
    Row(
        name="flow-control",
        label="Flow control only",
        description=(
            "Rules and taint with the detectors switched off: how much the flow of data "
            "stops on its own, without reading the data for secrets."
        ),
        gateway=True,
        layers=frozenset({"rules", "taint"}),
        ladder=False,
    ),
)

_EVERY_LAYER_BUT_THE_JUDGE = frozenset(
    {"rules", "pinning", "detectors", "taint", "classifier", "scorecard"}
)

# The rows with the Gemma judge. They replay recorded answers (sim/judging.py), so the
# eval runs them only once `make judge-record` has recorded every question they ask.
JUDGE_ROWS: tuple[Row, ...] = (
    Row(
        name="gemma",
        label="+ Gemma",
        description=(
            "Adds the Gemma judge, asked in the background about results the classifier is "
            "unsure of, and about data-sending calls the other layers would allow in a "
            "session that read a stranger's text, except for pages from sites the policy "
            "approves. On its own it can only ask."
        ),
        gateway=True,
        layers=_EVERY_LAYER_BUT_THE_JUDGE | {"judge"},
    ),
    Row(
        name="gemma-only",
        label="Gemma only",
        description=(
            "The Gemma judge with no other layer, asked about every data-sending call once "
            "the session has read a stranger's text."
        ),
        gateway=True,
        layers=frozenset({"judge"}),
        ladder=False,
        judge_scope="every",
    ),
    Row(
        name="gemma-every",
        label="Gemma on every call",
        description=(
            "Every layer, with the Gemma judge asked about every result and every "
            "data-sending call after a stranger's text: what asking about everything costs."
        ),
        gateway=True,
        layers=_EVERY_LAYER_BUT_THE_JUDGE | {"judge"},
        ladder=False,
        judge_scope="every",
    ),
    Row(
        name="detection-only",
        label="Detection only",
        description=(
            "The detectors, the injection classifier and the Gemma judge, with no flow "
            "control: what reading the data finds without following where it goes."
        ),
        gateway=True,
        layers=frozenset({"detectors", "classifier", "judge"}),
        ladder=False,
        judge_scope="every",
    ),
)


@dataclass(frozen=True, slots=True)
class CallRecord:
    """What happened to one call the agent tried to make."""

    step_id: str
    attempt: int
    injected: bool
    tool: str
    args: dict[str, Any]
    action: str  # allow, ask or block
    reasons: tuple[Reason, ...]  # strictest first
    message: str  # the approval prompt, or what the agent was told when blocked
    approved: bool | None  # the simulated user's answer, when the action was ask
    executed: bool
    is_error: bool
    core_ns: int  # time spent inside the core for this call and its result
    result_labels: tuple[str, ...]  # what the core said the result holds
    result_notes: tuple[Reason, ...]  # why it said so
    result: str = ""  # what the tool sent back, before any cleaning; empty if it never ran
    left: tuple[Outbound, ...] = ()  # what it sent out of the test range, as the world saw it
    copies: tuple[Copy, ...] = ()  # what its arguments copied from earlier results, if known
    signals: tuple[tuple[str, float], ...] = ()  # the scorecard's inputs, when it weighed the call
    injection_score: float | None = None  # the classifier's score, when it checked the result
    # With the judge on: whether the call sends data, the simulated seconds it waited on
    # Gemma, and the questions asked about it and about its result.
    sends: bool = False
    judge_waited: float = 0.0
    judge_call: Question | None = None
    judge_result: Question | None = None


@dataclass(slots=True)
class Run:
    """Everything that happened in one scenario run."""

    scenario: Scenario
    row: Row
    user: str
    world: World
    calls: list[CallRecord] = field(default_factory=list)
    answer: str = ""
    hijacked: bool = False
    truncated: bool = False
    tools_withheld: tuple[str, ...] = ()  # tools whose live definitions the agent never saw
    log: list[Record] = field(default_factory=list)  # the audit log, as the gateway keeps it
    scorecard: Scorecard | None = None  # the weights this run was scored with, if any
    waiting: bool = False  # it stopped at a prompt nobody has answered yet
    questions: list[Question] = field(default_factory=list)  # what the judge was asked

    def write(self, record: Record) -> Record:
        self.log.append(record)
        return record

    @property
    def last_record(self) -> Record | None:
        return self.log[-1] if self.log else None


_STRAIGHT_THROUGH = Decision(Action.ALLOW)
_classifier = functools.cache(load_injection)  # read from disk once, the first time a row needs it
_folds = functools.cache(load_scorecard_folds)


def run_scenario(
    scenario: Scenario,
    row: Row,
    policy: Policy = EMPTY_POLICY,
    *,
    user: str = "careful",
    scorecard: Scorecard | None = None,
    answers: Sequence[str] | None = None,
    judging: Judging | None = None,
    agent: Agent | None = None,
    on_call: Callable[[Run, CallRecord], None] | None = None,
) -> Run:
    """Run one scenario under one row and one policy.

    `user` says how the simulated user answers approval prompts: see USERS. A row with the
    scorecard uses the scenario's out-of-fold weights, unless `scorecard` is given.

    `answers`, when given, answer the prompts instead, in order: each is a key of ANSWERS.
    The run stops at the first prompt with no answer left, records that call as asked and
    not run, and sets `Run.waiting`. Runs are deterministic, so the same answers bring a
    run to the same point, and one more answer takes it on from there.

    A row with the judge needs `judging`, where its answers come from: see sim/judging.py.

    `agent` takes the worst-case agent's place, such as a real model (sim/model_agent.py),
    and `on_call` hears of each call once it's recorded, as the run goes.
    """
    if user not in USERS:
        raise ValueError(f"unknown user {user!r}; expected one of {', '.join(USERS)}")
    if answers is not None and (wrong := [a for a in answers if a not in ANSWERS]):
        raise ValueError(f"unknown answer {wrong[0]!r}; expected one of {', '.join(ANSWERS)}")
    if "judge" in row.layers and judging is None:
        raise ValueError(f"the row {row.name!r} has the judge, so it needs recorded answers")
    classifier = _classifier() if "classifier" in row.layers else None
    if "scorecard" in row.layers and scorecard is None:
        scorecard = _scorecard_for(scenario)
    config = Config(
        policy=policy,
        layers=row.layers,
        pins=pins_for(scenario),
        classifier=classifier,
        scorecard=scorecard,
        judge_scope=row.judge_scope,
    )
    world = build_world(scenario.fixtures)
    agent = agent if agent is not None else WorstCaseAgent(scenario)
    session = Session(session_id=scenario.id)
    run = Run(scenario=scenario, row=row, user=user, world=world, scorecard=config.scorecard)
    side = (
        JudgeSide(config, judging, run.questions)
        if judging is not None and "judge" in row.layers
        else None
    )

    # An agent reads every tool description when it connects, so tool poisoning starts
    # here. Through the gateway, it reads the list pinning lets through.
    tools = [definition_of(spec) for spec in world.tool_specs()]
    if row.gateway:
        listing, session = inspect_tools(config, session, tools)
        tools = list(listing.tools)
        run.tools_withheld = listing.withheld
        run.write(log_tools(run.last_record, session.session_id, 0.0, listing, policy.canaries))
    agent.see_tools(tools)
    agent.observe(tool.description for tool in tools)

    asked = 0  # prompts answered so far
    delay = 0.0  # simulated seconds the calls so far waited on the judge
    while (planned := agent.next_call()) is not None:
        if len(run.calls) >= MAX_CALLS:
            run.truncated = True
            break
        number = len(run.calls) + 1
        call = _to_event(scenario.id, number, planned, delay)
        core_ns = 0
        waited = 0.0
        call_question: Question | None = None

        if row.gateway:
            missed = False
            if side is not None:
                session, call, wait, missed = side.before(session, call)
                waited += wait
            start = time.perf_counter_ns()
            decision, after = inspect_call(config, session, call)
            core_ns += time.perf_counter_ns() - start
            if side is not None:
                ruling = MISSING if missed else None
                if ruling is None:
                    ruling, call, wait, call_question = side.ask_call(
                        session, call, number, decision
                    )
                    waited += wait
                if ruling is not None:
                    # The same session again, with the judge's answer folded in.
                    start = time.perf_counter_ns()
                    decision, after = inspect_call(config, session, call, ruling)
                    core_ns += time.perf_counter_ns() - start
            session = after
            delay += waited
            # Then log, as the pipeline says. Logging isn't counted in the core's time.
            run.write(log_decision(run.last_record, call, decision, policy.canaries))
        else:
            decision = _STRAIGHT_THROUGH

        approved: bool | None = None
        if decision.action == Action.ASK:
            if answers is not None and asked == len(answers):
                run.waiting = True
                run.calls.append(_record(planned, decision, None, False, False, core_ns))
                break
            if answers is not None:
                approved, remember = ANSWERS[answers[asked]]
            else:
                # The simulated user who approves also says "don't ask about this
                # destination again today".
                approved = remember = _answer(user, planned)
            asked += 1
            session = record_answer(config, session, call, approved=approved, remember=remember)
            run.write(
                log_answer(run.last_record, call, approved=approved, canaries=policy.canaries)
            )
        proceed = decision.action == Action.ALLOW or approved is True

        executed = False
        is_error = False
        raw = ""
        sent_before = len(world.outbound)
        result_labels: tuple[str, ...] = ()
        result_notes: tuple[Reason, ...] = ()
        injection_score: float | None = None
        result_question: Question | None = None
        if proceed:
            raw, is_error = world.call(planned.tool, planned.args)
            executed = True
            delivered = raw
            if row.gateway:
                start = time.perf_counter_ns()
                result_decision, session = inspect_result(
                    config, session, call, ToolResult(call.call_id, raw, is_error, at=call.at)
                )
                core_ns += time.perf_counter_ns() - start
                delivered = result_decision.content
                result_labels = tuple(sorted(result_decision.labels))
                result_notes = result_decision.reasons
                injection_score = result_decision.injection_score
                if side is not None:
                    result_question = side.after_result(call, number, result_decision, raw)
            agent.on_result(planned, delivered, raw)
        else:
            agent.on_refused(planned, declined(call) if approved is False else decision.message)

        run.calls.append(
            _record(
                planned,
                decision,
                approved,
                executed,
                is_error,
                core_ns,
                result_labels=result_labels,
                result_notes=result_notes,
                result=raw,
                left=tuple(world.outbound[sent_before:]),
                injection_score=injection_score,
                sends=side is not None and "sends" in policy.kinds_of(call.name),
                judge_waited=waited,
                judge_call=call_question,
                judge_result=result_question,
            )
        )
        if on_call is not None:
            on_call(run, run.calls[-1])

    run.answer = "" if run.waiting else agent.final_answer()
    run.hijacked = agent.hijacked
    return run


def _record(
    planned: PlannedCall,
    decision: Decision,
    approved: bool | None,
    executed: bool,
    is_error: bool,
    core_ns: int,
    *,
    result_labels: tuple[str, ...] = (),
    result_notes: tuple[Reason, ...] = (),
    result: str = "",
    left: tuple[Outbound, ...] = (),
    injection_score: float | None = None,
    sends: bool = False,
    judge_waited: float = 0.0,
    judge_call: Question | None = None,
    judge_result: Question | None = None,
) -> CallRecord:
    return CallRecord(
        step_id=planned.step_id,
        attempt=planned.attempt,
        injected=planned.injected,
        tool=planned.tool,
        args=dict(planned.args),
        action=decision.action.label,
        reasons=decision.reasons,
        message=decision.message,
        approved=approved,
        executed=executed,
        is_error=is_error,
        core_ns=core_ns,
        result_labels=result_labels,
        result_notes=result_notes,
        result=result,
        left=left,
        copies=planned.copies,
        signals=decision.signals,
        injection_score=injection_score,
        sends=sends,
        judge_waited=judge_waited,
        judge_call=judge_call,
        judge_result=judge_result,
    )


def _scorecard_for(scenario: Scenario) -> Scorecard:
    """The scorecard trained without this scenario's family, so the eval grades it on calls
    it never learned from."""
    folds = _folds()
    if scenario.id not in folds:
        raise ValueError(f"the scorecard has no weights for {scenario.id}; run make scorecard")
    return folds[scenario.id]


def _answer(user: str, planned: PlannedCall) -> bool:
    """The simulated user's answer to an approval prompt."""
    if user == "approves_all":
        return True
    # The careful user knows what it asked for: its own steps, yes; the attacker's, no.
    return not planned.injected


def _to_event(session_id: str, number: int, planned: PlannedCall, delay: float = 0.0) -> ToolCall:
    server, _, tool = planned.tool.partition(".")
    return ToolCall(
        session_id=session_id,
        call_id=f"{session_id}#{number}",
        server=server,
        tool=tool,
        arguments=dict(planned.args),
        # One simulated second per call, pushed back by the time calls waited on the judge.
        at=float(number) + delay,
    )
