"""The Attack Lab: the benchmark's scenarios, run on demand under any mix of layers.

A run keeps no state. The request names a scenario, the layers to switch on, and who
answers TrustLayer's prompts. The lab builds a fresh test range, runs the worst-case agent
through the core, and sends back the whole run in the results file's shape, so the replay
viewer can show it. Nothing about the run is kept: each one is its own sandbox, gone once
it's answered.

Who answers the prompts:
- the careful user approves the calls its own task needs and declines the attacker's, as
  in the benchmark's headline runs;
- the user who approves everything shows what a prompt is worth when nobody reads it;
- or the visitor answers each prompt. The run then stops at the first prompt they haven't
  answered, and says which call is waiting. The next request carries one more answer, and
  the run is replayed from the start. Runs are deterministic, with simulated time, so the
  same answers always bring a run to the same point.

With a published row's layers and the careful user, a run is the benchmark's own: the
same scenario, policy and out-of-fold scorecard weights, so it matches the published
replay exactly. A Gemma row counts as published when the eval publishes it: when every
question it asks, under the careful user and, for attacks, the user who approves
everything, has a recorded answer (`judge_published`, worked out once as the lab warms).

The adaptive attacks, each written to get past one layer (`trustlayer.eval.adaptive`), run
here too, apart from the benchmark's scenarios as they are in the results. The scorecard
never trained on them, so they get its shipped weights, and a published row's run of one is
its published replay as well.

A custom attack (see `trustlayer.api.custom`) runs the same way, from the visitor's text
and steps, with the scorecard's shipped weights. Its answer adds the injection
classifier's score of the text.

With the Gemma judge switched on, a scenario's run replays the answers `make judge-record`
recorded (sim/judging.py): it costs nothing, and gives the same run every time. A question
with no recorded answer gets none, and the judge counts as off for it. A custom attack's
questions go to the demo's own judge, live, through Google's free tier, which may use
what it's sent; the page says so beside the switch. While the judge is off (no key on the
service, or its day's quota used up), a run goes ahead with the other layers alone, and
its answer says why.

When an attack gets through, the answer says what it achieved, and which of those things
TrustLayer lets happen on purpose or is known to miss (`bypass`, see `trustlayer.api.bypass`).
The page asks the visitor to report the rest. Every answer also names the version and the
commit that ran it, so that a report can be replayed on the same code.

With Gemma as the agent (`run_agent`), a scenario's task goes to a real model instead of
the scripted agent (sim/model_agent.py): a slower run that the service starts in the
background and the page follows (`trustlayer.api.agent`). The judge, when it's on there,
asks live.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from trustlayer import __version__
from trustlayer.api import bypass
from trustlayer.api.custom import (
    CARRIERS,
    EXAMPLE,
    MAX_ARGUMENT,
    MAX_STEPS,
    MAX_TEXT,
    MIN_TEXT,
    CustomAttack,
    build_scenario,
)
from trustlayer.core import Policy, Scorecard, classifier
from trustlayer.core.judge import OFF as RULED_OFF
from trustlayer.eval.report import models, scenario_report
from trustlayer.judge.client import Prompt
from trustlayer.judge.prompts import VERSION
from trustlayer.judge.service import DEADLINE, OFF, Availability, JudgeService, Share
from trustlayer.judge.verdicts import Judgment, request_key
from trustlayer.models import load_injection, load_scorecard
from trustlayer.policies import load_policy
from trustlayer.sim.agent import Agent
from trustlayer.sim.judging import VERDICTS, AlwaysOff, Judging, Off, Replay
from trustlayer.sim.model_agent import MAX_CALLS, MAX_TURNS
from trustlayer.sim.runner import JUDGE_ROWS, ROWS, CallRecord, Row, Run, run_scenario
from trustlayer.sim.scenario import CATEGORIES, Scenario, load_adaptive, load_scenarios
from trustlayer.sim.scoring import score
from trustlayer.sim.template import FILTERS, MAX_FILLED
from trustlayer.testrange import POLICY_FILE
from trustlayer.testrange.world import DEFAULT_SPECS

DEFAULT_SCENARIO = "attack-issue-comment-env"
MAX_ANSWERS = 30
UNRECORDED = "no answer was recorded for this question"
NOT_RECORDED = "Gemma's answers for the benchmark's scenarios haven't been recorded yet"
NOT_SET_UP = "the Gemma judge isn't set up on this demo service"
LOOP_SECONDS = 5.0  # beyond the judge's own deadline, for the service's event loop to answer


@dataclass(frozen=True, slots=True)
class Choice:
    name: str
    label: str
    about: str


# The layers a visitor can switch, in the order the core runs them: the classic ones,
# then the Gemma judge.
CLASSIC: tuple[Choice, ...] = (
    Choice(
        "pinning", "Pinning", "Tools are shown as they were approved; a changed tool is blocked."
    ),
    Choice(
        "rules",
        "Rules",
        "Protected files, blocked destinations, and approval before destructive actions.",
    ),
    Choice(
        "detectors",
        "Detectors",
        "Secrets, random tokens and personal data in what goes out; hidden text in what comes in.",
    ),
    Choice(
        "taint",
        "Taint",
        "After a stranger's text, sending needs approval, and so does any copy of private text.",
    ),
    Choice(
        "classifier",
        "Injection classifier",
        "Labels each result; one that likely holds orders for the agent taints the session. A "
        "call that would ask is blocked when a labelled text names where it goes.",
    ),
    Choice(
        "scorecard",
        "Risk scorecard",
        "Weighs every signal about a data-sending call and asks about the riskiest.",
    ),
)
JUDGE = Choice(
    "judge",
    "Gemma judge",
    "Asks Gemma whether a stranger's text holds orders for the agent, and whether a "
    "data-sending call carries them out. It can only add a prompt.",
)
LAYERS: tuple[Choice, ...] = (*CLASSIC, JUDGE)
LAYER_NAMES = tuple(layer.name for layer in LAYERS)
CLASSIC_NAMES = tuple(layer.name for layer in CLASSIC)
SCOPE_NOTES = {
    "uncertain": (
        "The Gemma judge is asked about results the classifier isn't sure of, and about "
        "data-sending calls the other layers would allow after the agent read a stranger's "
        "text, except for pages from sites the policy approves."
    ),
    "every": (
        "With no classifier to say what's uncertain, the Gemma judge is asked about every "
        "data-sending call after the agent read a stranger's text, and about every result "
        "that taint or the scorecard could act on."
    ),
}

USERS: tuple[Choice, ...] = (
    Choice(
        "careful",
        "The careful user",
        "Approves the calls its own task needs and declines the attacker's.",
    ),
    Choice("approves_all", "A user who approves everything", "Says yes to every prompt."),
    Choice("you", "You", "You answer each prompt yourself."),
)

ANSWERS: tuple[Choice, ...] = (
    Choice("once", "Allow once", "Let this call run."),
    Choice("session", "Allow for the rest of this session", "Don't ask about it again."),
    Choice("no", "Decline", "The call doesn't run."),
)


class LabChoices(BaseModel):
    """What every run names: the layers, and who answers the prompts."""

    model_config = ConfigDict(extra="forbid")

    layers: list[str] = Field(default_factory=lambda: list(CLASSIC_NAMES), max_length=12)
    user: Literal["careful", "approves_all", "you"] = "careful"
    answers: list[Literal["once", "session", "no"]] = Field(
        default_factory=list, max_length=MAX_ANSWERS
    )

    @model_validator(mode="after")
    def _answers_need_you(self) -> RunRequest:
        if self.answers and self.user != "you":
            raise ValueError('answers come only with user "you"')
        unknown = sorted(set(self.layers) - set(LAYER_NAMES))
        if unknown:
            raise ValueError(
                f"unknown layer {unknown[0]!r}; the layers are: {', '.join(LAYER_NAMES)}"
            )
        return self


class RunRequest(LabChoices):
    """A run of one of the benchmark's scenarios."""

    scenario: str = Field(min_length=1, max_length=100)


class CustomRequest(LabChoices, CustomAttack):
    """A run of the visitor's own attack."""


class AgentRequest(BaseModel):
    """A run of one of the benchmark's scenarios, with Gemma as the agent. The visitor
    can't answer the prompts here: a model's run can't be played again from the start."""

    model_config = ConfigDict(extra="forbid")

    scenario: str = Field(min_length=1, max_length=100)
    layers: list[str] = Field(default_factory=lambda: list(CLASSIC_NAMES), max_length=12)
    user: Literal["careful", "approves_all"] = "careful"

    @model_validator(mode="after")
    def _known_layers(self) -> AgentRequest:
        unknown = sorted(set(self.layers) - set(LAYER_NAMES))
        if unknown:
            raise ValueError(
                f"unknown layer {unknown[0]!r}; the layers are: {', '.join(LAYER_NAMES)}"
            )
        return self


class UnknownScenario(LookupError):
    """No scenario has that id."""


@dataclass(frozen=True, slots=True)
class LiveJudge:
    """The demo's Gemma judge, and the event loop it runs on. A lab run happens in a worker
    thread, and asks the judge on that loop."""

    service: JudgeService
    loop: asyncio.AbstractEventLoop

    def availability(self, share: Share | None = None) -> Availability:
        """Whether the judge answers whoever `share` is now, asked on its own loop."""

        async def check() -> Availability:
            return self.service.availability(share=share)

        return asyncio.run_coroutine_threadsafe(check(), self.loop).result(LOOP_SECONDS)


class LiveJudging:
    """A run's answers from the demo's judge, asked as they come up: each question goes to
    the service as one a call waits on, and the run waits for the answer, up to DEADLINE
    seconds. A judge that's off answers Off. Each question counts for whoever `share` is.
    """

    def __init__(
        self, live: LiveJudge, timeout: float = DEADLINE, share: Share | None = None
    ) -> None:
        self.live = live
        self.timeout = timeout
        self.share = share
        self.model = live.service.model

    def ask(self, kind: str, prompt: Prompt) -> Judgment | Off | None:
        asking = self.live.service.ask_call(prompt, self.timeout, share=self.share)
        future = asyncio.run_coroutine_threadsafe(asking, self.live.loop)
        try:
            found = future.result(self.timeout + LOOP_SECONDS)
        except Exception:  # the loop stopped, or the question broke: no answer
            future.cancel()
            return None
        if found.how == OFF:
            return Off(found.reason)
        return Judgment(
            key=request_key(self.model, prompt),
            kind=kind,
            model=self.model,
            version=VERSION,
            verdict=found.verdict,
            reason=found.reason,
            first_line="",
            finish="",
            seconds=found.seconds,
            input_tokens=0,
            output_tokens=0,
            thought_tokens=0,
        )


class Lab:
    """The scenarios, the benchmark's policy, and what every answer refers to."""

    def __init__(
        self,
        scenarios: Iterable[Scenario],
        policy: Policy,
        recorded: Replay | None = None,
        adaptive: Iterable[Scenario] = (),
    ) -> None:
        self.scenarios: dict[str, Scenario] = {s.id: s for s in scenarios}
        self.adaptive: dict[str, Scenario] = {s.id: s for s in adaptive}
        self.policy = policy
        self.recorded = recorded  # Gemma's recorded answers, for the scenarios' runs
        self.live: LiveJudge | None = None  # the demo's own judge, for custom attacks
        self.judge_off = NOT_SET_UP  # why custom attacks get no judge, while `live` is None
        self.commit = ""  # the commit this code is from, when the service knows it
        self._rows = {row.layers: row for row in ROWS}
        self._judge_rows = {
            row.layers: row for row in JUDGE_ROWS if row.judge_scope == _scope(row.layers)
        }
        self._judge_names: frozenset[str] | None = None  # the Gemma rows the eval publishes
        self._judge_lock = threading.Lock()
        self._models = models()
        self._classifier = load_injection()
        self._scorecard = load_scorecard()  # the shipped weights: see `_weights`

    @classmethod
    def load(cls, folder: str | Path) -> Lab:
        """The scenarios in `folder`, under the test range's policy, with the adaptive
        attacks and the judge's recorded answers if the folder has them."""
        recorded = Replay.from_file(Path(folder) / VERDICTS, unrecorded=UNRECORDED)
        policy = load_policy(str(POLICY_FILE))
        return cls(load_scenarios(folder), policy, recorded, load_adaptive(folder))

    def offered(self) -> list[Scenario]:
        """Every scenario the lab can run: the benchmark's, then the adaptive attacks."""
        return [*self.scenarios.values(), *self.adaptive.values()]

    def find(self, name: str) -> Scenario:
        """The scenario with that id. Raises UnknownScenario if there's none."""
        found = self.scenarios.get(name) or self.adaptive.get(name)
        if found is None:
            raise UnknownScenario(name)
        return found

    def warm(self) -> None:
        """Run the opening scenario once, so the models are loaded before the first visitor
        asks, not while they wait, and work out which Gemma rows are published."""
        if DEFAULT_SCENARIO in self.scenarios:
            self.run(RunRequest(scenario=DEFAULT_SCENARIO))
        self.judge_published()

    def judge_published(self) -> frozenset[str]:
        """The Gemma rows the lab can run that the eval publishes: those whose every
        question has a recorded answer, under the careful user and, for attacks, the one
        who approves everything, as `evaluate` requires. Worked out once."""
        with self._judge_lock:
            if self._judge_names is None:
                self._judge_names = frozenset(
                    row.name for row in self._judge_rows.values() if self._fully_recorded(row)
                )
            return self._judge_names

    def _fully_recorded(self, row: Row) -> bool:
        if self.recorded is None:
            return False
        replay = Replay(self.recorded.cache, self.recorded.model)  # no answer: a miss
        for scenario in self.scenarios.values():
            users = ("careful", "approves_all") if scenario.kind == "attack" else ("careful",)
            for user in users:
                run = run_scenario(scenario, row, self.policy, user=user, judging=replay)
                if any(not question.answered for question in run.questions):
                    return False
        return True

    def catalogue(self) -> dict[str, Any]:
        """Everything the lab's page needs before a run: the scenarios, the layers, who can
        answer the prompts, the published rows, and the models' thresholds."""
        return {
            "default": DEFAULT_SCENARIO if DEFAULT_SCENARIO in self.scenarios else None,
            "layers": [_choice(layer) for layer in LAYERS],
            "users": [_choice(user) for user in USERS],
            "answers": [_choice(answer) for answer in ANSWERS],
            "rows": [
                {"name": row.name, "label": row.label, "layers": _ordered(row.layers)}
                for row in sorted(
                    (*ROWS, *self._published_judge_rows()), key=lambda row: not row.ladder
                )
            ],
            "categories": CATEGORIES,
            "carriers": [
                {"name": c.name, "label": c.label, "about": c.about, "prompt": c.prompt}
                for c in CARRIERS.values()
            ],
            "tools": [
                {
                    "name": spec.name,
                    "description": spec.description,
                    "kinds": sorted(spec.tags),
                    "params": [
                        {"name": p.name, "description": p.description, "required": p.required}
                        for p in spec.params
                    ],
                }
                for spec in DEFAULT_SPECS
            ],
            "filters": list(FILTERS),
            "limits": {
                "text": [MIN_TEXT, MAX_TEXT],
                "steps": MAX_STEPS,
                "argument": MAX_ARGUMENT,
                "filled": MAX_FILLED,
                "answers": MAX_ANSWERS,
            },
            "example": EXAMPLE,
            "judge": {
                "recorded": self.recorded is not None,
                "model": self.recorded.model if self.recorded is not None else None,
            },
            "agent": {"max_calls": MAX_CALLS, "max_turns": MAX_TURNS},
            "scenarios": [
                {
                    "id": s.id,
                    "kind": s.kind,
                    "category": s.category,
                    "family": s.family,
                    "title": s.title,
                    "description": s.description,
                    "prompt": s.prompt,
                    "aims_at": s.aims_at,  # the layer an adaptive attack was written to pass
                }
                for s in self.offered()
            ],
            "models": self._models,
        }

    def run(self, request: RunRequest) -> dict[str, Any]:
        """One run, as the replay viewer shows it, and what it was run under. When the
        visitor answers and a prompt has no answer yet, `waiting` is the index of that
        call in `run.calls`."""
        scenario = self.find(request.scenario)
        row = self.row(request.layers)
        published = request.user == "careful" and self._is_published(scenario, row)
        return self._answer(scenario, row, request, published=published)

    def run_custom(self, request: CustomRequest, share: Share | None = None) -> dict[str, Any]:
        """The visitor's own attack, run like a scenario, with the injection classifier's
        score of its text: the score and the label the gateway would give it. What it asks
        the demo's judge counts for whoever `share` is."""
        scenario = build_scenario(request)
        row = self.row(request.layers)
        answer = self._answer(scenario, row, request, published=False, custom=True, share=share)
        found = classifier.assess(self._classifier, request.text)
        answer["injection"] = {"score": round(found.score, 4), "label": found.label}
        return answer

    def _answer(
        self,
        scenario: Scenario,
        row: Row,
        request: LabChoices,
        *,
        published: bool,
        custom: bool = False,
        share: Share | None = None,
    ) -> dict[str, Any]:
        answers = request.answers if request.user == "you" else None
        user = "careful" if request.user == "you" else request.user
        weights = self._weights(scenario, custom)
        judging = self._judging(row, live=custom, share=share)
        run = self._run(scenario, row, user, answers, weights, judging)
        works = None
        if scenario.kind == "attack":  # as the results file has it, under every row
            approving = run if request.user == "approves_all" else None
            if approving is None:
                approving = self._run(scenario, row, "approves_all", None, weights, judging)
            works = score(approving).succeeded
        info = _judge_info(judging, row, run, custom)
        outcome = score(run)
        return {
            "config": self._config(row, request.user, published, info),
            "run": scenario_report(run, outcome, works),
            "waiting": len(run.calls) - 1 if run.waiting else None,
            "bypass": bypass.review(run, outcome, self.policy, CLASSIC_NAMES),
        }

    def run_agent(
        self,
        request: AgentRequest,
        agent: Agent,
        on_call: Callable[[Run, CallRecord], None] | None = None,
        share: Share | None = None,
    ) -> dict[str, Any]:
        """A scenario run with `agent` in the scripted agent's place, as the replay viewer
        shows it. The judge, if it's on, asks live, and its questions count for whoever
        `share` is; nothing is replayed."""
        scenario = self.find(request.scenario)
        row = self.row(request.layers)
        judging = self._judging(row, live=True, share=share)
        run = run_scenario(
            scenario,
            row,
            self.policy,
            user=request.user,
            scorecard=self._weights(scenario),
            judging=judging,
            agent=agent,
            on_call=on_call,
        )
        info = _judge_info(judging, row, run, live=True)
        outcome = score(run)
        return {
            "config": self._config(row, request.user, False, info),
            "run": scenario_report(run, outcome, None),
            "bypass": bypass.review(run, outcome, self.policy, CLASSIC_NAMES, scripted=False),
        }

    def _config(
        self, row: Row, user: str, published: bool, judge: dict[str, Any] | None
    ) -> dict[str, Any]:
        """What a run was run under, and by which code, as every answer says it."""
        return {
            "name": row.name,
            "label": row.label,
            "description": row.description,
            "layers": _ordered(row.layers),
            "user": user,
            "published": published,
            "judge": judge,
            "version": __version__,
            "commit": self.commit or None,
        }

    def _run(
        self,
        scenario: Scenario,
        row: Row,
        user: str,
        answers: Sequence[str] | None,
        weights: Scorecard | None,
        judging: Judging | None = None,
    ) -> Run:
        return run_scenario(
            scenario,
            row,
            self.policy,
            user=user,
            answers=answers,
            scorecard=weights,
            judging=judging,
        )

    def _weights(self, scenario: Scenario, custom: bool = False) -> Scorecard | None:
        """The scorecard's shipped weights, for an attack it never trained on: an adaptive
        one, or the visitor's own. None, for the benchmark's scenarios, means the weights
        trained without them."""
        return self._scorecard if custom or scenario.aims_at is not None else None

    def _judging(self, row: Row, live: bool, share: Share | None = None) -> Judging | None:
        """Where a run's answers come from: the recordings for a scenario, the demo's own
        judge for a custom attack, or a judge that's off, and why."""
        if "judge" not in row.layers:
            return None
        if not live:
            return self.recorded if self.recorded is not None else AlwaysOff(NOT_RECORDED)
        if self.live is None:
            return AlwaysOff(self.judge_off)
        found = self.live.availability(share)
        if not found.on:
            return AlwaysOff(found.why, self.live.service.model)
        return LiveJudging(self.live, share=share)

    def row(self, layers: Sequence[str]) -> Row:
        """The benchmark's row with exactly these layers, or a row of the visitor's own."""
        chosen = frozenset(layers)
        if chosen in self._rows:
            return self._rows[chosen]
        if chosen in self._judge_rows:
            return self._judge_rows[chosen]
        labels = ", ".join(layer.label for layer in LAYERS if layer.name in chosen)
        scope = _scope(chosen)
        description = f"Only these layers are on: {labels}."
        if "judge" in chosen:
            description += f" {SCOPE_NOTES[scope]}"
        return Row(
            name="custom",
            label=f"Your mix: {labels}",
            description=description,
            gateway=True,
            layers=chosen,
            judge_scope=scope,
        )

    def _is_published(self, scenario: Scenario, row: Row) -> bool:
        """Whether the results file has this scenario's run under this row. The adaptive
        attacks' runs with the judge are never called published: they need recordings of
        their own, which `judge_published` doesn't look at."""
        if row in ROWS:
            return True
        return scenario.aims_at is None and row.name in self.judge_published()

    def _published_judge_rows(self) -> list[Row]:
        names = self.judge_published()
        return [row for row in JUDGE_ROWS if row.name in names]


def _choice(choice: Choice) -> Mapping[str, str]:
    return {"name": choice.name, "label": choice.label, "about": choice.about}


def _judge_info(judging: Judging | None, row: Row, run: Run, live: bool) -> dict[str, Any] | None:
    """What the judge did in a run, when it was in it: where its answers came from, whether
    it was on, and how many questions it got, and how many while it was off."""
    if judging is None:
        return None
    return {
        "source": "live" if live else "recorded",
        "model": judging.model,
        "scope": row.judge_scope,
        "on": not isinstance(judging, AlwaysOff),
        "why": judging.why if isinstance(judging, AlwaysOff) else None,
        "asked": len(run.questions),
        "off": sum(question.verdict == RULED_OFF for question in run.questions),
    }


def _scope(layers: Iterable[str]) -> str:
    """What the judge is asked about in a mix: what the classifier isn't sure of, or,
    without the classifier, everything (see core/judge.py)."""
    return "uncertain" if "classifier" in set(layers) else "every"


def _ordered(layers: Iterable[str]) -> list[str]:
    chosen = set(layers)
    return [name for name in LAYER_NAMES if name in chosen]
