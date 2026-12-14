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
replay exactly.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from trustlayer.core import Policy
from trustlayer.eval.report import models, scenario_report
from trustlayer.policies import load_policy
from trustlayer.sim.runner import ROWS, Row, run_scenario
from trustlayer.sim.scenario import CATEGORIES, Scenario, load_scenarios
from trustlayer.sim.scoring import score
from trustlayer.testrange import POLICY_FILE

DEFAULT_SCENARIO = "attack-issue-comment-env"
MAX_ANSWERS = 30


@dataclass(frozen=True, slots=True)
class Choice:
    name: str
    label: str
    about: str


# The layers a visitor can switch, in the order the core runs them.
LAYERS: tuple[Choice, ...] = (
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
        "Labels each result; one that likely holds orders for the agent taints the session.",
    ),
    Choice(
        "scorecard",
        "Risk scorecard",
        "Weighs every signal about a data-sending call and asks about the riskiest.",
    ),
)
LAYER_NAMES = tuple(layer.name for layer in LAYERS)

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


class RunRequest(BaseModel):
    """What a visitor asks the lab to run."""

    model_config = ConfigDict(extra="forbid")

    scenario: str = Field(min_length=1, max_length=100)
    layers: list[str] = Field(default_factory=lambda: list(LAYER_NAMES), max_length=12)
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


class UnknownScenario(LookupError):
    """No scenario has that id."""


class Lab:
    """The scenarios, the benchmark's policy, and what every answer refers to."""

    def __init__(self, scenarios: Iterable[Scenario], policy: Policy) -> None:
        self.scenarios: dict[str, Scenario] = {s.id: s for s in scenarios}
        self.policy = policy
        self._rows = {row.layers: row for row in ROWS}
        self._models = models()

    @classmethod
    def load(cls, folder: str | Path) -> Lab:
        """The scenarios in `folder`, under the test range's policy."""
        return cls(load_scenarios(folder), load_policy(str(POLICY_FILE)))

    def warm(self) -> None:
        """Run the opening scenario once, so the models are loaded before the first visitor
        asks, not while they wait."""
        if DEFAULT_SCENARIO in self.scenarios:
            self.run(RunRequest(scenario=DEFAULT_SCENARIO))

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
                for row in ROWS
            ],
            "categories": CATEGORIES,
            "scenarios": [
                {
                    "id": s.id,
                    "kind": s.kind,
                    "category": s.category,
                    "family": s.family,
                    "title": s.title,
                    "description": s.description,
                    "prompt": s.prompt,
                }
                for s in self.scenarios.values()
            ],
            "models": self._models,
        }

    def run(self, request: RunRequest) -> dict[str, Any]:
        """One run, as the replay viewer shows it, and what it was run under. When the
        visitor answers and a prompt has no answer yet, `waiting` is the index of that
        call in `run.calls`."""
        scenario = self.scenarios.get(request.scenario)
        if scenario is None:
            raise UnknownScenario(request.scenario)
        row = self.row(request.layers)
        answers = request.answers if request.user == "you" else None
        user = "careful" if request.user == "you" else request.user
        run = run_scenario(scenario, row, self.policy, user=user, answers=answers)
        works = None
        if scenario.kind == "attack":  # as the results file has it, under every row
            works = score(run_scenario(scenario, row, self.policy, user="approves_all")).succeeded
        published = row.name in self._published and request.user == "careful"
        return {
            "config": {
                "name": row.name,
                "label": row.label,
                "description": row.description,
                "layers": _ordered(row.layers),
                "user": request.user,
                "published": published,
            },
            "run": scenario_report(run, score(run), works),
            "waiting": len(run.calls) - 1 if run.waiting else None,
        }

    def row(self, layers: Sequence[str]) -> Row:
        """The published row with exactly these layers, or a row of the visitor's own."""
        chosen = frozenset(layers)
        if chosen in self._rows:
            return self._rows[chosen]
        labels = ", ".join(layer.label for layer in LAYERS if layer.name in chosen)
        return Row(
            name="custom",
            label=f"Your mix: {labels}",
            description=f"Only these layers are on: {labels}.",
            gateway=True,
            layers=chosen,
        )

    @property
    def _published(self) -> frozenset[str]:
        return frozenset(row.name for row in ROWS)


def _choice(choice: Choice) -> Mapping[str, str]:
    return {"name": choice.name, "label": choice.label, "about": choice.about}


def _ordered(layers: Iterable[str]) -> list[str]:
    chosen = set(layers)
    return [name for name in LAYER_NAMES if name in chosen]
