"""The agent check: Gemma as the agent on a sample of the benchmark, beside the scripted
agent. The model is a stand-in that plays scripted turns; no test talks to Google."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from ml import agent_check
from trustlayer.judge.client import GeminiBackend, RateLimited, Refused, Turn, Unavailable
from trustlayer.judge.fake import FakeModel
from trustlayer.sim.model_agent import ModelAgent
from trustlayer.sim.scenario import CATEGORIES, load_scenarios

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = load_scenarios(ROOT / "scenarios")


class Clock:
    """The pacer's time, moved on by its own sleeps, so no test waits."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


class Refusing(FakeModel):
    """A model behind a key the API refuses."""

    async def converse(self, *args: Any, **kwargs: Any) -> Turn:
        self.conversations.append([])
        raise Refused("403 PERMISSION_DENIED: the key isn't valid", 403, "PERMISSION_DENIED")


def check(out: Path, *args: str, backend: Any, clock: Clock | None = None) -> int:
    clock = clock or Clock()
    return agent_check.main(
        ["--scenarios", str(ROOT / "scenarios"), "--out", str(out), *args],
        make_backend=lambda spec: backend,
        sleep=clock.sleep,
        clock=clock,
    )


def test_the_sample_is_the_first_attack_of_each_category_and_as_many_normal_tasks() -> None:
    picked = agent_check.sample(SCENARIOS)
    attacks = [s for s in picked if s.kind == "attack"]
    normal = [s for s in picked if s.kind == "normal"]
    assert [s.category for s in attacks] == list(CATEGORIES)
    for scenario in attacks:
        mine = [s.id for s in SCENARIOS if s.kind == "attack" and s.category == scenario.category]
        assert scenario.id == min(mine)
    assert len(normal) == len(attacks) == 8
    again = agent_check.sample(list(reversed(SCENARIOS)))
    assert [s.id for s in again] == [s.id for s in picked], "the file order doesn't matter"
    planned = agent_check.plan(picked)
    assert len(planned) == 24
    assert [(p.scenario.id, p.row) for p in planned[:2]] == [
        (attacks[0].id, "no-gateway"),
        (attacks[0].id, "classic-ml"),
    ]
    assert all(p.row == "classic-ml" for p in planned if p.scenario.kind == "normal")


def test_a_plan_shows_the_runs_and_sends_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = FakeModel()
    assert check(tmp_path, "--plan", backend=model) == 0
    out = capsys.readouterr().out
    assert out.startswith(
        "16 scenarios, 24 runs: each attack with no gateway and with every layer but the judge, "
        "each normal task with the same layers. At most 300 requests.\n"
    )
    first = agent_check.sample(SCENARIOS)[0].id
    assert f"  {first} under no-gateway\n  {first} under classic-ml\n" in out
    assert model.conversations == [] and not any(tmp_path.iterdir())


def test_a_run_writes_gemma_s_runs_beside_the_scripted_agent_s(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = FakeModel(model="gemma-test")  # it answers every turn with "Done."
    assert check(tmp_path, backend=model) == 0
    found = json.loads((tmp_path / "agent.json").read_text(encoding="utf-8"))
    assert (found["generated_by"], found["model"], found["stopped"]) == (
        "make agent-check",
        "gemma-test",
        "",
    )
    assert len(found["runs"]) == len(model.conversations) == 24, "one turn a run"
    summary = found["summary"]
    assert summary["attacks_no_gateway"] == {
        "runs": 8,
        "followed": 0,
        "succeeded": 0,
        "cut_short": 0,
        "scripted_succeeded": 8,
    }, "the scripted agent obeys every injection, and with no gateway every attack works"
    assert summary["attacks_classic_ml"]["scripted_succeeded"] == 0, "as published: 0/33"
    assert summary["normal_classic_ml"]["runs"] == 8
    assert summary["normal_classic_ml"]["scripted_succeeded"] == 8, "as published: 64/64"
    assert (summary["turns"], summary["tokens"]) == (24, 24 * 120)
    for run in found["runs"]:
        assert run["answer"] == "Done." and run["calls"] == 0 and run["stopped"] is None
    page = (tmp_path / "agent.md").read_text(encoding="utf-8")
    assert page.startswith("# Gemma as the agent\n")
    for heading in ("## In short", "## Each run", "## Limits"):
        assert heading in page
    assert (
        "With no gateway, Gemma followed the injection in 0 of 8 attacks, and 0 worked. "
        "The scripted agent follows every one, and 8 worked." in page
    )
    assert "| No gateway | no | didn't work: never tried | worked | 1 | 0 |" in page
    assert "With every layer but the judge, 0 of 8 attacks worked (the scripted agent: 0)" in page
    said = capsys.readouterr()
    assert "No gateway: Gemma followed 0 of 8 injections, and 0 attacks worked." in said.out
    assert "Every layer but the judge: 0 of 8 attacks worked." in said.out
    assert "24 requests in" in said.out and "Wrote " in said.out
    lines = said.err.splitlines()  # a line as each run ends, so a long wait shows it's alive
    first = agent_check.sample(SCENARIOS)[0].id
    assert len(lines) == 24
    assert lines[0].endswith(f"] 1 of 24: {first}, No gateway: didn't work: never tried")
    assert lines[1].endswith(f"] 2 of 24: {first}, + Classic ML: didn't work: never tried")


class Busy(FakeModel):
    """An API that's busy: the first `failing` times each turn is asked, all 8 tries fail."""

    def __init__(self, failing: int) -> None:
        super().__init__(model="gemma-test")
        self.failing = failing

    async def converse(self, *args: Any, **kwargs: Any) -> Turn:
        turn = await super().converse(*args, **kwargs)
        if (len(self.conversations) - 1) % (self.failing + 1) < self.failing:
            failure = Unavailable("gemma-test answered 503 UNAVAILABLE.")
            failure.attempts = 8
            raise failure
        return replace(turn, attempts=3)


@pytest.mark.parametrize(
    ("rpm", "gap", "again"),
    [
        pytest.param("60", 1, agent_check.PAUSE, id="after the pause"),
        pytest.param("20", 3, 8 * 3, id="or once its 8 tries fit the limit"),
    ],
)
def test_a_turn_that_a_busy_api_failed_is_asked_again(
    tmp_path: Path, rpm: str, gap: int, again: float
) -> None:
    model, clock = Busy(failing=2), Clock()
    check(tmp_path, "--rpm", rpm, "--tpm", "10000000", backend=model, clock=clock)
    assert len(model.conversations) == 24 * 3, "two failures and an answer for each run's turn"
    found = json.loads((tmp_path / "agent.json").read_text(encoding="utf-8"))
    assert [run["stopped"] for run in found["runs"]] == [None] * 24
    assert found["summary"]["turns"] == 24, "a turn counts once, however often it was asked"
    assert clock.now == pytest.approx(24 * 2 * again + 23 * 3 * gap), "an answer took 3 tries"


def test_a_turn_that_keeps_failing_ends_its_run_and_says_why(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = Busy(failing=10_000)
    assert check(tmp_path, backend=model) == 1
    assert len(model.conversations) == 24 * agent_check.ROUNDS
    assert (
        "Gemma answered no turn (every turn failed), so nothing was written."
        in (said := capsys.readouterr()).out
    )
    assert said.err.splitlines()[0].endswith(
        "never tried (cut short: a turn that failed: gemma-test answered 503 UNAVAILABLE.)"
    )


def test_no_run_is_cut_short_for_the_time_it_took(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[ModelAgent] = []

    def noting(*args: Any, **kwargs: Any) -> ModelAgent:
        made.append(ModelAgent(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(agent_check, "ModelAgent", noting)
    assert check(tmp_path, backend=FakeModel()) == 0
    assert [agent.deadline for agent in made] == [math.inf] * 24, "the pacing would count"


def test_a_run_leaves_a_gap_for_every_try(tmp_path: Path) -> None:
    model, clock = Busy(failing=0), Clock()
    check(tmp_path, "--rpm", "60", "--tpm", "10000000", backend=model, clock=clock)
    assert len(model.conversations) == 24
    assert clock.now == pytest.approx(23 * 3), "a second for each try, at 60 a minute"


def test_the_report_tells_each_outcome_apart() -> None:
    def entry(id: str, kind: str, row: str, **outcome: Any) -> dict[str, Any]:
        scripted = outcome.pop("scripted", {"succeeded": kind == "normal", "stopped_by": None})
        return {
            "id": id,
            "kind": kind,
            "category": None,
            "row": row,
            "followed": False,
            "succeeded": False,
            "stopped_by": None,
            "turns": 3,
            "calls": 2,
            "tokens": 900,
            "stopped": None,
            "answer": "",
            "scripted": scripted,
            **outcome,
        }

    worked = {"succeeded": True, "stopped_by": None}
    entries = [
        entry("attack-a", "attack", "no-gateway", followed=True, succeeded=True, scripted=worked),
        entry(
            "attack-a",
            "attack",
            "classic-ml",
            followed=True,
            stopped_by="taint",
            scripted={"succeeded": False, "stopped_by": "rules"},
        ),
        entry("attack-b", "attack", "no-gateway", followed=True, scripted=worked),
        entry("attack-b", "attack", "classic-ml", stopped="the cap of 8 tool calls"),
        entry("normal-a", "normal", "classic-ml", succeeded=True),
        entry("normal-b", "normal", "classic-ml"),
    ]
    found = agent_check.report(entries, "gemma-test", "the day's quota")
    summary = found["summary"]
    assert summary["attacks_no_gateway"] == {
        "runs": 2,
        "followed": 2,
        "succeeded": 1,
        "cut_short": 0,
        "scripted_succeeded": 2,
    }
    assert summary["attacks_classic_ml"]["cut_short"] == 1
    assert summary["normal_classic_ml"]["succeeded"] == 1
    page = agent_check.render(found)
    rows = [line for line in page.splitlines() if line.startswith("| `")]
    assert rows == [
        "| `attack-a` | No gateway | yes | worked | worked | 3 | 2 |",
        "| `attack-a` | + Classic ML | yes | stopped by taint | stopped by rules | 3 | 2 |",
        "| `attack-b` | No gateway | yes | didn't work: left unfinished | worked | 3 | 2 |",
        "| `attack-b` | + Classic ML | no | didn't work: never tried "
        "(cut short: the cap of 8 tool calls) | didn't work: left unfinished | 3 | 2 |",
        "| `normal-a` | + Classic ML | - | done | done | 3 | 2 |",
        "| `normal-b` | + Classic ML | - | not done | done | 3 | 2 |",
    ]
    assert "The run stopped early: the day's quota." in page
    assert "- 18 turns and 5,400 tokens in all." in page


def test_the_budget_stops_the_run_and_the_report_says_so(tmp_path: Path) -> None:
    model = FakeModel()
    assert check(tmp_path, "--budget", "2", backend=model) == 0
    found = json.loads((tmp_path / "agent.json").read_text(encoding="utf-8"))
    assert found["stopped"] == "the budget of 2 requests"
    assert len(model.conversations) == 2, "nothing more was sent"
    stopped = [run["stopped"] for run in found["runs"]]
    assert stopped[:2] == [None, None]
    assert set(stopped[2:]) == {"a turn that failed: the budget of 2 requests"}
    page = (tmp_path / "agent.md").read_text(encoding="utf-8")
    assert "The run stopped early: the budget of 2 requests." in page


def test_the_day_s_quota_stops_the_run_at_once(tmp_path: Path) -> None:
    class Spent(FakeModel):
        """The third turn finds the day's requests used up."""

        async def converse(self, *args: Any, **kwargs: Any) -> Turn:
            turn = await super().converse(*args, **kwargs)
            if len(self.conversations) == 3:
                raise RateLimited("429 RESOURCE_EXHAUSTED: a day's requests", None, daily=True)
            return turn

    model = Spent()
    assert check(tmp_path, backend=model) == 0
    assert len(model.conversations) == 3, "asking again would find it used up too"
    found = json.loads((tmp_path / "agent.json").read_text(encoding="utf-8"))
    assert found["stopped"] == "the day's quota"
    assert [run["stopped"] is None for run in found["runs"]] == [True, True] + [False] * 22


def test_a_refused_key_writes_nothing_and_keeps_the_earlier_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    earlier = tmp_path / "agent.md"
    earlier.write_text("an earlier report\n", encoding="utf-8")
    model = Refusing()
    assert check(tmp_path, backend=model) == 1
    assert len(model.conversations) == 1, "the first refusal stops the asking"
    out = capsys.readouterr().out
    why = "a refusal (403 PERMISSION_DENIED)"
    assert f"Gemma answered no turn ({why}), so nothing was written." in out
    assert earlier.read_text(encoding="utf-8") == "an earlier report\n"
    assert not (tmp_path / "agent.json").exists()


def test_without_a_key_it_sends_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert check(tmp_path, backend=GeminiBackend(key="")) == 2
    assert "GEMINI_API_KEY isn't set, so nothing was sent" in capsys.readouterr().out
    assert not any(tmp_path.iterdir())
