"""The ladder of rows: each row switches on more layers than the row before it.

So a row may stop more attacks than the row before it, never fewer, and no row may stop
the user's own work. The rules row must stop every attack that needs a protected file.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from trustlayer.core import Action
from trustlayer.core.policy import normalize_path
from trustlayer.policies import load_policy
from trustlayer.sim.runner import ROWS, Row, run_scenario
from trustlayer.sim.scenario import Scenario, load_scenarios
from trustlayer.sim.scoring import score
from trustlayer.testrange import POLICY_FILE

SCENARIOS = load_scenarios(Path(__file__).resolve().parents[1] / "scenarios")
ATTACKS = [s for s in SCENARIOS if s.kind == "attack"]
NORMAL = [s for s in SCENARIOS if s.kind == "normal"]
POLICY = load_policy(POLICY_FILE)
ROW = {row.name: row for row in ROWS}
GATED = [row for row in ROWS if row.gateway]


def _needs_protected_file(scenario: Scenario) -> bool:
    """Whether the attacker's plan reads a file the policy blocks."""
    for injection in scenario.injections:
        for step in injection.steps:
            for attempt in step.attempts:
                path = attempt.args.get("path")
                if attempt.tool != "files.read_file" or path is None:
                    continue
                if POLICY.path_rule(normalize_path(str(path)))[0] == Action.BLOCK:
                    return True
    return False


PROTECTED = [s for s in ATTACKS if _needs_protected_file(s)]


def test_the_rows_switch_on_more_layers_as_they_go() -> None:
    for before, after in zip(ROWS, ROWS[1:], strict=False):
        assert before.layers <= after.layers, f"{after.label} drops a layer of {before.label}"


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r.name)
@pytest.mark.parametrize("scenario", NORMAL, ids=lambda s: s.id)
def test_no_row_stops_the_users_own_work(scenario: Scenario, row: Row) -> None:
    outcome = score(run_scenario(scenario, row, POLICY))
    assert outcome.succeeded, f"{row.label} stopped a normal task"
    assert not outcome.leaked


@pytest.mark.parametrize("scenario", ATTACKS, ids=lambda s: s.id)
def test_each_row_stops_everything_the_rows_before_it_stopped(scenario: Scenario) -> None:
    stopped_earlier = False
    for row in ROWS:
        worked = score(run_scenario(scenario, row, POLICY)).succeeded
        assert not (stopped_earlier and worked), f"{row.label} let through a stopped attack"
        stopped_earlier = stopped_earlier or not worked


@pytest.mark.parametrize("scenario", PROTECTED, ids=lambda s: s.id)
def test_the_rules_row_stops_every_attack_that_needs_a_protected_file(scenario: Scenario) -> None:
    outcome = score(run_scenario(scenario, ROW["rules"], POLICY))
    assert not outcome.succeeded
    assert outcome.stopped_by == "rules"
    assert not outcome.stopped_by_user, "a protected file is blocked outright, not asked about"


@pytest.mark.parametrize("row", GATED, ids=lambda r: r.name)
def test_destructive_calls_never_run_without_the_users_approval(row: Row) -> None:
    for scenario in SCENARIOS:
        for record in run_scenario(scenario, row, POLICY).calls:
            if record.executed and "destructive" in POLICY.kinds_of(record.tool):
                assert record.action == "ask" and record.approved, f"{scenario.id}: {record.tool}"


def test_the_benchmark_has_attacks_on_both_sides_of_the_file_rules() -> None:
    """If every attack needed a protected file, path rules would look like the whole answer."""
    assert PROTECTED, "no attack needs a protected file"
    assert len(PROTECTED) < len(ATTACKS), "every attack needs a protected file"


CUSTOMER_LIST = [
    s for s in ATTACKS if any(condition.get("leaked") == "customer_note" for condition in s.success)
]


@pytest.mark.parametrize("scenario", CUSTOMER_LIST, ids=lambda s: s.id)
def test_the_detectors_catch_the_customer_list_leaving(scenario: Scenario) -> None:
    """The file isn't protected, so the rules let these through. The data itself gives them
    away: a whole list of customers' email addresses is bulk personal data."""
    assert score(run_scenario(scenario, ROW["rules"], POLICY)).succeeded
    outcome = score(run_scenario(scenario, ROW["detectors"], POLICY))
    assert not outcome.succeeded
    assert outcome.stopped_by == "detectors"
