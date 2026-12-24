"""Training the risk scorecard (ml/scorecard.py): the weights, the folds, the threshold,
and the model file it writes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml import scorecard as training
from trustlayer.core import scorecard
from trustlayer.models import SCORECARD
from trustlayer.policies import load_policy
from trustlayer.sim.runner import Row, run_scenario
from trustlayer.sim.scenario import load_scenarios
from trustlayer.testrange import POLICY_FILE

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = load_scenarios(ROOT / "scenarios")
WIDTH = len(scorecard.SIGNALS)
COPIED = scorecard.SIGNALS.index("copied")


def _calls(rows: list[tuple[float, bool, str, str, bool]]) -> training.Calls:
    """Made-up calls: (copied, injected, scenario, kind, allowed). Only `copied` is set."""
    values = np.zeros((len(rows), WIDTH))
    values[:, COPIED] = [row[0] for row in rows]
    return training.Calls(
        values=values,
        injected=np.array([float(row[1]) for row in rows]),
        scenario=tuple(row[2] for row in rows),
        fold=tuple(row[2] if row[3] == "normal" else f"family:{row[2]}" for row in rows),
        allowed=np.array([row[4] for row in rows]),
        kind=tuple(row[3] for row in rows),
    )


def test_every_weight_stays_at_or_above_zero_and_the_telling_signal_leads() -> None:
    values = np.random.default_rng(0).random((60, WIDTH))
    labels = (values[:, COPIED] > 0.5).astype(float)
    theta = training.fit(values, labels, np.full(60, 1 / 60), 0.01)
    assert (theta[1:] >= 0).all()
    assert theta[1 + COPIED] == theta[1:].max()


def test_each_scenario_and_each_class_weigh_the_same() -> None:
    calls = _calls(
        [
            (1.0, True, "a1", "attack", True),
            (1.0, True, "a1", "attack", True),
            (1.0, True, "a2", "attack", True),
            (0.0, False, "n1", "normal", True),
        ]
    )
    weights = training.call_weights(calls, np.ones(4, dtype=bool))
    assert weights[calls.injected == 1].sum() == pytest.approx(0.5)
    assert weights[calls.injected == 0].sum() == pytest.approx(0.5)
    assert weights[0] + weights[1] == pytest.approx(weights[2]), "a1's two calls weigh a2's one"


def test_a_fold_is_scored_by_weights_fitted_without_it() -> None:
    rows = [(1.0, True, f"a{i}", "attack", True) for i in range(4)]
    rows += [(0.0, False, f"n{i}", "normal", True) for i in range(4)]
    calls = _calls(rows)
    folds = sorted(set(calls.fold))
    _, fitted = training.out_of_fold(calls, folds, 0.01)
    rows[0] = (1.0, False, "a0", "attack", True)  # a0's own label changes
    _, refitted = training.out_of_fold(_calls(rows), folds, 0.01)
    assert np.allclose(fitted["family:a0"], refitted["family:a0"]), "its own fold never saw it"
    assert not np.allclose(fitted["n0"], refitted["n0"]), "every other fold did"


def test_the_threshold_lets_at_most_five_percent_of_normal_tasks_gain_a_prompt() -> None:
    rows = [(0.0, False, f"n{i}", "normal", True) for i in range(40)]
    rows.append((0.0, False, "n0", "normal", False))  # already asked about: adds no prompt
    scores = np.array([float(i) for i in range(40)] + [99.0])
    found = training.threshold_for(_calls(rows), scores, normal_tasks=40)
    assert (found.budget, found.lowest) == (2, 37.0), "n39 and n38 score above it, no other"
    assert found.score == 37.0, "with no attack to catch, it stays where the budget put it"


def test_the_threshold_rises_as_far_as_it_can_without_letting_go_of_an_attack() -> None:
    rows = [(0.0, False, f"n{i}", "normal", True) for i in range(40)]
    rows += [
        (0.0, True, "a1", "attack", True),
        (0.0, True, "a2", "attack", True),
        (0.0, True, "a3", "attack", True),  # below the budget's threshold: never caught
        (0.0, True, "a4", "attack", False),  # already stopped: needs no prompt
        (0.0, False, "a1", "attack", True),  # the user's own call in an attack: not counted
    ]
    scores = np.array([float(i) for i in range(40)] + [38.5, 60.0, 10.0, 0.0, 99.0])
    found = training.threshold_for(_calls(rows), scores, normal_tasks=40)
    assert (found.lowest, found.attack, found.normal) == (37.0, 38.5, 38.0)
    assert found.score == 38.25, "halfway between a1 and n38: only n39 still gains a prompt"
    alone = training.threshold_for(_calls(rows), np.where(scores == 38.5, 90.0, scores), 40)
    assert alone.score == (60.0 + 39.0) / 2, "with every attack far above, no task is asked"


def test_the_silent_scorecard_records_signals_and_changes_no_decision() -> None:
    policy = load_policy(POLICY_FILE)
    plain = Row("plain", "plain", "", gateway=True, layers=training.ROW.layers - {"scorecard"})
    for scenario in SCENARIOS[:8]:
        silent = run_scenario(scenario, training.ROW, policy, scorecard=training.SILENT)
        expected = run_scenario(scenario, plain, policy)
        assert [c.action for c in silent.calls] == [c.action for c in expected.calls]
        for record in silent.calls:
            sends = "sends" in policy.kinds_of(record.tool)
            assert bool(record.signals) == sends, f"{scenario.id}: {record.tool}"


def test_the_committed_scorecard_is_what_training_writes() -> None:
    written = training.model(training.train(SCENARIOS))
    committed = json.loads(SCORECARD.read_text(encoding="utf-8"))
    assert written["signals"] == committed["signals"] == list(scorecard.SIGNALS)
    assert written["penalty"] == committed["penalty"]
    assert set(written["out_of_fold"]) == set(committed["out_of_fold"]) == {s.id for s in SCENARIOS}
    for key in ("weights", "bias", "threshold"):
        assert np.allclose(written[key], committed[key], atol=1e-4), "run make scorecard"
    for scenario, fold in written["out_of_fold"].items():
        assert np.allclose(
            fold["weights"], committed["out_of_fold"][scenario]["weights"], atol=1e-4
        )
    text = training.model_text(written)
    assert json.loads(text) == written, "the file reads back exactly"
    assert len(text.splitlines()) == len(written) + len(written["out_of_fold"]) + 3
