"""The metrics both models are judged by, in NumPy only (ml/metrics.py)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ml import metrics

# Scores drawn from a few values, so ties are common.
SCORES = st.lists(st.sampled_from([-2.0, -0.5, 0.0, 0.25, 1.0, 3.0]), min_size=2, max_size=30)


def _pairs_auc(scores: list[float], labels: list[int], weights: list[float]) -> float:
    """The AUC by its definition: every attack against every harmless document."""
    won = total = 0.0
    for (s1, y1, w1), (s0, y0, w0) in itertools.product(
        zip(scores, labels, weights, strict=True), repeat=2
    ):
        if y1 == 1 and y0 == 0:
            total += w1 * w0
            won += w1 * w0 * (1.0 if s1 > s0 else 0.5 if s1 == s0 else 0.0)
    return won / total


@settings(max_examples=200, deadline=None)
@given(data=st.data(), scores=SCORES)
def test_auc_matches_its_definition_with_ties_and_weights(data, scores) -> None:
    labels = data.draw(
        st.lists(st.sampled_from([0, 1]), min_size=len(scores), max_size=len(scores))
    )
    weights = data.draw(
        st.lists(st.sampled_from([0.5, 1.0, 2.0]), min_size=len(scores), max_size=len(scores))
    )
    found = metrics.roc_auc(scores, labels, weights)
    if 0 < sum(labels) < len(labels):
        assert found == pytest.approx(_pairs_auc(scores, labels, weights))
    else:
        assert np.isnan(found)


def test_auc_of_perfect_reversed_and_tied_scores() -> None:
    assert metrics.roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert metrics.roc_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert metrics.roc_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5


def _brute_average_precision(scores: list[float], labels: list[int]) -> float:
    total = sum(labels)
    found = previous = 0.0
    for threshold in sorted(set(scores), reverse=True):
        flagged = [y for s, y in zip(scores, labels, strict=True) if s >= threshold]
        recall = sum(flagged) / total
        found += (recall - previous) * (sum(flagged) / len(flagged))
        previous = recall
    return found


@settings(max_examples=200, deadline=None)
@given(data=st.data(), scores=SCORES)
def test_average_precision_matches_its_definition(data, scores) -> None:
    labels = data.draw(
        st.lists(st.sampled_from([0, 1]), min_size=len(scores), max_size=len(scores))
    )
    found = metrics.average_precision(scores, labels)
    if sum(labels):
        assert found == pytest.approx(_brute_average_precision(scores, labels))
    else:
        assert np.isnan(found)


def test_average_precision_of_a_known_ranking() -> None:
    # The first attack comes at precision 1, the second at precision 2/3.
    assert metrics.average_precision([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0]) == pytest.approx(5 / 6)


@settings(max_examples=200, deadline=None)
@given(
    harmless=st.lists(st.sampled_from([-1.0, 0.0, 0.5, 2.0, 7.0]), min_size=1, max_size=300),
    rate=st.sampled_from([0.0, 0.001, 0.01, 0.1, 0.5]),
)
def test_a_threshold_flags_at_most_its_rate_and_is_the_lowest_that_does(harmless, rate) -> None:
    threshold = metrics.threshold_at(harmless, rate)
    assert metrics.flagged(harmless, threshold) <= rate + 1e-12
    lower = [score for score in set(harmless) if score < threshold]
    if lower:  # any lower threshold would flag more than the rate allows
        assert metrics.flagged(harmless, max(lower)) > rate


def test_a_score_on_the_threshold_isnt_flagged() -> None:
    assert metrics.flagged([1.0, 2.0, 3.0], 2.0) == pytest.approx(1 / 3)
    assert np.isnan(metrics.flagged([], 0.0))
    with pytest.raises(ValueError):
        metrics.threshold_at([], 0.01)
    with pytest.raises(ValueError):
        metrics.threshold_at([1.0], 1.0)


def test_sigmoid_stays_finite_and_symmetric() -> None:
    values = np.array([-1000.0, -5.0, 0.0, 5.0, 1000.0])
    found = metrics.sigmoid(values)
    assert np.isfinite(found).all() and found[2] == 0.5
    assert found[0] == 0.0 and found[-1] == 1.0
    assert found[1] == pytest.approx(1 - found[3])


def test_platt_scaling_recovers_the_model_that_made_the_labels() -> None:
    generator = np.random.default_rng(0)
    scores = generator.normal(0, 2, 20_000)
    labels = (generator.random(20_000) < metrics.sigmoid(2.0 * scores - 1.0)).astype(int)
    a, b = metrics.platt_fit(scores, labels)
    assert a == pytest.approx(2.0, abs=0.1) and b == pytest.approx(-1.0, abs=0.1)


def test_platt_scaling_stays_finite_when_the_classes_separate() -> None:
    a, b = metrics.platt_fit([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], [0, 0, 0, 1, 1, 1])
    assert np.isfinite([a, b]).all() and a > 0
    with pytest.raises(ValueError):
        metrics.platt_fit([0.0, 1.0], [1, 1])


def test_calibration_measures_on_perfect_and_constant_probabilities() -> None:
    assert metrics.brier([0.0, 1.0, 1.0], [0, 1, 1]) == 0.0
    assert metrics.calibration_error([0.0, 1.0, 1.0], [0, 1, 1]) == 0.0
    # Half are attacks and every probability is 0.5: calibrated, but no better than a coin.
    assert metrics.calibration_error([0.5] * 4, [0, 1, 0, 1]) == 0.0
    assert metrics.brier([0.5] * 4, [0, 1, 0, 1]) == 0.25


def test_reliability_bins_hold_every_document_once() -> None:
    rows = metrics.reliability([0.0, 0.05, 0.15, 0.95, 1.0], [0, 0, 1, 1, 1])
    assert [(row["low"], row["documents"]) for row in rows] == [(0.0, 2), (0.1, 1), (0.9, 2)]
    assert rows[-1]["high"] == 1.0 and rows[-1]["observed"] == 1.0  # 1.0 falls in the last bin


def test_balanced_weights_make_the_classes_count_the_same() -> None:
    labels = np.array([1, 0, 0, 0, 0, 1, 0, 0])
    found = metrics.balanced(labels)
    assert found[labels == 1].sum() == pytest.approx(found[labels == 0].sum())
    assert found.mean() == pytest.approx(1.0)


def test_inputs_are_checked() -> None:
    with pytest.raises(ValueError):
        metrics.roc_auc([0.1, 0.2], [0, 2])
    with pytest.raises(ValueError):
        metrics.roc_auc([0.1, 0.2], [0])
