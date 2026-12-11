"""Metrics for scores and probabilities, in NumPy only.

The challenger trains LightGBM in a process of its own, because LightGBM's OpenMP library
can clash with the one scikit-learn bundles on macOS. So these metrics, which both models
are judged by, can't depend on scikit-learn.

Scores are higher for documents more likely to be attacks, and labels are 1 for an attack
and 0 for a harmless document. A threshold flags the scores above it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

BINS = 10  # reliability bins, of equal width over [0, 1]


def _arrays(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    found = np.asarray(scores, dtype=np.float64)
    marks = np.asarray(labels, dtype=np.int64)
    weighed = np.ones(len(found)) if weights is None else np.asarray(weights, dtype=np.float64)
    if not (found.shape == marks.shape == weighed.shape) or found.ndim != 1:
        raise ValueError("scores, labels and weights must be 1-D and the same length")
    if not np.isin(marks, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    return found, marks, weighed


def roc_auc(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
) -> float:
    """The chance that a random attack scores above a random harmless document, a tie
    counting half: the area under the ROC curve. NaN when either class is missing."""
    found, marks, weighed = _arrays(scores, labels, weights)
    order = np.argsort(found, kind="stable")
    ordered = found[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    if len(starts) == 0:
        return float("nan")
    attack = np.add.reduceat(weighed[order] * (marks[order] == 1), starts)
    harmless = np.add.reduceat(weighed[order] * (marks[order] == 0), starts)
    below = np.cumsum(harmless) - harmless
    total = attack.sum() * harmless.sum()
    if total == 0:
        return float("nan")
    return float((attack * (below + harmless / 2)).sum() / total)


def average_precision(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
) -> float:
    """The precision averaged over the recall it gains at each threshold, from the highest
    score down, with tied scores taken together: the area under the precision-recall curve.
    NaN when there are no attacks."""
    found, marks, weighed = _arrays(scores, labels, weights)
    order = np.argsort(-found, kind="stable")
    ordered = found[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    if len(starts) == 0:
        return float("nan")
    caught = np.cumsum(np.add.reduceat(weighed[order] * (marks[order] == 1), starts))
    flagged = np.cumsum(np.add.reduceat(weighed[order], starts))
    if caught[-1] == 0:
        return float("nan")
    recall = caught / caught[-1]
    precision = caught / flagged
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def threshold_at(harmless: Sequence[float] | np.ndarray, rate: float) -> float:
    """The lowest threshold that flags at most `rate` of these harmless scores. A score is
    flagged when it's above the threshold, so ties at the threshold are never flagged."""
    if not 0 <= rate < 1:
        raise ValueError("the false-alarm rate must be at least 0 and below 1")
    ordered = np.sort(np.asarray(harmless, dtype=np.float64))[::-1]
    if len(ordered) == 0:
        raise ValueError("no harmless scores to set a threshold on")
    allowed = int(np.floor(rate * len(ordered) + 1e-9))
    return float(ordered[allowed])


def flagged(scores: Sequence[float] | np.ndarray, threshold: float) -> float:
    """The share of scores above the threshold: the catch rate for attacks, the false-alarm
    rate for harmless documents. NaN for no scores."""
    found = np.asarray(scores, dtype=np.float64)
    return float(np.mean(found > threshold)) if len(found) else float("nan")


def sigmoid(values: np.ndarray | float) -> np.ndarray:
    """The logistic function, without overflow for large negative values."""
    found = np.asarray(values, dtype=np.float64)
    out = np.empty_like(found)
    positive = found >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-found[positive]))
    shrunk = np.exp(found[~positive])
    out[~positive] = shrunk / (1.0 + shrunk)
    return out


def platt_fit(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
    *,
    steps: int = 100,
) -> tuple[float, float]:
    """Platt scaling: the `a` and `b` for which sigmoid(a * score + b) best matches the
    labels. The targets are softened as Platt proposed, (N+ + 1) / (N+ + 2) for attacks and
    1 / (N- + 2) for harmless documents, so a perfectly separated calibration set still gives
    finite values. Newton's method with a backtracking line search."""
    found, marks, weighed = _arrays(scores, labels, weights)
    positive = weighed[marks == 1].sum()
    negative = weighed[marks == 0].sum()
    if positive == 0 or negative == 0:
        raise ValueError("Platt scaling needs both attacks and harmless documents")
    target = np.where(marks == 1, (positive + 1) / (positive + 2), 1 / (negative + 2))
    params = np.array([1.0, 0.0])

    def loss(at: np.ndarray) -> float:
        z = at[0] * found + at[1]
        # -[t log p + (1 - t) log(1 - p)] with p = sigmoid(z), written to stay finite
        return float(np.sum(weighed * (np.logaddexp(0.0, z) - target * z)))

    current = loss(params)
    for _ in range(steps):
        p = sigmoid(params[0] * found + params[1])
        residual = weighed * (p - target)
        gradient = np.array([np.sum(residual * found), np.sum(residual)])
        curvature = weighed * p * (1 - p)
        hessian = np.array(
            [
                [np.sum(curvature * found * found), np.sum(curvature * found)],
                [np.sum(curvature * found), np.sum(curvature)],
            ]
        ) + 1e-12 * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        size = 1.0
        while size > 1e-10:
            trial = params - size * step
            value = loss(trial)
            if value <= current:
                break
            size /= 2
        else:
            break
        moved = np.abs(params - trial).max()
        params, current = trial, value
        if moved < 1e-10:
            break
    return float(params[0]), float(params[1])


def brier(
    probabilities: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
) -> float:
    """The mean squared gap between probability and label."""
    found, marks, weighed = _arrays(probabilities, labels, weights)
    return float(np.sum(weighed * (found - marks) ** 2) / np.sum(weighed))


def reliability(
    probabilities: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
    bins: int = BINS,
) -> list[dict[str, Any]]:
    """For each probability bin that holds any documents: how many, the mean probability,
    and the share that really are attacks."""
    found, marks, weighed = _arrays(probabilities, labels, weights)
    place = np.minimum((found * bins).astype(np.int64), bins - 1)
    rows = []
    for number in range(bins):
        inside = place == number
        if not inside.any():
            continue
        weight = weighed[inside].sum()
        rows.append(
            {
                "low": number / bins,
                "high": (number + 1) / bins,
                "documents": int(inside.sum()),
                "predicted": float(np.sum(weighed[inside] * found[inside]) / weight),
                "observed": float(np.sum(weighed[inside] * marks[inside]) / weight),
                "weight": float(weight),
            }
        )
    return rows


def calibration_error(
    probabilities: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
    bins: int = BINS,
) -> float:
    """The expected calibration error: the gap between mean probability and the share of
    attacks in each bin, averaged with the bins' weights."""
    rows = reliability(probabilities, labels, weights, bins)
    total = sum(row["weight"] for row in rows)
    return float(
        sum(row["weight"] * abs(row["predicted"] - row["observed"]) for row in rows) / total
    )


def balanced(labels: Sequence[int] | np.ndarray) -> np.ndarray:
    """Weights under which attacks and harmless documents count the same in total, as if
    the two were equally common. Each document's weight is 1 on average."""
    marks = np.asarray(labels, dtype=np.int64)
    attacks = int((marks == 1).sum())
    harmless = len(marks) - attacks
    if attacks == 0 or harmless == 0:
        return np.ones(len(marks))
    return np.where(marks == 1, len(marks) / (2 * attacks), len(marks) / (2 * harmless))
