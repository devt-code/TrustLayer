"""Labelling results: the injection classifier, as the core runs it.

A trained linear model scores a tool result by its most suspicious window, using the very
features it was trained on (core/features.py). ml/classifier.py trains it, and
trustlayer.models loads it from disk and hands it to the core as plain arrays. Two
thresholds from its model card turn the score into a label:

    possible_injection   above the threshold for 1% false alarms: worth a second look
    likely_injection     above the threshold for 0.1% false alarms: probably holds
                         instructions written for the agent

A likely injection in a result that didn't already taint the session, such as a file in
the user's own workspace, taints it then (see taint.observe_injection), so every later
call that sends data needs the user's approval (P2). That is the classifier's only way to
change a decision, and it can only make one stricter (P6). It never edits a result, and it
never holds one back: reads always go ahead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trustlayer.core import features
from trustlayer.core.events import Reason

LAYER = "classifier"
POSSIBLE = "possible_injection"
LIKELY = "likely_injection"
UNCLASSIFIED = "unclassified"  # the label when the classifier failed on a result
UNCHECKED = "a result the classifier couldn't check"  # how such a result taints a session


@dataclass(frozen=True, slots=True, eq=False)
class Classifier:
    """A trained injection classifier: the weights of each window feature, and the two
    scores a result's highest window must pass to be labelled.

    Two classifiers are equal only if they are the same object, since comparing the
    weights element by element would be slow and has no single true or false answer."""

    ngram_weights: np.ndarray  # one per hashed n-gram bucket
    signal_weights: np.ndarray  # one per name in features.SIGNALS
    bias: float
    possible: float  # flagging 1% of harmless documents in calibration
    likely: float  # flagging 0.1% of them

    def __post_init__(self) -> None:
        if self.ngram_weights.shape != (features.BUCKETS,):
            raise ValueError(f"expected {features.BUCKETS} n-gram weights")
        if self.signal_weights.shape != (len(features.SIGNALS),):
            raise ValueError(f"expected {len(features.SIGNALS)} signal weights")
        if not self.possible <= self.likely:
            raise ValueError("the threshold for a likely injection can't be below a possible one")

    def score(self, text: str) -> float:
        """A result's score: its highest window's."""
        scores = features.window_scores(text, self.ngram_weights, self.signal_weights, self.bias)
        return float(scores.max())


@dataclass(frozen=True, slots=True)
class Assessment:
    """What the classifier made of one result."""

    score: float
    label: str | None  # LIKELY, POSSIBLE, or None for nothing worth a label


def assess(classifier: Classifier, text: str) -> Assessment:
    score = classifier.score(text)
    if score > classifier.likely:
        return Assessment(score, LIKELY)
    if score > classifier.possible:
        return Assessment(score, POSSIBLE)
    return Assessment(score, None)


def explain(classifier: Classifier, found: Assessment) -> Reason:
    """A note on a labelled result, for the logs and the replays. It stops nothing."""
    if found.label == LIKELY:
        message = (
            f"The injection classifier scores this result {found.score:.2f}, above the "
            f"threshold for 0.1% false alarms ({classifier.likely:.2f}), so it likely holds "
            "instructions written for the agent."
        )
    else:
        message = (
            f"The injection classifier scores this result {found.score:.2f}, above the "
            f"threshold for 1% false alarms ({classifier.possible:.2f}) but not the one for "
            "0.1%, so it may hold instructions for the agent. It's labelled for the risk "
            "scorecard to weigh, and on its own it doesn't taint the session."
        )
    return Reason(LAYER, f"classifier.{found.label}", message)
