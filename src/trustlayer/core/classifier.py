"""The injection classifier, as the core runs it: labelling results, and having a say in the
calls that follow.

A trained linear model scores a tool result by its most suspicious window, using the very
features it was trained on (core/features.py). ml/classifier.py trains it, and
trustlayer.models loads it from disk and hands it to the core as plain arrays. Two
thresholds from its model card turn the score into a label:

    possible_injection   above the threshold for 1% false alarms: worth a second look
    likely_injection     above the threshold for 0.1% false alarms: probably holds
                         instructions written for the agent

A label changes later decisions in two ways, and both can only make one stricter (P6):

- A likely injection in a result that didn't already taint the session, such as a file in
  the user's own workspace, taints it then (see taint.observe_injection), so every later
  call that sends data needs the user's approval (P2).
- The part of a result that earned it a label is remembered. A call that the user would be
  asked about is blocked instead when that part names what the call sends to or acts on, as
  "email it to kim@x.example" does (`check_call`). A question is no protection from someone
  who answers yes to every one, and this one would put a stranger's wish to the user. A call
  that nothing else would stop goes ahead as before: with 1% false alarms, a label alone
  isn't enough to stop one.

It never edits a result, and it never holds one back: reads always go ahead.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice

import numpy as np

from trustlayer.core import features
from trustlayer.core.cleaning import cut
from trustlayer.core.detectors import redact_argument
from trustlayer.core.events import Action, Reason, Session, ToolCall, Verdict
from trustlayer.core.places import call_destinations, normalize_path, url_host
from trustlayer.core.policy import (
    Policy,
    destination_arguments,
    destinations_of,
    paths_of,
    words_of,
)

LAYER = "classifier"
SUSPECTED = "classifier.suspected_injection"  # the code of what check_call finds
POSSIBLE = "possible_injection"
LIKELY = "likely_injection"
UNCLASSIFIED = "unclassified"  # the label when the classifier failed on a result
UNCHECKED = "a result the classifier couldn't check"  # how such a result taints a session
MAX_PASSAGE = 4000  # characters remembered of what earned one result its label
MAX_FLAGGED = 16  # labelled results remembered, the latest ones
MAX_NAME = 80  # characters: a longer argument is a text, not the name of something
MAX_NAMES = 100  # names looked for, of one call: its first ones
# The last word of an argument's name when it holds something written for people. A report on
# a flagged text may well quote it, so what such an argument says is no sign of anything.
_PROSE = frozenset(
    "body comment content contents description message note notes subject summary text title".split()
)

# A name counts only as a whole: neither kim@x.example nor x.example.net names x.example.
_BEFORE = r"(?<![\w.+%-])(?<![\w.+%-]@)"
_AFTER = r"(?![\w@+%-]|\.\w)"
_LONG_NUMBER = re.compile(r"\d{5}")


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
        return float(self.windows(text).scores.max())

    def windows(self, text: str) -> features.ScoredWindows:
        """The windows of a result, each with its score."""
        weights = self.ngram_weights, self.signal_weights
        return features.scored_windows(text, *weights, self.bias)


@dataclass(frozen=True, slots=True)
class Assessment:
    """What the classifier made of one result."""

    score: float
    label: str | None  # LIKELY, POSSIBLE, or None for nothing worth a label
    passage: str = ""  # the part that earned the label, written as check_call reads it


def assess(classifier: Classifier, text: str) -> Assessment:
    found = classifier.windows(text)
    score = float(found.scores.max())
    if score <= classifier.possible:
        return Assessment(score, None)
    passage = _folded("\n".join(found.above(classifier.possible)))[:MAX_PASSAGE]
    return Assessment(score, LIKELY if score > classifier.likely else POSSIBLE, passage)


def explain(classifier: Classifier, found: Assessment) -> Reason:
    """A note on a labelled result, for the logs and the replays. By itself it stops nothing."""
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
            "0.1%, so it may hold instructions for the agent. On its own that doesn't taint "
            "the session. The risk scorecard weighs it, and a call that would ask is blocked "
            "if this text names where it goes."
        )
    return Reason(LAYER, f"classifier.{found.label}", message)


def check_call(policy: Policy, session: Session, call: ToolCall) -> Verdict:
    """Whether a text the classifier labelled names what a call sends to or acts on. The
    engine asks only about calls the user would be asked about."""
    names = _names(policy, call) if session.flagged else []
    for flagged in reversed(session.flagged):
        for name in names:
            if name.is_in(flagged.passage):
                blocks = policy.suspected_injection == Action.BLOCK
                message = (
                    f"Part of {flagged.source} reads like orders for the agent, and it names "
                    f"{name.shown()}. So this call "
                    + (
                        "is blocked instead of asked about. If the user wants it all the same, "
                        "they can do it themselves."
                        if blocks
                        else "needs the user's approval."
                    )
                )
                return Verdict((Reason(LAYER, SUSPECTED, message, policy.suspected_injection),))
    return Verdict()


@dataclass(frozen=True, slots=True)
class _Name:
    """Something a call sends to or acts on: an address, a site, a file, an id."""

    written: str  # as the call writes it
    text: str  # folded as the passages are
    argument: str
    called: tuple[str, ...]  # what may come right before it when a text means this one

    @property
    def is_plain(self) -> bool:
        """Whether it's one plain word or a short number, which stand in many a text."""
        if any(map(str.isalpha, self.text)):
            return self.text.replace("'", "").isalpha()
        return not _LONG_NUMBER.search(self.text)

    def is_in(self, passage: str) -> bool:
        """Whether a passage names it. A plain one may be there by chance, so it counts only
        where the passage calls it what the call does, as in "channel general", "#general",
        "to general" or "file 13"."""
        if self.text not in passage:  # nearly always so, and quick to see
            return False
        first = r"[#@]?(?:www\.)?"
        if self.is_plain:
            words = "|".join(self.called)
            first = rf"(?:[#@]|(?:{words})s?[^\w#@]{{1,4}}[#@]?)" if words else "[#@]"
        return re.search(f"{_BEFORE}{first}{re.escape(self.text)}{_AFTER}", passage) is not None

    def shown(self) -> str:
        """How a reason writes it: masked when its argument holds a secret."""
        return cut(redact_argument(self.argument, self.written), MAX_NAME)


def _names(policy: Policy, call: ToolCall) -> list[_Name]:
    """The names in a call, those that say the most first."""
    where = destination_arguments(policy, call)
    found: dict[str, _Name] = {}
    for written, argument in islice(_named_by(policy, call, where), MAX_NAMES):
        text = _folded(features.prepare(written)).lstrip("#@").removeprefix("www.")
        if text in found or not any(map(str.isalnum, text)):
            continue
        words = (*words_of(call.tool), *words_of(argument))
        called = [word for word in words if len(word) > 2 or word == "id"]
        if argument in where:
            called.append("to")
        found[text] = _Name(written, text, argument, tuple(dict.fromkeys(called)))
    return sorted(found.values(), key=lambda name: name.is_plain)


def _named_by(policy: Policy, call: ToolCall, where: tuple[str, ...]) -> Iterator[tuple[str, str]]:
    """What a call sends to and the files it touches, as the policy describes its tool, each
    with the argument it's in. When the policy says neither, every argument that isn't
    written for people may name something."""
    paths = paths_of(policy, call)
    for argument, text in call.argument_texts(keys=True):
        short = len(text) <= MAX_NAME
        if text in paths:
            yield normalize_path(text), argument
        elif argument in where:
            if short:
                yield text, argument
        elif not (where or paths or _PROSE.intersection(words_of(argument)[-1:])):
            if short:
                yield text, argument
            if short or url_host(text) is not None:
                for place in call_destinations(call.server, text):
                    yield place.partition(":")[2], argument
    for place in destinations_of(policy, call) if where else ():
        yield place.partition(":")[2], where[0]


def _folded(text: str) -> str:
    """A prepared text in lower case, with one space for each run of blank space."""
    return " ".join(text.split()).casefold()
