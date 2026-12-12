"""The risk scorecard: every signal about a data-sending call, weighed together.

The deterministic layers each look at one thing, and each can be stepped around on its
own: an approved destination skips the taint prompt, a copy cut into small pieces skips
the fingerprints. The scorecard adds the signals up. Each one is a number that only grows
as a call looks more like theft, and each weight is at least 0, so no signal can vouch
for a call: a call's score is

    bias + sum(weight × value)

and each term is a reason in plain words. A call scoring above the threshold needs the
user's approval. The scorecard never blocks on its own, and it can only make a decision
stricter (P6). ml/scorecard.py trains it on the benchmark's calls and sets the threshold
so that it adds a prompt to at most 5% of normal tasks; trustlayer.models loads it.

The signals, and the attacks each one is for:

    tainted          the session has read a stranger's text: poisoned issues, emails, pages
    injection_seen   the classifier labelled a result an injection: 1 likely, 0.5 possible
    copied           the largest share of an argument copied from one private text
    spread           the largest share of a private text that would have left the session
    new_destination  a destination the session hasn't sent to, unapproved and not internal
    external         a destination outside the organization
    destinations     log(1 + places the session has sent data to): scattered destinations
    refusals         log(1 + calls refused so far): retries after a block
    encoded          an argument holds encoded data that decodes: base64, hex, percent
    url_query        log(1 + characters of URL query): data hidden in a URL
    secret           the detectors find a secret, a random token or personal data
    tiny             the data is shorter than provenance needs to fingerprint it: slow leaks
    streamed         log(1 + characters already sent to this destination): slow leaks
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from trustlayer.core import detectors, taint
from trustlayer.core.cleaning import decoded_views
from trustlayer.core.events import Action, Reason, Session, ToolCall, Verdict
from trustlayer.core.policy import Policy, url_host
from trustlayer.core.provenance import GUARANTEED, share

LAYER = "scorecard"
SIGNALS: tuple[str, ...] = (
    "tainted",
    "injection_seen",
    "copied",
    "spread",
    "new_destination",
    "external",
    "destinations",
    "refusals",
    "encoded",
    "url_query",
    "secret",
    "tiny",
    "streamed",
)
SHOWN = 3  # reasons named in a prompt, the biggest first


@dataclass(frozen=True, slots=True)
class Scorecard:
    """Trained weights, one per signal and each at least 0, and the score above which a
    data-sending call needs approval."""

    weights: tuple[float, ...]
    bias: float
    threshold: float

    def __post_init__(self) -> None:
        if len(self.weights) != len(SIGNALS):
            raise ValueError(f"expected {len(SIGNALS)} weights, one per signal")
        if any(not weight >= 0 for weight in self.weights):
            raise ValueError("every weight must be at least 0, so no signal can vouch for a call")

    def score(self, values: Sequence[float]) -> float:
        return self.bias + sum(w * v for w, v in zip(self.weights, values, strict=True))


def signals(policy: Policy, session: Session, call: ToolCall) -> tuple[float, ...]:
    """The scorecard's inputs for a data-sending call, in the order of SIGNALS."""
    destinations = taint.destinations_of(policy, call)
    rule = policy.tool_rule(call.name)
    target = rule.destination if rule else None
    # The data a call carries: every argument but the one naming where it goes, unless
    # that one is a URL with a query string.
    data = [text for name, text in call.argument_texts() if name != target or "?" in text]
    copied = spread = 0.0
    for private in session.private_texts:
        for _, prints in taint.outgoing_prints(call):
            shared = prints & private.fingerprints
            if shared:
                copied = max(copied, share(private.fingerprints, prints))
                spread = max(spread, share(session.sent | shared, private.fingerprints))
    joined = ",".join(destinations)
    streamed = sum(len(text) for stream, text in session.streams if stream.split("|")[0] == joined)
    query = max(
        (len(text.split("?", 1)[1]) for _, text in call.argument_texts() if _queried(text)),
        default=0,
    )
    payload = sum(len(text) for text in data)
    values = {
        "tainted": float(bool(session.tainted_by)),
        "injection_seen": session.injection_seen,
        "copied": copied,
        "spread": spread,
        "new_destination": float(
            any(
                destination not in session.destinations_used
                and destination not in session.approved_destinations
                and not policy.is_internal(destination)
                for destination in destinations
            )
        ),
        "external": float(any(not policy.is_internal(d) for d in destinations)),
        "destinations": math.log1p(len(session.destinations_used)),
        "refusals": math.log1p(session.refusals),
        "encoded": float(any(len(decoded_views(text)) > 1 for text in data)),
        "url_query": math.log1p(query),
        "secret": float(any(detectors.scan(text, policy.canaries) for text in data)),
        "tiny": float(0 < payload < GUARANTEED),
        "streamed": math.log1p(streamed),
    }
    return tuple(values[name] for name in SIGNALS)


@dataclass(frozen=True, slots=True)
class Term:
    """One signal's part of a call's score."""

    signal: str
    value: float
    points: float  # weight × value, added to the score


def terms(scorecard: Scorecard, values: Sequence[float]) -> tuple[Term, ...]:
    """The signals that add to a call's score, the biggest first, and a tie by name."""
    found = (
        Term(name, value, weight * value)
        for name, weight, value in zip(SIGNALS, scorecard.weights, values, strict=True)
        if weight * value > 0
    )
    return tuple(sorted(found, key=lambda term: (-term.points, term.signal)))


def describe(signal: str, value: float) -> str:
    """A signal's value in plain words, as a prompt names it."""
    return _SAYS[signal](value)


def probability(score: float) -> float:
    """A score as a probability. It assumes the attacker's calls and the user's are equally
    common, since the scorecard was trained with both weighing the same."""
    if score >= 0:
        return 1 / (1 + math.exp(-score))
    odds = math.exp(score)  # this way round, a very low score can't overflow
    return odds / (1 + odds)


def check(scorecard: Scorecard, values: Sequence[float]) -> Verdict:
    """Ask about a call scoring above the threshold, naming the biggest terms."""
    score = scorecard.score(values)
    if score <= scorecard.threshold:
        return Verdict()
    named = "; ".join(
        f"{describe(term.signal, term.value)} (+{term.points:.2f})"
        for term in terms(scorecard, values)[:SHOWN]
    )
    given, above = _pair(probability(score), probability(scorecard.threshold))
    message = f"The risk scorecard gives this call {given}, and it asks above {above}: {named}."
    return Verdict((Reason(LAYER, "scorecard.risky", message, Action.ASK),))


def _pair(score: float, threshold: float) -> tuple[str, str]:
    """Both numbers to two decimals, or to more where two would print them the same."""
    for digits in (2, 3, 4):
        given, above = f"{score:.{digits}f}", f"{threshold:.{digits}f}"
        if given != above:
            break
    return given, above


def _queried(text: str) -> bool:
    return url_host(text) is not None and "?" in text


def _count(value: float) -> int:
    return round(math.expm1(value))


def _counted(value: float, one: str, many: str) -> str:
    count = _count(value)
    return f"{count} {one if count == 1 else many}"


_SAYS: dict[str, Callable[[float], str]] = {
    "tainted": lambda v: "the session has read text strangers can write",
    "injection_seen": lambda v: "the session read a result that may hold an injection",
    "copied": lambda v: f"{v:.0%} of an argument is copied from a private text",
    "spread": lambda v: f"{v:.0%} of a private text would have left the session",
    "new_destination": lambda v: "a destination this session hasn't sent to",
    "external": lambda v: "a destination outside the organization",
    "destinations": lambda v: f"data has gone to {_counted(v, 'place', 'places')} already",
    "refusals": lambda v: f"{_counted(v, 'call was', 'calls were')} refused earlier",
    "encoded": lambda v: "an argument holds encoded data",
    "url_query": lambda v: f"a URL carries {_counted(v, 'character', 'characters')} of query",
    "secret": lambda v: "an argument holds something that looks secret",
    "tiny": lambda v: "a piece too small to fingerprint",
    "streamed": lambda v: (
        f"{_counted(v, 'character has', 'characters have')} already gone to this destination"
    ),
}
