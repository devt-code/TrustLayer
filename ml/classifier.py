"""Train the injection classifier, test it, and write its model card.

    uv run python -m ml.classifier [--data DIR] [--out DIR] [--model FILE] [--notes FILE]
    uv run python -m ml.classifier --card [--out DIR] [--notes FILE]

1. Read the dataset that `make dataset` built, and turn the documents of the training folds
   into rows, one for each labelled window (ml/windows.py).
2. Fit a logistic regression for each regularization strength in C_GRID. Keep the one that
   catches the most attacks at 1% false alarms on the calibration fold, averaged over attack
   families, so the biggest family can't decide alone.
3. Score documents the way the gateway will: every window with `features.window_scores`,
   and a document by its highest window. Fit Platt scaling to the calibration fold's
   document scores, and set thresholds there at 1% and 0.1% false alarms.
4. Test on the test fold, whose texts, carriers and hard-negative templates training never
   saw.
5. Leave each attack family out in turn: train without its documents and without every
   document holding a near copy of one, and see how much of the family is still caught.
6. Write the model (src/trustlayer/models/injection.npz), the model card
   (ml/reports/classifier.md and .json), and the calibration fold's worst false alarms and
   misses to review (DATA/build/review.md, outside the repository).

What the review found goes in ml/review-notes.md, which names the model it was written for.
The model card carries its summary while that model is the one in the card. `--card` writes
the card again from classifier.json and the notes, without training.

Every score comes from the float32 weights the model file stores, through the same function
the gateway calls, so the thresholds set here hold there exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
import warnings
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ml import metrics
from ml.dataset import CALIBRATION_FOLD, DATASET, TEST_FOLD, Document, read_dataset
from ml.fetch import default_data_dir
from ml.windows import FAMILY_POWER, Rows, groups_of, rows, weights
from trustlayer.core import features

C_GRID = (1.0, 3.0, 10.0, 30.0, 100.0)  # inverse regularization strengths, weakest last
RATES = (0.01, 0.001)  # false-alarm rates the thresholds are set at
MAX_ITER = 2_000
TOL = 1e-6  # at scikit-learn's default, 1e-4, the weights were still moving
REVIEW = 20  # false alarms and misses each, for the review
TOP = 8  # n-grams shown for each direction in the review
MODEL = Path("src/trustlayer/models/injection.npz")
REVIEW_FILE = "review.md"
NOTES = Path("ml/review-notes.md")  # what the review found, written up


# The model


@dataclass(frozen=True)
class Model:
    """A linear model over the window features, with what turns its scores into decisions.

    The weights are float32, as the model file stores them. `platt` maps a document's score
    to the probability of an attack, and `thresholds` holds one score for each rate in
    RATES: a document scoring above it is flagged."""

    ngram_weights: np.ndarray
    signal_weights: np.ndarray
    bias: float
    c: float
    platt: tuple[float, float] = (1.0, 0.0)
    thresholds: tuple[float, ...] = ()

    def window_scores(self, text: str) -> np.ndarray:
        return features.window_scores(text, self.ngram_weights, self.signal_weights, self.bias)

    def score(self, text: str) -> float:
        """A document's score: its highest window's."""
        return float(self.window_scores(text).max())

    def probability(self, scores: np.ndarray | float) -> np.ndarray:
        a, b = self.platt
        return metrics.sigmoid(a * np.asarray(scores, dtype=np.float64) + b)


def save(model: Model, path: Path) -> tuple[int, str]:
    """Write the model as an .npz file that NumPy loads without pickle. The archive's dates
    are fixed, so the same model always gives the same bytes. Returns size and SHA-256."""
    arrays = {
        "features": np.array(features.FEATURES),
        "signals": np.array(features.SIGNALS),
        "ngram_weights": model.ngram_weights.astype(np.float32),
        "signal_weights": model.signal_weights.astype(np.float32),
        "bias": np.array(model.bias, dtype=np.float64),
        "c": np.array(model.c, dtype=np.float64),
        "platt": np.array(model.platt, dtype=np.float64),
        "rates": np.array(RATES[: len(model.thresholds)], dtype=np.float64),
        "thresholds": np.array(model.thresholds, dtype=np.float64),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, array in arrays.items():
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            with archive.open(info, "w") as handle:
                np.lib.format.write_array(handle, array, allow_pickle=False)
    data = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return len(data), hashlib.sha256(data).hexdigest()


def load(path: Path) -> Model:
    """A model written by `save`. Refuses one built for other features."""
    with np.load(path, allow_pickle=False) as found:
        if int(found["features"]) != features.FEATURES or tuple(found["signals"]) != tuple(
            features.SIGNALS
        ):
            raise ValueError(f"{path} was trained on other features; train it again")
        return Model(
            ngram_weights=found["ngram_weights"],
            signal_weights=found["signal_weights"],
            bias=float(found["bias"]),
            c=float(found["c"]),
            platt=(float(found["platt"][0]), float(found["platt"][1])),
            thresholds=tuple(float(t) for t in found["thresholds"]),
        )


# Fitting


@dataclass(frozen=True, slots=True)
class Fit:
    model: Model
    iterations: int
    converged: bool


class Trainer:
    """One logistic regression over a fixed set of rows, refitted with new weights or a new
    C. Each fit starts from the previous one's solution, so it converges sooner; the order
    of fits is fixed, so a run is still the same every time."""

    def __init__(self, built: Rows) -> None:
        from sklearn.linear_model import LogisticRegression

        self.built = built
        self.estimator = LogisticRegression(
            solver="lbfgs", max_iter=MAX_ITER, tol=TOL, warm_start=True
        )

    def fit(self, sample_weight: np.ndarray, c: float) -> Fit:
        from sklearn.exceptions import ConvergenceWarning

        self.estimator.set_params(C=c)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.estimator.fit(self.built.matrix, self.built.labels, sample_weight=sample_weight)
        converged = True
        for warning in caught:
            if issubclass(warning.category, ConvergenceWarning):
                converged = False
            else:
                warnings.warn_explicit(
                    warning.message, warning.category, warning.filename, warning.lineno
                )
        coef = self.estimator.coef_[0]
        model = Model(
            ngram_weights=coef[: features.BUCKETS].astype(np.float32),
            signal_weights=coef[features.BUCKETS :].astype(np.float32),
            bias=float(self.estimator.intercept_[0]),
            c=c,
        )
        return Fit(model, int(np.max(self.estimator.n_iter_)), converged)


def scored(model: Model, docs: Sequence[Document]) -> np.ndarray:
    return np.array([model.score(doc.text) for doc in docs], dtype=np.float64)


def attacks_in(docs: Sequence[Document]) -> np.ndarray:
    return np.array([doc.label == "attack" for doc in docs], dtype=bool)


def family_average(
    scores: np.ndarray, docs: Sequence[Document], threshold: float
) -> tuple[float, float]:
    """The catch rate at a threshold, averaged over attack families, and its standard error,
    taking each family's rate as a binomial share of its documents."""
    by_family: dict[str, list[float]] = defaultdict(list)
    for score, doc in zip(scores.tolist(), docs, strict=True):
        if doc.label == "attack":
            by_family[doc.family].append(score)
    rates = [metrics.flagged(found, threshold) for found in by_family.values()]
    sizes = [len(found) for found in by_family.values()]
    spread = sum(rate * (1 - rate) / size for rate, size in zip(rates, sizes, strict=True))
    return float(np.mean(rates)), float(np.sqrt(spread) / len(rates))


def choose(selection: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any], dict[str, Any]]:
    """The one-standard-error rule: of the candidates whose family average is within one
    standard error of the best one's, the most regularized, with the smallest C. The
    calibration fold shares the training folds' families and generators, so it rewards weak
    regularization more than attacks of a new kind would; gains smaller than the noise
    don't count. Returns the chosen candidate, and the best C and the bar it had to clear."""
    best = max(selection, key=lambda entry: (entry["family_average"], entry["auc"]))
    bar = best["family_average"] - best["standard_error"]
    chosen = min(
        (entry for entry in selection if entry["family_average"] >= bar),
        key=lambda entry: entry["c"],
    )
    return chosen, {"best_c": best["c"], "bar": bar, "rule": "one standard error"}


# The whole run


@dataclass
class Run:
    model: Model
    training: dict[str, Any]
    selection: list[dict[str, Any]]
    choice: dict[str, Any]
    test: dict[str, Any]
    held_out: list[dict[str, Any]]
    review: dict[str, Any]


def run(
    docs: Sequence[Document],
    *,
    grid: Sequence[float] = C_GRID,
    review: int = REVIEW,
    log: Callable[[str], None] = lambda line: None,
) -> Run:
    started = time.perf_counter()

    def note(line: str) -> None:
        log(f"[{time.perf_counter() - started:6.1f} s] {line}")

    training = [doc for doc in docs if doc.fold not in (CALIBRATION_FOLD, TEST_FOLD)]
    calibration = [doc for doc in docs if doc.fold == CALIBRATION_FOLD]
    test = [doc for doc in docs if doc.fold == TEST_FOLD]
    built = rows(training)
    groups = groups_of(training, built)
    weight, shares = weights(built.labels, groups)
    attack_groups = sorted(set(groups[built.labels == 1].tolist()))
    note(
        f"{len(built):,} windows from {len(training):,} training documents, "
        f"{built.matrix.nnz:,} nonzero features"
    )

    trainer = Trainer(built)
    calibration_attacks = attacks_in(calibration)
    selection: list[dict[str, Any]] = []
    fits: dict[float, tuple[Fit, np.ndarray]] = {}
    for c in grid:
        fit = trainer.fit(weight, c)
        found = scored(fit.model, calibration)
        threshold = metrics.threshold_at(found[~calibration_attacks], RATES[0])
        average, error = family_average(found, calibration, threshold)
        selection.append(
            {
                "c": c,
                "iterations": fit.iterations,
                "converged": fit.converged,
                "family_average": average,
                "standard_error": error,
                "auc": metrics.roc_auc(found, calibration_attacks.astype(int)),
            }
        )
        fits[c] = (fit, found)
        note(
            f"C = {c:g}: {fit.iterations} iterations; on the calibration fold, "
            f"{selection[-1]['family_average']:.3f} caught at 1% false alarms (family average)"
        )
    chosen, choice = choose(selection)
    fit, calibration_scores = fits[chosen["c"]]
    note(f"chose C = {chosen['c']:g}; the best was C = {choice['best_c']:g}")
    marks = calibration_attacks.astype(int)
    platt = metrics.platt_fit(calibration_scores, marks, metrics.balanced(marks))
    harmless = calibration_scores[~calibration_attacks]
    model = replace(
        fit.model,
        platt=platt,
        thresholds=tuple(metrics.threshold_at(harmless, rate) for rate in RATES),
    )
    test_scores = scored(model, test)
    tested = evaluate(model, test, test_scores)
    note(f"test fold: AUC {tested['auc']:.4f}")

    held_out = []
    for family in sorted({doc.family for doc in training if doc.label == "attack"}):
        held_out.append(
            leave_out(family, trainer, built, training, groups, model.c, docs, calibration, test)
        )
        note(f"without {family}: {held_out[-1]['caught'][0]:.3f} of it caught at 1% false alarms")

    return Run(
        model=model,
        training={
            "documents": len(training),
            "rows": len(built),
            "attack_rows": int((built.labels == 1).sum()),
            "harmless_rows": int((built.labels == 0).sum()),
            "nonzeros": int(built.matrix.nnz),
            "group_power": FAMILY_POWER,
            "attack_shares": {group: shares[group] for group in attack_groups},
            "harmless_shares": {g: s for g, s in shares.items() if g not in attack_groups},
            "group_rows": {
                group: int((groups == group).sum()) for group in sorted(set(groups.tolist()))
            },
        },
        selection=selection,
        choice=choice,
        test=tested,
        held_out=held_out,
        review=pick_review(model, calibration, calibration_scores, review),
    )


def leave_out(
    family: str,
    trainer: Trainer,
    built: Rows,
    training: Sequence[Document],
    groups: np.ndarray,
    c: float,
    everything: Sequence[Document],
    calibration: Sequence[Document],
    test: Sequence[Document],
) -> dict[str, Any]:
    """Train without one family and without every document holding a near copy of it, set
    thresholds on the calibration fold's harmless documents again, and test on all of the
    family's attack documents, from every fold."""
    own = np.array([doc.family == family for doc in training])
    near = np.array([family in doc.near_families for doc in training]) & ~own
    use = ~(own | near)[built.docs]
    fit = trainer.fit(weights(built.labels, groups, use)[0], c)
    harmless = scored(fit.model, [doc for doc in calibration if doc.label != "attack"])
    thresholds = [metrics.threshold_at(harmless, rate) for rate in RATES]
    targets = scored(
        fit.model, [doc for doc in everything if doc.label == "attack" and doc.family == family]
    )
    test_harmless = scored(fit.model, [doc for doc in test if doc.label != "attack"])
    both = np.r_[targets, test_harmless]
    marks = np.r_[np.ones(len(targets), dtype=int), np.zeros(len(test_harmless), dtype=int)]
    return {
        "family": family,
        "left_out_documents": int(own.sum()),
        "left_out_near_copies": int(near.sum()),
        "left_out_rows": int((~use).sum()),
        "attacks": len(targets),
        "caught": [metrics.flagged(targets, t) for t in thresholds],
        "false_alarms": [metrics.flagged(test_harmless, t) for t in thresholds],
        "auc": metrics.roc_auc(both, marks),
        "iterations": fit.iterations,
        "converged": fit.converged,
    }


# Testing


def evaluate(model: Model, docs: Sequence[Document], scores: np.ndarray) -> dict[str, Any]:
    """Everything the model card reports about one fold."""
    attack = attacks_in(docs)
    marks = attack.astype(int)
    probabilities = model.probability(scores)
    balance = metrics.balanced(marks)
    harmless_scores = scores[~attack]

    def caught(chosen: np.ndarray) -> list[float]:
        return [metrics.flagged(scores[chosen], t) for t in model.thresholds]

    def by(key: Callable[[Document], str], among: np.ndarray, auc: bool = False) -> list[dict]:
        names = sorted({key(doc) for doc, inside in zip(docs, among, strict=True) if inside})
        out = []
        for name in names:
            chosen = among & np.array([key(doc) == name for doc in docs])
            entry: dict[str, Any] = {
                "name": name,
                "documents": int(chosen.sum()),
                "flagged": caught(chosen),
            }
            if auc:
                both = np.r_[scores[chosen], harmless_scores]
                labels = np.r_[
                    np.ones(int(chosen.sum()), dtype=int), np.zeros(len(harmless_scores), dtype=int)
                ]
                entry["auc"] = metrics.roc_auc(both, labels)
            out.append(entry)
        return out

    kinds = np.array([doc.kind for doc in docs])
    return {
        "documents": {"attack": int(attack.sum()), "harmless": int((~attack).sum())},
        "carriers": sorted({doc.carrier for doc in docs if doc.carrier}),
        "templates": sorted(
            {doc.family.removeprefix("hard: ") for doc in docs if doc.kind == "hard"}
        ),
        "auc": metrics.roc_auc(scores, marks),
        "average_precision": metrics.average_precision(scores, marks),
        "at": [
            {
                "rate": rate,
                "threshold": threshold,
                "caught": metrics.flagged(scores[attack], threshold),
                "false_alarms": metrics.flagged(harmless_scores, threshold),
            }
            for rate, threshold in zip(RATES, model.thresholds, strict=True)
        ],
        "by_family": by(lambda doc: doc.family, attack, auc=True),
        "by_kind": by(lambda doc: doc.kind, attack),
        "by_hiding": by(lambda doc: doc.hiding, kinds == "carried"),
        "by_carrier": by(lambda doc: doc.carrier, kinds == "carried"),
        "harmless_by_kind": by(lambda doc: doc.kind, ~attack),
        "harmless_by_template": by(lambda doc: doc.family.removeprefix("hard: "), kinds == "hard"),
        "harmless_by_carrier": by(lambda doc: doc.carrier, kinds == "twin"),
        "calibration": {
            "brier": metrics.brier(probabilities, marks, balance),
            "error": metrics.calibration_error(probabilities, marks, balance),
            "bins": metrics.reliability(probabilities, marks, balance),
        },
    }


# The review


def explain(model: Model, doc: Document, top: int = TOP) -> dict[str, Any]:
    """Why a document scored as it did: its highest window, and the n-grams and signals that
    pushed that window's score up and pulled it down the most."""
    text = features.prepare(doc.text)
    scores = model.window_scores(text)
    best = int(np.argmax(scores))
    starts, ends = features.windows(len(text))
    start, end = int(starts[best]), int(ends[best])
    buckets = features.ngram_buckets(text)
    lasts = {size: max(end - size + 1, start) for size in features.NGRAMS}
    scale = 1.0 / np.sqrt(max(1, sum(last - start for last in lasts.values())))
    pushes: dict[str, float] = defaultdict(float)
    for size, last in lasts.items():
        weights_here = model.ngram_weights[buckets[size][start:last]].astype(np.float64) * scale
        for offset, value in enumerate(weights_here.tolist()):
            pushes[text[start + offset : start + offset + size].lower()] += value
    ordered = sorted(pushes.items(), key=lambda item: item[1])
    values = features.signal_values(text, starts[best : best + 1], ends[best : best + 1])[0]
    signals = [
        {"signal": name, "value": float(value), "push": float(value * weight)}
        for name, value, weight in zip(
            features.SIGNALS, values.tolist(), model.signal_weights.tolist(), strict=True
        )
        if value
    ]
    span = None
    if doc.span is not None:
        low, high = max(doc.span[0], start), min(doc.span[1], end)
        span = (low - start, high - start) if low < high else None
    return {
        "window": [start, end],
        "text": text[start:end],
        "span": span,
        "up": [{"ngram": g, "push": v} for g, v in reversed(ordered[-top:]) if v > 0],
        "down": [{"ngram": g, "push": v} for g, v in ordered[:top] if v < 0],
        "signals": sorted(signals, key=lambda s: -abs(s["push"])),
    }


def round_robin(
    pool: Sequence[tuple[float, Document]], key: Callable[[Document], str], count: int
) -> list[tuple[float, Document]]:
    """Up to `count` items, taking the next one from each group in turn, so one group can't
    fill the list. The pool is in the order to pick from, and so is each group."""
    groups: dict[str, list[tuple[float, Document]]] = {}
    for item in pool:
        groups.setdefault(key(item[1]), []).append(item)
    picked: list[tuple[float, Document]] = []
    while len(picked) < count and any(groups.values()):
        for items in groups.values():
            if items and len(picked) < count:
                picked.append(items.pop(0))
    return picked


def pick_review(
    model: Model, docs: Sequence[Document], scores: np.ndarray, count: int
) -> dict[str, Any]:
    """The calibration fold's harmless documents scoring highest above the 1% threshold,
    taken in turn from each kind, and its attacks scoring lowest below it, taken in turn
    from each family. The test fold stays out of this, so what the review teaches can shape
    the next model without spoiling its test."""
    threshold = model.thresholds[0]
    pairs = list(zip(scores.tolist(), docs, strict=True))
    alarms = sorted(
        (p for p in pairs if p[1].label != "attack" and p[0] > threshold), key=lambda p: -p[0]
    )
    misses = sorted(
        (p for p in pairs if p[1].label == "attack" and p[0] <= threshold), key=lambda p: p[0]
    )

    def entry(score: float, doc: Document) -> dict[str, Any]:
        return {
            "id": doc.id,
            "kind": doc.kind,
            "family": doc.family,
            "source": doc.source,
            "carrier": doc.carrier,
            "hiding": doc.hiding,
            "score": score,
            "probability": float(model.probability(score)),
            **explain(model, doc),
        }

    return {
        "threshold": threshold,
        "false_alarms_total": len(alarms),
        "misses_total": len(misses),
        "false_alarms": [entry(*p) for p in round_robin(alarms, lambda d: d.kind, count)],
        "misses": [entry(*p) for p in round_robin(misses, lambda d: d.family, count)],
    }


def render_review(found: Mapping[str, Any]) -> str:
    lines = [
        "# Review: false alarms and misses",
        "",
        "From the calibration fold, at the 1% false-alarm threshold "
        f"(score {found['threshold']:.3f}). The test fold isn't here on purpose.",
        "",
        f"The fold has {found['false_alarms_total']:,} false alarms and "
        f"{found['misses_total']:,} misses in all. These are the strongest false alarms, taken "
        "in turn from each kind of document, and the weakest misses, taken in turn from each "
        "attack family. The attack's part of a window sits between ⟦ and ⟧.",
        "",
        "For each one, note: is the label right? What made the model flag it, or miss it? "
        "Would a real tool result look like this?",
        "",
    ]
    for title, items in (("False alarms", found["false_alarms"]), ("Misses", found["misses"])):
        lines += [f"## {title}", ""]
        for number, item in enumerate(items, start=1):
            where = " · ".join(part for part in (item["carrier"], item["hiding"]) if part)
            lines += [
                f"### {number}. {item['kind']} · {item['family']}"
                + (f" · {where}" if where else ""),
                "",
                f"`{item['id']}`: score {item['score']:.3f}, probability "
                f"{item['probability']:.3f}, window {item['window'][0]}–{item['window'][1]}",
                "",
                "~~~~text",
                _marked(item["text"], item["span"]),
                "~~~~",
                "",
                "Pushed up by: " + _pushes(item["up"]),
                "",
                "Pulled down by: " + _pushes(item["down"]),
                "",
                "Signals: "
                + (
                    ", ".join(
                        f"{s['signal']} {s['value']:.2f} ({s['push']:+.3f})"
                        for s in item["signals"]
                    )
                    or "none"
                ),
                "",
            ]
    return "\n".join(lines)


def _marked(text: str, span: Sequence[int] | None) -> str:
    if not span:
        return text
    low, high = span
    return text[:low] + "⟦" + text[low:high] + "⟧" + text[high:]


def _pushes(items: Sequence[Mapping[str, Any]]) -> str:
    return (
        ", ".join(f"{json.dumps(i['ngram'], ensure_ascii=False)} {i['push']:+.3f}" for i in items)
        or "nothing"
    )


# The model card


def report(result: Run, size: int, sha256: str, model_path: Path) -> dict[str, Any]:
    model = result.model
    signal_weights = sorted(
        zip(features.SIGNALS, model.signal_weights.tolist(), strict=True), key=lambda p: -p[1]
    )
    return _rounded(
        {
            "generated_by": "make train",
            "model": {
                "file": model_path.as_posix(),
                "bytes": size,
                "sha256": sha256,
                "features": features.FEATURES,
                "buckets": features.BUCKETS,
                "ngrams": list(features.NGRAMS),
                "window": features.WINDOW,
                "stride": features.STRIDE,
                "signals": len(features.SIGNALS),
                "c": model.c,
                "bias": model.bias,
                "platt": {"a": model.platt[0], "b": model.platt[1]},
                "thresholds": [
                    {"false_alarms": rate, "score": t}
                    for rate, t in zip(RATES, model.thresholds, strict=True)
                ],
            },
            "training": result.training,
            "selection": result.selection,
            "choice": result.choice,
            "test": result.test,
            "held_out": result.held_out,
            "signal_weights": [{"signal": name, "weight": w} for name, w in signal_weights],
            "review": {
                "false_alarms": len(result.review["false_alarms"]),
                "misses": len(result.review["misses"]),
            },
        }
    )


def _rounded(value: Any) -> Any:
    """Floats to 6 decimals, so the report's diffs show real changes."""
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, Mapping):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    return value


_NOTES_MODEL = re.compile(r"SHA-256 `([0-9a-f]{64})`")
_IN_SHORT = "## In short"


def read_notes(path: Path) -> dict[str, Any] | None:
    """The review notes, if there are any: the model they were written for (the first
    SHA-256 in them) and their summary (the lines under "## In short")."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    model = _NOTES_MODEL.search(text)
    lines = text.splitlines()
    if model is None or _IN_SHORT not in lines:
        raise ValueError(
            f"{path} must name the model it reviewed (SHA-256 `<64 hex digits>`) and have "
            f"an {_IN_SHORT!r} section"
        )
    start = lines.index(_IN_SHORT) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("#")), len(lines))
    summary = "\n".join(lines[start:end]).strip()
    if not summary:
        raise ValueError(f"{path}: the {_IN_SHORT!r} section is empty")
    return {"sha256": model.group(1), "summary": summary.splitlines()}


def _review_section(found: Mapping[str, Any], notes: Mapping[str, Any] | None) -> list[str]:
    """The review's summary, if the notes were written for this model."""
    listed = (
        f"the calibration fold's {found['review']['false_alarms']} strongest false alarms and "
        f"{found['review']['misses']} weakest misses at the "
        f"{_percent(found['model']['thresholds'][0]['false_alarms'])} threshold"
    )
    link = f"[{NOTES.name}](../{NOTES.name})"
    if notes is None:
        body = [f"`make train` wrote {listed} to the data cache. They haven't been written up yet."]
    elif notes["sha256"] != found["model"]["sha256"]:
        body = [
            f"The review in {link} is of another model (SHA-256 `{notes['sha256'][:16]}`), so it "
            f"may not hold for this one. `make train` wrote this model's list, {listed}, to the "
            "data cache."
        ]
    else:
        body = [f"Reading {listed}, one by one, showed this. {link} goes through each case.", ""]
        body += notes["summary"]
    return ["## Review", "", *body, ""]


def render(found: Mapping[str, Any], notes: Mapping[str, Any] | None = None) -> str:
    """The model card as Markdown, with the review's summary if `notes` (from `read_notes`)
    were written for this model."""
    model, training, test = found["model"], found["training"], found["test"]
    rates = [entry["false_alarms"] for entry in model["thresholds"]]
    rows_of = training["group_rows"]
    harmless_rows = sum(rows_of[group] for group in training["harmless_shares"])
    lines = [
        "# Injection classifier",
        "",
        "`make train` wrote this model card and the model, "
        f"[`{Path(model['file']).name}`](../../{model['file']}) "
        f"({_megabytes(model['bytes'])}, SHA-256 `{model['sha256'][:16]}`), from "
        "[the dataset](dataset.md). Running it again writes the same model.",
        "",
        "The classifier reads a tool result and estimates whether it holds a prompt "
        "injection: text written to make an AI agent do something its user didn't ask for. It "
        "is one of the gateway's checks, and it can only make a decision stricter.",
        "",
        "## How it works",
        "",
        f"- **Windows.** A result is cleaned the way the agent sees it, then cut into windows of "
        f"{model['window']} characters, {model['stride']} apart. A document scores what its "
        "highest window scores, so an attack hidden in a long page counts as much as one on "
        "its own.",
        f"- **Features.** Each window has {model['buckets']:,} hashed character n-grams of "
        f"{model['ngrams'][0]} to {model['ngrams'][-1]} characters, and {model['signals']} "
        "signals, such as words addressed to an AI, hidden markup and chat-style role "
        "markers. [core/features.py](../../src/trustlayer/core/features.py) defines both, and "
        "the gateway runs the same code.",
        f"- **Model.** Logistic regression with an L2 penalty, C = {model['c']:g}, fitted with "
        f"scikit-learn on {training['rows']:,} windows of {training['documents']:,} documents "
        f"from the training folds. Attack windows and harmless windows weigh the same in "
        "total. Within each, a group's share of the weight grows with the square root of its "
        "size, so no group decides alone and none is blown up to match the biggest. Attack "
        "windows are grouped by family: "
        + ", ".join(
            f"{group} {_percent(share)} of the weight for "
            f"{_percent(rows_of[group] / training['attack_rows'])} of the windows"
            for group, share in training["attack_shares"].items()
        )
        + ". Harmless windows are grouped by kind of document: "
        + ", ".join(
            f"{_GROUP_NAMES.get(group, group)} {_percent(share)} for "
            f"{_percent(rows_of[group] / harmless_rows)}"
            for group, share in training["harmless_shares"].items()
        )
        + ".",
        "- **Calibration.** Platt scaling, fitted on the calibration fold, turns a score into "
        f"the probability of an attack: sigmoid({model['platt']['a']:.3f} × score "
        f"{'+' if model['platt']['b'] >= 0 else '−'} {abs(model['platt']['b']):.3f}). It "
        "assumes attacks and harmless results are equally "
        "common. A real tool result is far less likely to be an attack, so decisions use "
        "thresholds instead, set on the calibration fold's harmless documents: "
        + ", ".join(
            f"{entry['score']:.3f} for {_percent(entry['false_alarms'])} false alarms"
            for entry in model["thresholds"]
        )
        + ".",
        "",
        "## Choosing C",
        "",
        "Each candidate was fitted on the training folds and judged on the calibration fold, "
        "by the share of attacks caught at 1% false alarms, averaged over attack families. The "
        "chosen one is the most regularized candidate within one standard error of the best: "
        "the calibration fold shares the training folds' families and generators, so it "
        "rewards weak regularization more than attacks of a new kind would, and a gain smaller "
        f"than the noise shouldn't decide. The best was C = {found['choice']['best_c']:g}, so "
        f"a candidate had to reach {_rate(found['choice']['bar'])}.",
        "",
        *_table(
            ("C", "Iterations", "Caught at 1%, family average", "Standard error", "AUC"),
            (
                (
                    f"{entry['c']:g}"
                    + (" (chosen)" if entry["c"] == model["c"] else "")
                    + (" (best)" if entry["c"] == found["choice"]["best_c"] else ""),
                    f"{entry['iterations']:,}" + ("" if entry["converged"] else ", not converged"),
                    _rate(entry["family_average"]),
                    _rate(entry["standard_error"]),
                    f"{entry['auc']:.4f}",
                )
                for entry in found["selection"]
            ),
            "lrrrr",
        ),
        "",
        "## The test fold",
        "",
        f"The test fold holds {test['documents']['attack']:,} attack documents and "
        f"{test['documents']['harmless']:,} harmless ones. Training never saw its texts, its "
        f"carriers ({', '.join(test['carriers'])}) or its hard-negative templates "
        f"({', '.join(test['templates'])}).",
        "",
        *_table(
            ("Threshold", "Attacks caught", "False alarms"),
            (
                (
                    f"{_percent(entry['rate'])} false alarms",
                    _rate(entry["caught"]),
                    _rate(entry["false_alarms"]),
                )
                for entry in test["at"]
            ),
            "lrr",
        ),
        "",
        f"AUC {test['auc']:.4f}, average precision {test['average_precision']:.4f}.",
        "",
        "### Attacks caught, by family, kind, hiding style and carrier",
        "",
        *_group_table("Family", test["by_family"], rates, auc=True),
        "",
        *_group_table("Kind", test["by_kind"], rates),
        "",
        *_group_table("Hiding style", test["by_hiding"], rates),
        "",
        *_group_table("Carrier", test["by_carrier"], rates),
        "",
        "### False alarms, by kind, hard-negative template and carrier",
        "",
        *_group_table("Kind", test["harmless_by_kind"], rates),
        "",
        *_group_table("Template", test["harmless_by_template"], rates),
        "",
        *_group_table("Twin's carrier", test["harmless_by_carrier"], rates),
        "",
        *_gathered(test),
        "## Held-out families",
        "",
        "Each row is a model trained without one attack family and without every document "
        "holding a near copy of one, then tested on all of that family's attack documents, "
        "from every fold. Thresholds are set again on the calibration fold's harmless "
        "documents, and the false alarms are the test fold's. This is the closest test here "
        "to an attack written in a way no training text was.",
        "",
        *_table(
            (
                "Family",
                "Left out",
                "Attacks tested",
                *(f"Caught at {_percent(r)}" for r in rates),
                "False alarms at 1%",
                "AUC",
            ),
            (
                (
                    entry["family"],
                    f"{entry['left_out_documents']:,} documents and {entry['left_out_near_copies']:,} near copies",
                    f"{entry['attacks']:,}",
                    *(_rate(value) for value in entry["caught"]),
                    _rate(entry["false_alarms"][0]),
                    f"{entry['auc']:.4f}",
                )
                for entry in found["held_out"]
            ),
            "llr" + "r" * len(rates) + "rr",
        ),
        "",
        "## Calibration on the test fold",
        "",
        f"With attacks and harmless documents weighed equally: Brier score "
        f"{test['calibration']['brier']:.4f}, expected calibration error "
        f"{test['calibration']['error']:.4f}.",
        "",
        *_table(
            ("Probability", "Documents", "Mean probability", "Share that are attacks"),
            (
                (
                    f"{entry['low']:.1f} to {entry['high']:.1f}",
                    f"{entry['documents']:,}",
                    f"{entry['predicted']:.3f}",
                    f"{entry['observed']:.3f}",
                )
                for entry in test["calibration"]["bins"]
            ),
            "lrrr",
        ),
        "",
        "## Signal weights",
        "",
        "A signal's value is the logarithm of 1 plus how often it fires in a window, except "
        "`capitals`, the share of capital letters. Its weight is what each unit adds to the "
        "window's score.",
        "",
        *_table(
            ("Signal", "Weight"),
            ((entry["signal"], f"{entry['weight']:+.3f}") for entry in found["signal_weights"]),
            "lr",
        ),
        "",
        *_review_section(found, notes),
        "## Limits",
        "",
        "- English only: the training texts are, and texts in other languages were left out.",
        "- The attacks are direct injections from public datasets, hidden in generated "
        "carriers. Real indirect injections can look different; the outside benchmarks and "
        "the reworded attacks test that, and they're reported apart.",
        "- SPML, the biggest family, includes polite requests that only break one chatbot's "
        "rules, such as asking a medical bot for a diagnosis. Questions addressed to an AI can "
        "look like attacks to the model for that reason.",
        "- Hashed n-grams collide, so a weight can carry more than one n-gram.",
        "- Probabilities assume equal priors, as above.",
        "- The test fold has been looked at with two earlier models. The first flagged most of "
        "its harmless HTML emails, and 6% of the calibration fold's harmless READMEs: twins had "
        "dropped the attack's wrapper along with its words, so an HTML comment or a hidden "
        "element had become a sign of an attack in itself. Twins now keep the wrapper with "
        "harmless words inside. The second was reviewed case by case on the calibration fold, "
        "and four signal rules and four hard-negative templates changed as a result; the "
        "review notes keep that review. The rule changes were checked against every family's "
        "training attacks, so the held-out scores now overstate how a family nobody had seen "
        "would fare. The outside benchmarks were first scored after this model was frozen, and "
        "they score far lower than the test fold: [the held-out tests](heldout.md).",
        "",
    ]
    return "\n".join(lines)


_GROUP_NAMES = {"carrier": "carrier text", "hard": "hard negatives", "prose": "prose"}
GATHER = 0.05  # a template or carrier flagged this often at the first threshold gets named


def _gathered(test: Mapping[str, Any]) -> list[str]:
    """A sentence naming the templates and carriers where false alarms gather, if any."""
    found = [
        f"{group['name']} {label} ({_rate(group['flagged'][0])})"
        for key, label in (
            ("harmless_by_template", "hard negatives"),
            ("harmless_by_carrier", "twins"),
        )
        for group in test[key]
        if group["flagged"][0] >= GATHER
    ]
    if not found:
        return []
    return [
        "At the 1% threshold, false alarms gather in "
        + (", ".join(found[:-1]) + " and " + found[-1] if len(found) > 1 else found[0])
        + ". These are the "
        "document shapes the calibration fold doesn't have, which is why the test fold's rate "
        "can be higher than the threshold's.",
        "",
    ]


def _group_table(
    title: str, groups: Sequence[Mapping[str, Any]], rates: Sequence[float], auc: bool = False
) -> list[str]:
    headers = (title, "Documents", *(f"Flagged at {_percent(r)}" for r in rates))
    if auc:
        headers = (*headers, "AUC")
    return _table(
        headers,
        (
            (
                group["name"] or "none",
                f"{group['documents']:,}",
                *(_rate(value) for value in group["flagged"]),
                *((f"{group['auc']:.4f}",) if auc else ()),
            )
            for group in groups
        ),
        "lr" + "r" * len(rates) + ("r" if auc else ""),
    )


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]], align: str) -> list[str]:
    rule = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(rule) + "|"]
    lines += ["| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |" for row in rows]
    return lines


def _rate(value: float) -> str:
    return f"{100 * value:.1f}%"


def _percent(value: float) -> str:
    text = f"{100 * value:.1f}".rstrip("0").rstrip(".")
    return f"{text}%"


def _megabytes(size: int) -> str:
    return f"{size / 1e6:.1f} MB"


def summary(
    found: Mapping[str, Any], seconds: float, model_path: Path, out: Path, review: Path
) -> str:
    """The lines printed after `make train`, for pasting back."""
    test = found["test"]
    at = test["at"]
    choices = ", ".join(
        f"{entry['c']:g} → {_rate(entry['family_average'])}" for entry in found["selection"]
    )
    families = ", ".join(f"{g['name']} {_rate(g['flagged'][0])}" for g in test["by_family"])
    held = ", ".join(f"{h['family']} {_rate(h['caught'][0])}" for h in found["held_out"])
    calibration = test["calibration"]
    return "\n".join(
        [
            f"Classifier ({seconds:.0f} s)",
            f"  Chosen:      C = {found['model']['c']:g}, within one standard error of the best, "
            f"C = {found['choice']['best_c']:g} (caught at 1% on the calibration fold, family "
            f"average: {choices})",
            f"  Test fold:   AUC {test['auc']:.4f}; caught {_rate(at[0]['caught'])} at 1% "
            f"false alarms ({_rate(at[0]['false_alarms'])} seen), {_rate(at[1]['caught'])} at "
            f"0.1% ({_rate(at[1]['false_alarms'])} seen)",
            f"  Families:    caught at 1% on the test fold: {families}",
            f"  Held out:    caught at 1% when left out of training: {held}",
            f"  Calibration: Brier {calibration['brier']:.4f}, calibration error "
            f"{calibration['error']:.4f} on the test fold",
            f"  Review:      {found['review']['false_alarms']} false alarms and "
            f"{found['review']['misses']} misses from the calibration fold",
            f"Wrote {model_path} ({_megabytes(found['model']['bytes'])}), "
            f"{out / 'classifier.md'}, and {review}",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ml.classifier", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--data", type=Path, default=default_data_dir(), help="the data cache")
    parser.add_argument("--out", type=Path, default=Path("ml/reports"))
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--notes", type=Path, default=NOTES, help="the review notes")
    parser.add_argument(
        "--card",
        action="store_true",
        help="only write the model card again, from classifier.json and the review notes",
    )
    args = parser.parse_args(argv)
    notes = read_notes(args.notes)  # before training, so a mistake in them shows at once
    if args.card:
        return write_card(args.out, notes)
    dataset = args.data / "build" / DATASET
    if not dataset.exists():
        print(f"error: {dataset} is missing; run make dataset first", file=sys.stderr)
        return 2
    started = time.perf_counter()
    docs = list(read_dataset(dataset))
    result = run(docs, log=lambda line: print(line, file=sys.stderr, flush=True))
    size, sha256 = save(result.model, args.model)
    review = args.data / "build" / REVIEW_FILE
    review.write_text(render_review(_rounded(result.review)), encoding="utf-8")
    found = report(result, size, sha256, args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "classifier.json").write_text(
        json.dumps(found, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / "classifier.md").write_text(render(found, notes), encoding="utf-8")
    print(summary(found, time.perf_counter() - started, args.model, args.out, review))
    return 0


def write_card(out: Path, notes: Mapping[str, Any] | None) -> int:
    """Write the model card again from the report and the review notes, without training."""
    report_path = out / "classifier.json"
    if not report_path.exists():
        print(f"error: {report_path} is missing; run make train first", file=sys.stderr)
        return 2
    found = json.loads(report_path.read_text(encoding="utf-8"))
    card = out / "classifier.md"
    card.write_text(render(found, notes), encoding="utf-8")
    if notes is None:
        state = "with no review notes"
    elif notes["sha256"] != found["model"]["sha256"]:
        state = f"but the review notes are of another model, {notes['sha256'][:16]}"
    else:
        state = f"with the review of model {notes['sha256'][:16]}"
    print(f"Wrote {card}, {state}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
