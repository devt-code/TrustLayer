"""Train the challenger, LightGBM, on the classifier's rows, and compare it with the logistic
regression.

    uv run --group challenger python -m ml.challenger [--data DIR] [--out DIR]

Run `make train` first: the comparison reads ml/reports/classifier.json. On macOS, LightGBM
needs the OpenMP runtime, from `brew install libomp`.

LightGBM runs here, in a process without scikit-learn, because on macOS the two can load
different OpenMP libraries and crash together. The metrics come from ml/metrics.py.

The challenger gets what the logistic regression got: the same rows and weights, thresholds
set the same way on the calibration fold, the same test fold, and each attack family held
out in turn. It earns a place in the gateway only if it catches more of the held-out
families at 1% false alarms, by at least MARGIN on average. It has to win by that much
because it would cost more there: a tree evaluator in the gateway, and every window's full
features instead of running sums of weights.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ml import metrics
from ml.classifier import RATES, _percent, _rate, _rounded, _table, attacks_in
from ml.dataset import CALIBRATION_FOLD, DATASET, TEST_FOLD, Document, read_dataset
from ml.fetch import default_data_dir
from ml.windows import Rows, by_document, groups_of, rows, weights

MARGIN = 0.02  # how much more of the held-out families, on average, it must catch at 1%
PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.3,
    "lambda_l2": 1.0,
    "max_bin": 63,
    "deterministic": True,
    "force_row_wise": True,
    "seed": 0,
    "verbosity": -1,
}
ROUNDS = 400
PATIENCE = 25  # rounds without improvement on the calibration fold before stopping
CHUNK = 4_000  # documents scored at a time, to keep memory down


def fit(train: Rows, train_weight: np.ndarray, valid: Rows, valid_weight: np.ndarray) -> Any:
    """A booster trained on `train`, stopped early on `valid`'s weighted log loss."""
    import lightgbm as lgb

    train_set = lgb.Dataset(train.matrix, label=train.labels, weight=train_weight)
    valid_set = lgb.Dataset(
        valid.matrix, label=valid.labels, weight=valid_weight, reference=train_set
    )
    return lgb.train(
        PARAMS,
        train_set,
        num_boost_round=ROUNDS,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
    )


def subset(built: Rows, use: np.ndarray) -> Rows:
    return Rows(built.matrix[use], built.labels[use], built.docs[use])


class Scorer:
    """Scores whole documents with a booster: every window, and each document by its
    highest window, as the classifier scores them. Builds the rows once."""

    def __init__(self, docs: Sequence[Document]) -> None:
        self.parts = [
            rows(docs[start : start + CHUNK], dtype=np.float32, every=True)
            for start in range(0, len(docs), CHUNK)
        ]
        self.sizes = [min(CHUNK, len(docs) - start) for start in range(0, len(docs), CHUNK)]

    def __call__(self, booster: Any) -> np.ndarray:
        found = [
            by_document(
                booster.predict(part.matrix, raw_score=True, num_iteration=booster.best_iteration),
                part.docs,
                size,
            )
            for part, size in zip(self.parts, self.sizes, strict=True)
        ]
        return np.concatenate(found) if found else np.zeros(0)


def score_once(booster: Any, docs: Sequence[Document]) -> np.ndarray:
    """Like Scorer, for documents scored only once, so no rows are kept."""
    found = []
    for start in range(0, len(docs), CHUNK):
        part = rows(docs[start : start + CHUNK], dtype=np.float32, every=True)
        raw = booster.predict(part.matrix, raw_score=True, num_iteration=booster.best_iteration)
        found.append(by_document(raw, part.docs, len(docs[start : start + CHUNK])))
    return np.concatenate(found) if found else np.zeros(0)


def run(docs: Sequence[Document], log: Callable[[str], None] = lambda line: None) -> dict[str, Any]:
    started = time.perf_counter()

    def note(line: str) -> None:
        log(f"[{time.perf_counter() - started:6.1f} s] {line}")

    training = [doc for doc in docs if doc.fold not in (CALIBRATION_FOLD, TEST_FOLD)]
    calibration = [doc for doc in docs if doc.fold == CALIBRATION_FOLD]
    test = [doc for doc in docs if doc.fold == TEST_FOLD]
    built = rows(training, dtype=np.float32)
    groups = groups_of(training, built)
    valid = rows(calibration, dtype=np.float32)
    valid_groups = groups_of(calibration, valid)
    calibration_scorer, test_scorer = Scorer(calibration), Scorer(test)
    calibration_attacks, test_attacks = attacks_in(calibration), attacks_in(test)
    note(f"{len(built):,} training windows and {len(valid):,} calibration windows")

    booster = fit(
        built, weights(built.labels, groups)[0], valid, weights(valid.labels, valid_groups)[0]
    )
    harmless = calibration_scorer(booster)[~calibration_attacks]
    thresholds = [metrics.threshold_at(harmless, rate) for rate in RATES]
    test_scores = test_scorer(booster)
    marks = test_attacks.astype(int)
    tested = {
        "rounds": int(booster.best_iteration),
        "auc": metrics.roc_auc(test_scores, marks),
        "average_precision": metrics.average_precision(test_scores, marks),
        "at": [
            {
                "rate": rate,
                "threshold": threshold,
                "caught": metrics.flagged(test_scores[test_attacks], threshold),
                "false_alarms": metrics.flagged(test_scores[~test_attacks], threshold),
            }
            for rate, threshold in zip(RATES, thresholds, strict=True)
        ],
        "by_family": [
            {
                "name": family,
                "flagged": [
                    metrics.flagged(
                        test_scores[test_attacks & np.array([d.family == family for d in test])], t
                    )
                    for t in thresholds
                ],
            }
            for family in sorted({d.family for d in test if d.label == "attack"})
        ],
    }
    note(f"{tested['rounds']} rounds; test fold AUC {tested['auc']:.4f}")

    held_out = []
    for family in sorted({doc.family for doc in training if doc.label == "attack"}):
        own = np.array([doc.family == family for doc in training])
        near = np.array([family in doc.near_families for doc in training]) & ~own
        use = ~(own | near)[built.docs]
        kept = np.array([d.family != family and family not in d.near_families for d in calibration])
        part, part_valid = subset(built, use), subset(valid, kept[valid.docs])
        found = fit(
            part,
            weights(part.labels, groups[use])[0],
            part_valid,
            weights(part_valid.labels, valid_groups[kept[valid.docs]])[0],
        )
        harmless = calibration_scorer(found)[~calibration_attacks]
        limits = [metrics.threshold_at(harmless, rate) for rate in RATES]
        targets = score_once(
            found, [doc for doc in docs if doc.label == "attack" and doc.family == family]
        )
        test_harmless = test_scorer(found)[~test_attacks]
        both = np.r_[targets, test_harmless]
        labels = np.r_[np.ones(len(targets), dtype=int), np.zeros(len(test_harmless), dtype=int)]
        held_out.append(
            {
                "family": family,
                "rounds": int(found.best_iteration),
                "attacks": len(targets),
                "caught": [metrics.flagged(targets, t) for t in limits],
                "false_alarms": [metrics.flagged(test_harmless, t) for t in limits],
                "auc": metrics.roc_auc(both, labels),
            }
        )
        note(f"without {family}: {held_out[-1]['caught'][0]:.3f} of it caught at 1% false alarms")
    return {"params": PARAMS, "test": tested, "held_out": held_out}


def compare(challenger: Mapping[str, Any], logistic: Mapping[str, Any]) -> dict[str, Any]:
    """The verdict: the family averages of the held-out catch rate at 1%, and whether the
    challenger's beats the logistic regression's by MARGIN."""
    mine = {entry["family"]: entry["caught"][0] for entry in challenger["held_out"]}
    theirs = {entry["family"]: entry["caught"][0] for entry in logistic["held_out"]}
    if set(mine) != set(theirs):
        raise ValueError("the two runs held out different families; run make train again")
    lightgbm = float(np.mean(list(mine.values())))
    regression = float(np.mean(list(theirs.values())))
    return {
        "families": sorted(mine),
        "logistic": regression,
        "lightgbm": lightgbm,
        "difference": lightgbm - regression,
        "margin": MARGIN,
        "earns_a_place": lightgbm - regression >= MARGIN,
    }


def report(challenger: Mapping[str, Any], logistic: Mapping[str, Any]) -> dict[str, Any]:
    return _rounded(
        {
            "generated_by": "make challenger",
            "against": {"file": "classifier.json", "model": logistic["model"]["sha256"]},
            **challenger,
            "comparison": compare(challenger, logistic),
        }
    )


def render(found: Mapping[str, Any], logistic: Mapping[str, Any]) -> str:
    verdict = found["comparison"]
    theirs = {entry["family"]: entry for entry in logistic["held_out"]}
    test, other = found["test"], logistic["test"]
    outcome = (
        "LightGBM earns its place: it catches more of the held-out families by at least the margin."
        if verdict["earns_a_place"]
        else "The logistic regression stays: LightGBM doesn't catch enough more of the held-out "
        "families to make up for what it would cost the gateway."
    )
    return "\n".join(
        [
            "# Challenger: LightGBM",
            "",
            "`make challenger` wrote this report. LightGBM trained on the same windows, with the "
            "same weights, as [the classifier](classifier.md), and was tested the same way. It "
            "earns a place in the gateway only if it catches more attacks from the held-out "
            f"families at 1% false alarms, by at least {100 * verdict['margin']:.0f} points on "
            "average, because it would cost more there: a tree evaluator, and every window's "
            "full features instead of running sums of weights.",
            "",
            f"**{outcome}** Held-out families caught at 1% false alarms, on average: logistic "
            f"regression {_rate(verdict['logistic'])}, LightGBM {_rate(verdict['lightgbm'])} "
            f"({100 * verdict['difference']:+.1f} points).",
            "",
            "## Held-out families",
            "",
            *_table(
                ("Family", "Logistic regression", "LightGBM", "LightGBM rounds", "LightGBM AUC"),
                (
                    (
                        entry["family"],
                        _rate(theirs[entry["family"]]["caught"][0]),
                        _rate(entry["caught"][0]),
                        f"{entry['rounds']:,}",
                        f"{entry['auc']:.4f}",
                    )
                    for entry in found["held_out"]
                ),
                "lrrrr",
            ),
            "",
            "## The test fold",
            "",
            *_table(
                ("Measure", "Logistic regression", "LightGBM"),
                (
                    ("AUC", f"{other['auc']:.4f}", f"{test['auc']:.4f}"),
                    (
                        "Average precision",
                        f"{other['average_precision']:.4f}",
                        f"{test['average_precision']:.4f}",
                    ),
                    *(
                        (
                            f"Caught at {_percent(mine['rate'])} false alarms",
                            _rate(theirs_at["caught"]),
                            _rate(mine["caught"]),
                        )
                        for mine, theirs_at in zip(test["at"], other["at"], strict=True)
                    ),
                ),
                "lrr",
            ),
            "",
            "## Settings",
            "",
            f"{test['rounds']} boosting rounds on the full training folds, stopped early on the "
            "calibration fold's weighted log loss. Parameters: "
            + ", ".join(f"`{key}` {value}" for key, value in found["params"].items())
            + ".",
            "",
        ]
    )


def summary(
    found: Mapping[str, Any], logistic: Mapping[str, Any], seconds: float, out: Path
) -> str:
    verdict = found["comparison"]
    test, other = found["test"], logistic["test"]
    return "\n".join(
        [
            f"Challenger ({seconds:.0f} s)",
            f"  Rounds:    {test['rounds']} (stopped early on the calibration fold)",
            f"  Test fold: AUC {other['auc']:.4f} logistic, {test['auc']:.4f} LightGBM; caught at "
            f"1%: {_rate(other['at'][0]['caught'])} logistic, {_rate(test['at'][0]['caught'])} LightGBM",
            f"  Held out:  caught at 1%, family average: {_rate(verdict['logistic'])} logistic, "
            f"{_rate(verdict['lightgbm'])} LightGBM ({100 * verdict['difference']:+.1f} points; "
            f"it needs {100 * verdict['margin']:+.0f})",
            "  Verdict:   "
            + (
                "LightGBM earns its place"
                if verdict["earns_a_place"]
                else "the logistic regression stays"
            ),
            f"Wrote {out / 'challenger.md'}",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ml.challenger", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--data", type=Path, default=default_data_dir(), help="the data cache")
    parser.add_argument("--out", type=Path, default=Path("ml/reports"))
    args = parser.parse_args(argv)
    dataset, against = args.data / "build" / DATASET, args.out / "classifier.json"
    for needed, target in ((dataset, "make dataset"), (against, "make train")):
        if not needed.exists():
            print(f"error: {needed} is missing; run {target} first", file=sys.stderr)
            return 2
    try:
        import lightgbm  # noqa: F401
    except (ImportError, OSError) as exc:  # OSError: libomp missing on macOS
        print(
            f"error: LightGBM can't load ({exc}). On macOS, run brew install libomp first.",
            file=sys.stderr,
        )
        return 2
    started = time.perf_counter()
    logistic = json.loads(against.read_text(encoding="utf-8"))
    docs = list(read_dataset(dataset))
    found = report(run(docs, log=lambda line: print(line, file=sys.stderr, flush=True)), logistic)
    (args.out / "challenger.json").write_text(
        json.dumps(found, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / "challenger.md").write_text(render(found, logistic), encoding="utf-8")
    print(summary(found, logistic, time.perf_counter() - started, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
