"""Trained model files, and the code that reads them for the core.

ml/classifier.py writes injection.npz and ml/scorecard.py writes scorecard.json; the
gateway, the demo and the eval read them here, once, and hand the core plain values.
Reading a file is the shell's job: the core never touches the disk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from trustlayer.core import features, scorecard
from trustlayer.core.classifier import Classifier
from trustlayer.core.scorecard import Scorecard

INJECTION = Path(__file__).with_name("injection.npz")
SCORECARD = Path(__file__).with_name("scorecard.json")
POSSIBLE_RATE = 0.01  # the false-alarm rate a possible injection's threshold was set at
LIKELY_RATE = 0.001  # and a likely one's


def load_injection(path: Path = INJECTION) -> Classifier:
    """The injection classifier, ready for the core. Refuses a model trained on other
    features, since its weights would score the wrong numbers."""
    with np.load(path, allow_pickle=False) as found:
        signals = tuple(str(name) for name in found["signals"])
        if int(found["features"]) != features.FEATURES or signals != features.SIGNALS:
            raise ValueError(f"{path} was trained on other features; train it again")
        thresholds = dict(zip(found["rates"].tolist(), found["thresholds"].tolist(), strict=True))
        if POSSIBLE_RATE not in thresholds or LIKELY_RATE not in thresholds:
            raise ValueError(f"{path} has no thresholds for 1% and 0.1% false alarms")
        return Classifier(
            ngram_weights=found["ngram_weights"],
            signal_weights=found["signal_weights"],
            bias=float(found["bias"]),
            possible=float(thresholds[POSSIBLE_RATE]),
            likely=float(thresholds[LIKELY_RATE]),
        )


def load_scorecard(path: Path = SCORECARD) -> Scorecard:
    """The risk scorecard the gateway runs: weights fitted on every call of the benchmark."""
    found = _read_scorecard(path)
    return Scorecard(tuple(found["weights"]), float(found["bias"]), float(found["threshold"]))


def load_scorecard_folds(path: Path = SCORECARD) -> dict[str, Scorecard]:
    """Each benchmark scenario's own scorecard, with weights fitted without that scenario's
    attack family, or without that normal task, so the eval never grades the scorecard on
    calls it learned from. Only the eval uses these."""
    found = _read_scorecard(path)
    threshold = float(found["threshold"])
    return {
        scenario: Scorecard(tuple(fold["weights"]), float(fold["bias"]), threshold)
        for scenario, fold in found["out_of_fold"].items()
    }


def _read_scorecard(path: Path) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if tuple(found["signals"]) != scorecard.SIGNALS:
        raise ValueError(f"{path} was trained on other signals; train it again")
    return found
