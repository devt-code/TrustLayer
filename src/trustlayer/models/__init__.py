"""Trained model files, and the code that reads them for the core.

ml/classifier.py writes injection.npz; the gateway, the demo and the eval read it here,
once, and hand the core plain arrays. Reading a file is the shell's job: the core never
touches the disk.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from trustlayer.core import features
from trustlayer.core.classifier import Classifier

INJECTION = Path(__file__).with_name("injection.npz")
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
