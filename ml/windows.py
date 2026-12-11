"""Training rows: one for each labelled window of a document, with its features, its label
and its weight.

The columns are the ones core/features.py defines. The first BUCKETS are the hashed
character n-grams, each count divided by the square root of the window's n-gram count, and
the last len(SIGNALS) are the signals. So a linear model fitted on these rows scores a
window exactly as `features.window_scores` does with the same weights, and that's how the
gateway will run it.

Windows that hold only a little of an attack (label -1 in `window_labels`) get no row.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ml.dataset import Document, window_labels
from trustlayer.core import features

COLUMNS = features.BUCKETS + len(features.SIGNALS)
# Within each class, a group's share of the weight grows with the square root of its size.
# Attack rows are grouped by family, so the biggest family (SPML, 87% of the attack texts)
# can't decide alone and the smallest (deepset, 1%) isn't blown up to match it. Harmless rows
# are grouped by kind of document, so the hard negatives, the only harmless text full of
# requests to people, aren't drowned out by encyclopedic prose.
FAMILY_POWER = 0.5


@dataclass(frozen=True, slots=True)
class Rows:
    """The labelled windows of some documents. Row `i` comes from `documents[docs[i]]`."""

    matrix: sp.csr_matrix
    labels: np.ndarray
    docs: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)


def rows(documents: Sequence[Document], dtype: type = np.float64, every: bool = False) -> Rows:
    """Every labelled window of these documents, as one sparse matrix. With `every`, every
    window, labelled or not, as scoring a whole document needs: a document's rows are then
    next to each other, in window order, and the left-out ones are labelled -1."""
    sizes: list[int] = []
    indices: list[np.ndarray] = []
    values: list[np.ndarray] = []
    labels: list[int] = []
    docs: list[int] = []
    for number, doc in enumerate(documents):
        found = features.window_features(doc.text)
        marks = window_labels(doc.span, found.starts, found.ends)
        scale = 1.0 / np.sqrt(np.maximum(found.ngrams, 1))
        for row in range(len(marks)) if every else np.flatnonzero(marks >= 0).tolist():
            low, high = int(found.indptr[row]), int(found.indptr[row + 1])
            signals = found.signals[row]
            on = np.flatnonzero(signals)
            indices.append(
                np.concatenate((found.indices[low:high], features.BUCKETS + on)).astype(np.int32)
            )
            values.append(
                np.concatenate((found.counts[low:high] * scale[row], signals[on])).astype(dtype)
            )
            sizes.append(high - low + len(on))
            labels.append(int(marks[row]))
            docs.append(number)
    indptr = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=indptr[1:])
    matrix = sp.csr_matrix(
        (
            np.concatenate(values) if values else np.zeros(0, dtype=dtype),
            np.concatenate(indices) if indices else np.zeros(0, dtype=np.int32),
            indptr,
        ),
        shape=(len(sizes), COLUMNS),
    )
    return Rows(matrix, np.array(labels, dtype=np.int8), np.array(docs, dtype=np.int64))


def by_document(scores: np.ndarray, docs: np.ndarray, count: int) -> np.ndarray:
    """Each document's highest row score, from rows built with `every`, so that every one
    of the `count` documents has at least one row."""
    out = np.full(count, -np.inf)
    np.maximum.at(out, docs, scores)
    return out


def groups_of(documents: Sequence[Document], built: Rows) -> np.ndarray:
    """Each row's group for `weights`: the family for an attack row, and for a harmless row
    the kind of document, with a carried document's harmless windows counted with the
    twins, since both are carrier text."""
    out = []
    for number, label in zip(built.docs.tolist(), built.labels.tolist(), strict=True):
        doc = documents[number]
        if label == 1:
            out.append(doc.family)
        else:
            out.append("carrier" if doc.kind in ("twin", "carried") else doc.kind)
    return np.array(out)


def weights(
    labels: np.ndarray,
    groups: np.ndarray,
    use: np.ndarray | None = None,
    power: float = FAMILY_POWER,
) -> tuple[np.ndarray, dict[str, float]]:
    """Training weights for the rows in `use` (all of them by default), 0 for the rest.

    Attack rows and harmless rows weigh the same in total. Within each class, a group's
    share is its row count to the power `power`, out of the sum over the class's groups, and
    the rows of a group weigh the same. The used rows' weights average 1.

    Returns the weights, and each group's share of its class's weight.
    """
    marks = np.asarray(labels)
    names = np.asarray(groups)
    chosen = np.ones(len(marks), dtype=bool) if use is None else np.asarray(use, dtype=bool)
    total = int(chosen.sum())
    out = np.zeros(len(marks), dtype=np.float64)
    shares: dict[str, float] = {}
    for label in (1, 0):
        inside = chosen & (marks == label)
        if not inside.any():
            raise ValueError("training needs both attack and harmless rows")
        counts = Counter(names[inside].tolist())
        raw = {group: count**power for group, count in counts.items()}
        for group in sorted(raw):
            share = raw[group] / sum(raw.values())
            shares[group] = share
            out[inside & (names == group)] = (total / 2) * share / counts[group]
    return out, shares
