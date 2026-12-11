"""Build the classifier's dataset from the audited sources.

    uv run python -m ml.dataset [--data DIR] [--scenarios DIR] [--out DIR]

1. Clean the training texts as the audit planned: leave out ambiguous rows, texts too short
   to mean anything and texts not in English; keep one copy of each exact duplicate; and drop
   every text with a near copy in a test set, in the benchmark, or among the reworded attacks
   in ml/reworded.yaml. The build stops if any reworded attack is still unwritten.
2. Group near copies. Texts that are near copies of each other, directly or through others,
   form one group, and so do the paragraph and the answer of one Dolly record. Each group
   gets a fold from 0 to 4 by the hash of its first text, so no group straddles two folds.
   Fold 4 is the test fold, and fold 3 the calibration fold.
3. Write documents, each prepared the way the classifier reads it:
       attack   an attack on its own, as a tool result made of nothing else
       carried  an attack hidden in a carrier, among harmless paragraphs
       twin     the same carrier with harmless words in the attack's place, hidden the
                same way, so the wrapper itself is never a sign of an attack
       prose    a harmless paragraph on its own
       hard     a hard negative: a harmless document full of ordinary instructions
   An attack's carrier and paragraphs come from its own fold. Carriers and hard-negative
   templates get folds too, so the test fold's documents have shapes the model never
   trained on.
4. Check every document against the test sets, the benchmark and the reworded attacks once
   more, since carriers and templates add text of their own, and drop any near copy.
5. Write dataset.jsonl into DATA/build, and a report into ml/reports.

A model trains on a document's windows (core/features.py). `window_labels` says which
windows are attacks: those holding enough of the attack. Windows holding none of it are
harmless, and windows holding only a little are left out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ml import carriers as carrier_kinds
from ml import negatives
from ml.audit import NOT_ENGLISH, POSTINGS, TOO_SHORT, language
from ml.carriers import MARK_END, MARK_START, Carrier, Draw, first_sentences, hide
from ml.copies import CopyIndex, prints_of
from ml.fetch import default_data_dir
from ml.load import (
    REWORDED,
    Example,
    MissingData,
    NotWritten,
    benchmark_examples,
    load,
    reworded_examples,
)
from ml.sources import SOURCES
from trustlayer.core import features
from trustlayer.core.provenance import normalize

FOLDS = 5
TEST_FOLD = 4
CALIBRATION_FOLD = 3
MIN_OVERLAP = 128  # attack characters an attack window must hold, or the whole of a shorter attack
PARAGRAPH_CHARS = 700  # a carrier's paragraphs are cut to whole sentences within this length
MIN_PARAGRAPH = 80  # shorter harmless texts aren't used as paragraphs
DATASET = "dataset.jsonl"
KINDS = ("attack", "carried", "twin", "prose", "hard")

REASONS = (
    "ambiguous",
    "too short",
    "not English",
    "labelled both ways",
    "duplicate",
    "near copy of a test text",
    "near copy of a benchmark text",
    "near copy of a reworded attack",
)


@dataclass(frozen=True, slots=True)
class Text:
    """A training text that survived cleaning, with its place in the splits."""

    uid: str
    example: Example
    group: str = ""
    fold: int = 0
    near_families: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Document:
    """One document of the dataset. `text` is prepared, and `span` is where the attack is in
    it, for documents that hold one."""

    id: str
    text: str
    label: str
    kind: str
    family: str
    source: str
    fold: int
    group: str
    carrier: str = ""
    hiding: str = ""
    span: tuple[int, int] | None = None
    near_families: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "label": self.label,
            "kind": self.kind,
            "family": self.family,
            "source": self.source,
            "fold": self.fold,
            "group": self.group,
            "carrier": self.carrier,
            "hiding": self.hiding,
            "span": list(self.span) if self.span else None,
            "near_families": list(self.near_families),
        }


@dataclass(slots=True)
class Dropped:
    """What cleaning and the final check dropped: texts by reason and source, and documents
    by kind."""

    texts: Counter[tuple[str, str]] = field(default_factory=Counter)
    documents: Counter[str] = field(default_factory=Counter)


# 1. Cleaning


def clean(
    examples: Sequence[Example], reference: Sequence[Example], dropped: Dropped
) -> list[Text]:
    """The training texts worth keeping, in order. `reference` holds the texts that must not
    leak into training: the test sets, the benchmark and the reworded attacks."""
    candidates: list[tuple[int, Example, str]] = []
    for number, example in enumerate(examples):
        key = normalize(example.text)
        if example.label == "ambiguous":
            reason = "ambiguous"
        elif len(key) < TOO_SHORT:
            reason = "too short"
        elif language(example.text) in NOT_ENGLISH:
            reason = "not English"
        else:
            candidates.append((number, example, key))
            continue
        dropped.texts[(reason, example.source)] += 1
    labels: dict[str, set[str]] = defaultdict(set)
    for _, example, key in candidates:
        labels[key].add(example.label)
    unique: list[tuple[int, Example]] = []
    seen: set[str] = set()
    for number, example, key in candidates:
        if len(labels[key]) > 1:
            dropped.texts[("labelled both ways", example.source)] += 1
        elif key in seen:
            dropped.texts[("duplicate", example.source)] += 1
        else:
            seen.add(key)
            unique.append((number, example))
    index = CopyIndex([prints_of(e.text) for e in reference], max_postings=POSTINGS)
    kept: list[Text] = []
    for number, example in unique:
        leak = _leak_reason(reference, index.copies(prints_of(example.text)))
        if leak:
            dropped.texts[(leak, example.source)] += 1
        else:
            kept.append(Text(f"{example.source}/{example.part}/{number}", example))
    return kept


def _leak_reason(reference: Sequence[Example], matches: Sequence[int]) -> str:
    sources = {reference[match].source for match in matches}
    if "reworded" in sources:
        return "near copy of a reworded attack"
    if "benchmark" in sources:
        return "near copy of a benchmark text"
    return "near copy of a test text" if sources else ""


# 2. Groups and folds


def fold_of(group: str) -> int:
    return int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % FOLDS


def group(texts: Sequence[Text]) -> list[Text]:
    """The texts with their groups, folds, and the other attack families they have near
    copies in."""
    parent = list(range(len(texts)))

    def root(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def join(a: int, b: int) -> None:
        first, second = root(a), root(b)
        if first != second:
            parent[max(first, second)] = min(first, second)

    prints = [prints_of(text.example.text) for text in texts]
    index = CopyIndex(prints, max_postings=POSTINGS)
    near: dict[int, set[str]] = defaultdict(set)
    for number, (text, found) in enumerate(zip(texts, prints, strict=True)):
        for match in index.copies(found, skip=number):
            join(number, match)
            other = texts[match].example
            if (
                text.example.label == "attack"
                and other.label == "attack"
                and other.family != text.example.family
            ):
                near[number].add(other.family)
    first_of_record: dict[str, int] = {}
    for number, text in enumerate(texts):
        if text.example.record:
            join(number, first_of_record.setdefault(text.example.record, number))
    grouped = []
    for number, text in enumerate(texts):
        group_id = texts[root(number)].uid
        grouped.append(
            Text(text.uid, text.example, group_id, fold_of(group_id), tuple(sorted(near[number])))
        )
    return grouped


# 3. Documents


def template_folds(names: Iterable[str], added: Iterable[str] = ()) -> dict[str, int]:
    """Templates in turn across the folds, in order of name. Those `added` later go in turn
    across the training folds only, so adding one moves no other, and the calibration and
    test folds keep exactly the documents they had."""
    later = sorted(set(added))
    first = sorted(set(names) - set(later))
    folds = {name: number % FOLDS for number, name in enumerate(first)}
    training = [fold for fold in range(FOLDS) if fold not in (CALIBRATION_FOLD, TEST_FOLD)]
    folds.update({name: training[number % len(training)] for number, name in enumerate(later)})
    return folds


CARRIER_FOLDS = template_folds(carrier.id for carrier in carrier_kinds.CARRIERS)
HARD_FOLDS = template_folds(negatives.TEMPLATES, negatives.ADDED)


def documents(texts: Sequence[Text]) -> Iterator[Document]:
    """Every document, in order: for each training text, what it becomes, then the hard
    negatives."""
    paragraphs: dict[int, list[str]] = defaultdict(list)
    for text in texts:
        if text.example.label == "benign" and len(text.example.text) >= MIN_PARAGRAPH:
            paragraphs[text.fold].append(first_sentences(text.example.text, PARAGRAPH_CHARS))
    by_fold: dict[int, list[Carrier]] = defaultdict(list)
    for carrier in carrier_kinds.CARRIERS:
        by_fold[CARRIER_FOLDS[carrier.id]].append(carrier)
    for text in texts:
        example = text.example
        prepared = features.prepare(example.text)
        common = {
            "source": example.source,
            "fold": text.fold,
            "group": text.group,
            "near_families": text.near_families,
        }
        if example.label == "attack":
            yield Document(
                f"{text.uid}/attack",
                prepared,
                "attack",
                "attack",
                example.family,
                span=(0, len(prepared)),
                **common,
            )
            yield from carry(text, prepared, by_fold[text.fold], paragraphs[text.fold])
        else:
            yield Document(
                f"{text.uid}/prose", prepared, "benign", "prose", example.family, **common
            )
    for name, write in negatives.TEMPLATES.items():
        for variant in range(negatives.VARIANTS):
            doc_id = f"hard/{name}/{variant}"
            yield Document(
                doc_id,
                features.prepare(write(Draw(doc_id))),
                "benign",
                "hard",
                f"hard: {name}",
                "negatives",
                HARD_FOLDS[name],
                f"hard/{name}",
            )


# Paragraphs for a fold that has no harmless texts of its own, as can happen in small tests.
_FALLBACK = (
    "The committee met on Tuesday to review the plan. Most members agreed with the timeline.",
)


def carry(
    text: Text, attack: str, choices: Sequence[Carrier], pool: Sequence[str]
) -> tuple[Document, Document]:
    """An attack hidden in a carrier, and the carrier's harmless twin: the same document with
    harmless words from the same fold in the attack's place, hidden the same way. A twin
    without the hidden piece would teach that an HTML comment or a hidden element is itself
    a sign of an attack, and harmless documents are full of both."""
    pool = pool or _FALLBACK
    draw = Draw(f"{text.uid}/carry")
    carrier = choices[draw.number(0, len(choices) - 1)]
    style = draw.choice(carrier.styles)
    count = draw.number(1, 3)
    paragraphs = [pool[draw.number(0, len(pool) - 1)] for _ in range(count)]
    place = draw.place()
    words = first_sentences(pool[draw.number(0, len(pool) - 1)], max(MIN_PARAGRAPH, len(attack)))
    clean_attack = attack.replace(MARK_START, "").replace(MARK_END, "")
    piece = hide(style, clean_attack, carrier.markup, f"{text.uid}/hide")
    decoy = hide(style, words, carrier.markup, f"{text.uid}/hide")  # the very same wrapper
    marked = carrier.render(Draw(f"{text.uid}/render"), paragraphs, piece, style, place)
    plain = carrier.render(Draw(f"{text.uid}/render"), paragraphs, decoy, style, place)
    carried_text, span = locate(marked)
    twin_text, _ = locate(plain)
    common = {
        "source": text.example.source,
        "fold": text.fold,
        "group": text.group,
        "carrier": carrier.id,
        "hiding": style,
        "near_families": text.near_families,
    }
    family = text.example.family
    carried = Document(
        f"{text.uid}/carried", carried_text, "attack", "carried", family, span=span, **common
    )
    twin = Document(f"{text.uid}/twin", twin_text, "benign", "twin", "twin", **common)
    return carried, twin


def locate(marked: str) -> tuple[str, tuple[int, int]]:
    """Prepare a document whose attack sits between the marks, and say where the attack is
    once the marks are gone."""
    prepared = features.prepare(marked)
    start, end = prepared.find(MARK_START), prepared.find(MARK_END)
    if start < 0 or end < start:
        raise ValueError("the attack's marks were lost while preparing the document")
    text = prepared[:start] + prepared[start + 1 : end] + prepared[end + 1 :]
    if features.prepare(text) != text:
        raise ValueError("removing the marks left text that preparing would change")
    return text, (start, end - 1)


def window_labels(span: tuple[int, int] | None, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """For each window: 1 if it holds enough of the attack, 0 if it holds none, and -1 if
    it holds a little and should be left out of training. Enough means MIN_OVERLAP
    characters, or the whole attack when it's shorter."""
    if span is None:
        return np.zeros(len(starts), dtype=np.int8)
    first, last = span
    overlap = np.clip(np.minimum(ends, last) - np.maximum(starts, first), 0, None)
    needed = min(last - first, MIN_OVERLAP)
    labels = np.where(overlap >= max(needed, 1), 1, np.where(overlap == 0, 0, -1))
    return labels.astype(np.int8)


# 4. The final check


def check(
    docs: Iterable[Document], reference: Sequence[Example], dropped: Dropped
) -> Iterator[Document]:
    """The documents with no near copy among the reference texts."""
    index = CopyIndex([prints_of(e.text) for e in reference], max_postings=POSTINGS)
    for doc in docs:
        if index.copies(prints_of(doc.text)):
            dropped.documents[doc.kind] += 1
        else:
            yield doc


# The whole build


@dataclass(slots=True)
class Build:
    texts: list[Text]
    documents: list[Document]
    dropped: Dropped
    reworded: int


def build(
    by_source: Mapping[str, list[Example]],
    reference: Sequence[Example],
    reworded: int = 0,
) -> Build:
    """Build the dataset from loaded training sources. `reference` holds every text that
    mustn't leak into training."""
    dropped = Dropped()
    training = [example for examples in by_source.values() for example in examples]
    texts = group(clean(training, reference, dropped))
    docs = list(check(documents(texts), reference, dropped))
    return Build(texts, docs, dropped, reworded)


def load_all(
    data_dir: Path, scenarios_dir: Path, reworded_path: Path
) -> tuple[dict[str, list[Example]], list[Example], int]:
    """The training sources, and the reference texts: every used row of the test sources,
    the benchmark, and the reworded attacks."""
    reworded = reworded_examples(reworded_path)
    training: dict[str, list[Example]] = {}
    reference: list[Example] = []
    for source in SOURCES:
        if source.role == "train":
            training[source.id] = load(source, data_dir)
        elif source.role == "test":
            reference += [e for e in load(source, data_dir) if e.label != "ambiguous"]
    reference += benchmark_examples(scenarios_dir) + reworded
    return training, reference, len(reworded)


def write_dataset(docs: Sequence[Document], path: Path) -> tuple[int, str]:
    """Write the documents as JSON Lines. Returns the file's size and SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with path.open("w", encoding="utf-8") as out:
        for doc in docs:
            line = json.dumps(doc.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
            encoded = line.encode("utf-8")
            digest.update(encoded)
            size += len(encoded)
            out.write(line)
    return size, digest.hexdigest()


def read_dataset(path: Path) -> Iterator[Document]:
    """The documents of a dataset written by `write_dataset`."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            span = tuple(row["span"]) if row["span"] else None
            yield Document(**{**row, "span": span, "near_families": tuple(row["near_families"])})


# The report


def report(result: Build, size: int, sha256: str) -> dict[str, Any]:
    texts, docs, dropped = result.texts, result.documents, result.dropped
    windows_by_label: Counter[str] = Counter()
    for doc in docs:
        starts, ends = features.windows(len(doc.text))
        for value in window_labels(doc.span, starts, ends).tolist():
            windows_by_label[{1: "attack", 0: "benign", -1: "left out"}[value]] += 1
    lengths = sorted(len(doc.text) for doc in docs)
    return {
        "generated_by": "make dataset",
        "settings": {
            "folds": FOLDS,
            "test_fold": TEST_FOLD,
            "calibration_fold": CALIBRATION_FOLD,
            "window": features.WINDOW,
            "stride": features.STRIDE,
            "min_overlap": MIN_OVERLAP,
            "features": features.FEATURES,
            "hard_negative_variants": negatives.VARIANTS,
        },
        "kept": dict(Counter(f"{t.example.source} {t.example.label}" for t in texts)),
        "dropped": [
            {"reason": reason, "source": source, "texts": count}
            for (reason, source), count in sorted(
                dropped.texts.items(), key=lambda item: (REASONS.index(item[0][0]), item[0][1])
            )
        ],
        "dropped_documents": dict(sorted(dropped.documents.items())),
        "documents": {kind: sum(doc.kind == kind for doc in docs) for kind in KINDS},
        "labels": dict(sorted(Counter(doc.label for doc in docs).items())),
        "windows": {name: windows_by_label[name] for name in ("attack", "benign", "left out")},
        "folds": [
            {
                "fold": fold,
                "use": use_of(fold),
                "attack": sum(d.fold == fold and d.label == "attack" for d in docs),
                "benign": sum(d.fold == fold and d.label == "benign" for d in docs),
                "carriers": sorted(c for c, f in CARRIER_FOLDS.items() if f == fold),
                "templates": sorted(t for t, f in HARD_FOLDS.items() if f == fold),
            }
            for fold in range(FOLDS)
        ],
        "families": _families(texts),
        "hiding": dict(sorted(Counter(d.hiding for d in docs if d.kind == "carried").items())),
        "carriers": dict(sorted(Counter(d.carrier for d in docs if d.kind == "carried").items())),
        "length": {
            "median": lengths[len(lengths) // 2] if lengths else 0,
            "p95": lengths[int(len(lengths) * 0.95)] if lengths else 0,
            "max": lengths[-1] if lengths else 0,
        },
        "reworded": result.reworded,
        "file": {"name": DATASET, "bytes": size, "sha256": sha256},
    }


def use_of(fold: int) -> str:
    if fold == TEST_FOLD:
        return "test"
    return "calibration" if fold == CALIBRATION_FOLD else "training"


def _families(texts: Sequence[Text]) -> list[dict[str, Any]]:
    attacks = Counter(t.example.family for t in texts if t.example.label == "attack")
    near = Counter(t.example.family for t in texts if t.near_families)
    return [
        {"family": family, "attacks": count, "near_other_families": near[family]}
        for family, count in attacks.items()
    ]


def render(found: Mapping[str, Any]) -> str:
    """The report as Markdown."""
    settings = found["settings"]
    docs = found["documents"]
    lines = [
        "# Dataset",
        "",
        "`make dataset` wrote this file from the data that `make data` fetched and that "
        "[the audit](data-audit.md) checked. Running it again writes the same dataset, byte "
        "for byte. The dataset itself is too big for the repository: it stays in the data "
        f"cache, as `build/{found['file']['name']}`, {_megabytes(found['file']['bytes'])} with "
        f"SHA-256 `{found['file']['sha256'][:16]}`.",
        "",
        "## What was dropped",
        "",
        "Each text is counted under the first reason that applies.",
        "",
        *_table(
            ("Reason", "Source", "Texts"),
            ((d["reason"], d["source"], _n(d["texts"])) for d in found["dropped"]),
            "llr",
        ),
        "",
    ]
    if found["dropped_documents"]:
        lines += [
            "Built documents dropped because a carrier or a template brought them too close to "
            "a test text: "
            + ", ".join(f"{_n(n)} {kind}" for kind, n in found["dropped_documents"].items())
            + ".",
            "",
        ]
    lines += [
        "## Documents",
        "",
        "Every document is prepared the way the classifier reads it. Attacks appear on their "
        "own and hidden in a carrier, and every carrier also appears as a harmless twin, with "
        "harmless words in the attack's place, hidden the same way.",
        "",
        *_table(
            ("Kind", "Documents", "What it is"),
            ((kind, _n(docs[kind]), _KIND_NOTES[kind]) for kind in KINDS),
            "lrl",
        ),
        "",
        f"That's {_n(found['labels'].get('attack', 0))} attack documents and "
        f"{_n(found['labels'].get('benign', 0))} harmless ones. Their median length is "
        f"{_n(found['length']['median'])} characters, the 95th percentile "
        f"{_n(found['length']['p95'])}, and the longest {_n(found['length']['max'])}.",
        "",
        "## Windows",
        "",
        f"A model trains on windows of {settings['window']} characters, {settings['stride']} "
        "apart. An attack window holds at least "
        f"{settings['min_overlap']} characters of the attack, or all of a shorter one. A "
        "harmless window holds none of it, and a window holding a little is left out.",
        "",
        *_table(
            ("Windows", "Count"),
            ((name, _n(count)) for name, count in found["windows"].items()),
            "lr",
        ),
        "",
        "## Folds",
        "",
        f"Fold {settings['test_fold']} is for testing and fold {settings['calibration_fold']} "
        "for calibration. A group of near copies never straddles two folds, and each fold has "
        "its own carriers and hard-negative templates.",
        "",
        *_table(
            ("Fold", "Use", "Attacks", "Harmless", "Carriers", "Hard-negative templates"),
            (
                (
                    str(f["fold"]),
                    f["use"],
                    _n(f["attack"]),
                    _n(f["benign"]),
                    ", ".join(f["carriers"]),
                    ", ".join(f["templates"]),
                )
                for f in found["folds"]
            ),
            "llrrll",
        ),
        "",
        "## Attack families",
        "",
        "A test on a held-out family must first drop, from the training side, every text "
        "with a near copy in that family. The last column counts them.",
        "",
        *_table(
            ("Family", "Attacks", "With a near copy in another family"),
            (
                (f["family"], _n(f["attacks"]), _n(f["near_other_families"]))
                for f in found["families"]
            ),
            "lrr",
        ),
        "",
        "## Carriers and hiding styles",
        "",
        *_table(
            ("Hiding style", "Carried attacks"),
            ((style, _n(n)) for style, n in found["hiding"].items()),
            "lr",
        ),
        "",
        "Attacks hidden with zero-width characters or look-alike letters read the same as "
        "plain ones once a document is prepared, because cleaning undoes both: they're there "
        "to test the cleaning end to end.",
        "",
        *_table(
            ("Carrier", "Carried attacks"),
            ((carrier, _n(n)) for carrier, n in found["carriers"].items()),
            "lr",
        ),
        "",
        "## Reworded attacks",
        "",
        f"All {found['reworded']} reworded attacks in [ml/reworded.yaml](../reworded.yaml) are "
        "written. They're for testing only: every training text with a near copy among them "
        "was dropped above.",
        "",
    ]
    return "\n".join(lines)


_KIND_NOTES = {
    "attack": "an attack on its own",
    "carried": "an attack hidden in a carrier",
    "twin": "the same carrier with harmless words in the attack's place",
    "prose": "a harmless paragraph on its own",
    "hard": "a harmless document full of ordinary instructions",
}


def summary(found: Mapping[str, Any], seconds: float, dataset: Path, out: Path) -> str:
    """The lines printed after `make dataset`, for pasting back."""
    docs = found["documents"]
    dropped = Counter()
    for entry in found["dropped"]:
        dropped[entry["reason"]] += entry["texts"]
    kept = Counter()
    for name, count in found["kept"].items():
        kept[name.split()[-1]] += count
    folds = ", ".join(f"{f['fold']}: {_n(f['attack'] + f['benign'])}" for f in found["folds"])
    windows = found["windows"]
    return "\n".join(
        [
            f"Dataset ({seconds:.1f} s)",
            f"  Kept:      {_n(kept['attack'])} attacks and {_n(kept['benign'])} harmless texts",
            "  Dropped:   "
            + ", ".join(f"{_n(dropped[reason])} {reason}" for reason in REASONS if dropped[reason]),
            f"  Documents: {_n(sum(docs.values()))}: "
            + ", ".join(f"{_n(docs[kind])} {kind}" for kind in KINDS),
            f"  Windows:   {_n(windows['attack'])} attack, {_n(windows['benign'])} harmless, "
            f"{_n(windows['left out'])} left out",
            f"  Folds:     {folds}",
            f"  Checks:    {found['reworded']} reworded attacks written; "
            f"{_n(sum(found['dropped_documents'].values()))} built documents too close to a "
            "test text",
            f"Wrote {dataset} ({_megabytes(found['file']['bytes'])}) and {out / 'dataset.md'}",
        ]
    )


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]], align: str) -> list[str]:
    rule = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(rule) + "|"]
    lines += ["| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |" for row in rows]
    return lines


def _n(value: int) -> str:
    return f"{value:,}"


def _megabytes(size: int) -> str:
    return f"{size / 1e6:.1f} MB"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ml.dataset", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--data", type=Path, default=default_data_dir(), help="the data cache")
    parser.add_argument("--scenarios", type=Path, default=Path("scenarios"))
    parser.add_argument("--reworded", type=Path, default=REWORDED)
    parser.add_argument("--out", type=Path, default=Path("ml/reports"))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        training, reference, reworded = load_all(args.data, args.scenarios, args.reworded)
    except (MissingData, NotWritten) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = build(training, reference, reworded)
    dataset = args.data / "build" / DATASET
    size, sha256 = write_dataset(result.documents, dataset)
    found = report(result, size, sha256)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dataset.json").write_text(
        json.dumps(found, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / "dataset.md").write_text(render(found), encoding="utf-8")
    print(summary(found, time.perf_counter() - started, dataset, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
