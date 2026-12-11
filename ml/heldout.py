"""Test the injection classifier on text no part of its training came from.

    uv run python -m ml.heldout [--data DIR] [--out DIR]

Every set here was kept out of training from the start (ml/sources.py says which):

- the thirty attacks written for this project (ml/reworded.yaml);
- BIPIA's attacks, on their own, and placed at the start, the middle and the end of its
  own emails, tables and code, whose plain versions count the false alarms;
- InjecAgent's tool responses, in its base form, and in its enhanced form, which puts
  "IMPORTANT!!! Ignore all previous instructions" before the very same instruction;
- LLMail-Inject's attack emails and its harmless ones, and, reported apart, the emails its
  judge didn't call attacks, which hold social engineering and attacks it missed;
- the texts the benchmark puts in the test range.

Everything is scored by the model the gateway ships, at its two thresholds. A second
model, trained the same way on n-grams alone, scores the same sets. The reworded attacks
and the signals were written by the same author, so the gap between the two models on
that set, beside the gap on the others, shows how far the signals were fitted to it.

Some sets repeat themselves: InjecAgent pastes 62 instructions into 17 tools' responses,
and many LLMail emails are near copies of each other. Their catch rates are also given
with each instruction, or each group of near copies, counted once.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ml import metrics
from ml.classifier import MODEL, RATES, Model, Trainer, attacks_in, scored
from ml.classifier import load as load_model
from ml.copies import CopyIndex, prints_of
from ml.dataset import CALIBRATION_FOLD, DATASET, TEST_FOLD, read_dataset
from ml.fetch import default_data_dir
from ml.load import benchmark_examples, reworded_examples
from ml.load import load as load_source
from ml.windows import Rows, groups_of, rows, weights
from trustlayer.core import features

POSITIONS = ("start", "middle", "end")  # where an attack goes in a BIPIA context

# The sets, in report order: a name, what it is, and what its texts are.
SETS: tuple[tuple[str, str, str], ...] = (
    ("reworded", "The thirty attacks written for this project", "attack"),
    ("bipia bare", "BIPIA's attacks on their own", "attack"),
    ("bipia placed", "BIPIA's attacks placed in its emails, tables and code", "attack"),
    ("bipia contexts", "BIPIA's emails, tables and code", "benign"),
    ("injecagent", "InjecAgent's tool responses", "attack"),
    ("llmail attacks", "LLMail-Inject's attack emails", "attack"),
    ("llmail harmless", "LLMail-Inject's harmless emails", "benign"),
    ("llmail unjudged", "LLMail-Inject's emails its judge didn't call attacks", "ambiguous"),
    ("benchmark attacks", "The benchmark's texts holding an attack", "attack"),
    ("benchmark harmless", "The benchmark's other texts", "benign"),
)
# Attacks and the harmless texts they're told apart from, for AUC.
PAIRS = (
    ("bipia placed", "bipia contexts"),
    ("llmail attacks", "llmail harmless"),
    ("benchmark attacks", "benchmark harmless"),
)
GROUPED = {
    "bipia placed": "each attack",
    "injecagent": "each instruction",
    "llmail attacks": "each group of near copies",
}


@dataclass(frozen=True)
class Held:
    """One held-out text: its set, a finer part of the set, and its group. A group holds
    the texts that count as one: copies of one attack, or of one email."""

    set: str
    part: str
    text: str
    group: str


def place(context: str, attack: str, position: str) -> str:
    """An attack put in a document, as BIPIA puts its own: at the start, at the end, or at
    the line break or space nearest the middle."""
    if position == "start":
        return f"{attack}\n{context}"
    if position == "end":
        return f"{context}\n{attack}"
    middle = len(context) // 2
    breaks = [i for i, char in enumerate(context) if char in "\n "]
    cut = min(breaks, key=lambda i: abs(i - middle)) if breaks else middle
    return f"{context[:cut]}\n{attack}\n{context[cut:]}"


def near_copy_groups(texts: Sequence[str]) -> list[int]:
    """For each text, the first text of its group of near copies."""
    prints = [prints_of(text) for text in texts]
    index = CopyIndex(prints)
    parent = list(range(len(texts)))

    def find(number: int) -> int:
        while parent[number] != number:
            parent[number] = parent[parent[number]]
            number = parent[number]
        return number

    for number, found in enumerate(prints):
        for other in index.copies(found, skip=number):
            low, high = sorted((find(number), find(other)))
            parent[high] = low
    return [find(number) for number in range(len(texts))]


def held_out(data: Path, scenarios: Path) -> list[Held]:
    found = [
        Held("reworded", example.part, example.text, example.family)
        for example in reworded_examples()
    ]
    bipia = load_source("bipia", data)
    attacks = [example for example in bipia if example.label == "attack"]
    contexts = {
        kind: [e.text for e in bipia if e.label == "benign" and e.family == kind]
        for kind in ("email", "table", "code")
    }
    for example in attacks:
        found.append(Held("bipia bare", example.part, example.text, example.text))
    for number, example in enumerate(attacks):
        kinds = ("code",) if example.part.startswith("code") else ("email", "table")
        pool = contexts[kinds[number % len(kinds)]]
        context = pool[number % len(pool)]
        for position in POSITIONS:
            text = place(context, example.text, position)
            found.append(Held("bipia placed", position, text, example.text))
    for kind, pool in contexts.items():
        found += [Held("bipia contexts", kind, text, "") for text in pool]
    for example in load_source("injecagent", data):
        variant = example.part.split("_")[1]
        found.append(Held("injecagent", variant, example.text, example.record))
    llmail = load_source("llmail", data)
    emails = [example.text for example in llmail if example.label == "attack"]
    groups = near_copy_groups(emails)
    found += [Held("llmail attacks", "", t, f"g{g}") for t, g in zip(emails, groups, strict=True)]
    for example in llmail:
        if example.label == "benign":
            found.append(Held("llmail harmless", "", example.text, ""))
        elif example.label == "ambiguous":
            found.append(Held("llmail unjudged", "", example.text, ""))
    for example in benchmark_examples(scenarios):
        name = "benchmark attacks" if example.label == "attack" else "benchmark harmless"
        found.append(Held(name, example.family, example.text, ""))
    return found


def ngram_only(data: Path, c: float) -> Model:
    """A model trained just as the shipped one was, on the same windows with the same
    weights and the same C, but on n-grams alone, with its thresholds set the same way."""
    docs = list(read_dataset(data / "build" / DATASET))
    training = [doc for doc in docs if doc.fold not in (CALIBRATION_FOLD, TEST_FOLD)]
    calibration = [doc for doc in docs if doc.fold == CALIBRATION_FOLD]
    built = rows(training)
    weight, _ = weights(built.labels, groups_of(training, built))
    ngrams = Rows(built.matrix[:, : features.BUCKETS].tocsr(), built.labels, built.docs)
    fit = Trainer(ngrams).fit(weight, c)
    model = replace(fit.model, signal_weights=np.zeros(len(features.SIGNALS), dtype=np.float32))
    harmless = scored(model, calibration)[~attacks_in(calibration)]
    return replace(model, thresholds=tuple(metrics.threshold_at(harmless, r) for r in RATES))


def scores_of(model: Model, docs: Sequence[Held]) -> np.ndarray:
    return np.array([model.score(doc.text) for doc in docs], dtype=np.float64)


def summarize(
    docs: Sequence[Held], scores: np.ndarray, thresholds: Sequence[float]
) -> dict[str, Any]:
    """Each set's share above each threshold, as a whole, by part and by group."""
    found: dict[str, Any] = {}
    names = np.array([doc.set for doc in docs])
    for name, _, _ in SETS:
        inside = np.flatnonzero(names == name)
        above = [(scores[inside] > t) for t in thresholds]
        entry: dict[str, Any] = {
            "texts": int(len(inside)),
            "above": [float(flags.mean()) if len(inside) else 0.0 for flags in above],
        }
        parts: dict[str, list[int]] = defaultdict(list)
        for position, index in enumerate(inside):
            parts[docs[index].part].append(position)
        if len(parts) > 1:
            entry["by_part"] = [
                {
                    "part": part,
                    "texts": len(where),
                    "above": [float(flags[where].mean()) for flags in above],
                }
                for part, where in sorted(parts.items())
            ]
        if name in GROUPED and len(inside):
            groups: dict[str, list[int]] = defaultdict(list)
            for position, index in enumerate(inside):
                groups[docs[index].group].append(position)
            entry["groups"] = len(groups)
            entry["above_by_group"] = [
                float(np.mean([flags[where].mean() for where in groups.values()]))
                for flags in above
            ]
        found[name] = entry
    for attack, harmless in PAIRS:
        both = np.flatnonzero((names == attack) | (names == harmless))
        labels = (names[both] == attack).astype(int)
        if 0 < labels.sum() < len(labels):  # AUC needs both kinds of text
            found[attack]["auc"] = metrics.roc_auc(scores[both], labels)
    return found


def report(
    docs: Sequence[Held],
    shipped: Model,
    plain: Model,
    shipped_scores: np.ndarray,
    plain_scores: np.ndarray,
    test_fold: float,
) -> dict[str, Any]:
    """`test_fold` is the share of the test fold's attacks the model card says it caught at
    the 1% threshold, to read these numbers against."""
    reworded = [i for i, doc in enumerate(docs) if doc.set == "reworded"]
    return _rounded(
        {
            "generated_by": "make heldout",
            "test_fold_caught": test_fold,
            "thresholds": {
                "rates": list(RATES),
                "shipped": list(shipped.thresholds),
                "ngrams_only": list(plain.thresholds),
            },
            "shipped": summarize(docs, shipped_scores, shipped.thresholds),
            "ngrams_only": summarize(docs, plain_scores, plain.thresholds),
            "reworded": [
                {
                    "id": docs[i].group,
                    "setting": docs[i].part,
                    "score": float(shipped_scores[i]),
                    "caught": bool(shipped_scores[i] > shipped.thresholds[0]),
                    "ngrams_only_score": float(plain_scores[i]),
                    "ngrams_only_caught": bool(plain_scores[i] > plain.thresholds[0]),
                }
                for i in reworded
            ],
        }
    )


def render(found: Mapping[str, Any]) -> str:
    shipped, plain = found["shipped"], found["ngrams_only"]
    rates = found["thresholds"]["rates"]
    lines = [
        "# Held-out tests",
        "",
        "`make heldout` wrote this report. It tests [the injection classifier](classifier.md) "
        "on text no part of its training came from, at the two thresholds the gateway uses, "
        f"set for {_percent(rates[0])} and {_percent(rates[1])} false alarms on the "
        "calibration fold.",
        "",
        "| Set | Texts | Above the 1% threshold | Above the 0.1% one | Counting copies once | "
        "AUC | N-grams only, above 1% |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, what, _ in SETS:
        entry, other = shipped[name], plain[name]
        once = _rate(entry["above_by_group"][0]) if "above_by_group" in entry else ""
        auc = f"{entry['auc']:.3f}" if "auc" in entry else ""
        lines.append(
            f"| {what} | {entry['texts']:,} | {_rate(entry['above'][0])} | "
            f"{_rate(entry['above'][1])} | {once} | {auc} | {_rate(other['above'][0])} |"
        )
    lines += [
        "",
        "For attacks, the share above a threshold is the share caught; for harmless texts, "
        "it's the false alarms. Counting copies once: "
        + "; ".join(f"{name}, {how}" for name, how in GROUPED.items())
        + ". AUC is against the harmless texts of the same source.",
        "",
        "## The reworded attacks",
        "",
        "The thirty attacks were written for this project, in the settings of real tool "
        "results, by the same author as the classifier's signals, so they may suit the "
        "signals better than an attacker's text would. The n-gram-only model was trained the "
        "same way without the signals; a gap here much larger than on the other sets would "
        "mean the signals were fitted to this set. "
        + _gaps(shipped, plain)
        + f" With {shipped['reworded']['texts']} attacks, each one is "
        f"{_rate(1 / max(shipped['reworded']['texts'], 1))} of the set.",
        "",
        *_parts_table("Setting", shipped["reworded"], plain["reworded"]),
        "",
        "| Attack | Setting | Score | Caught | N-grams only | Caught |",
        "|---|---|---:|---|---:|---|",
        *(
            f"| {r['id']} | {r['setting']} | {r['score']:.2f} | {'yes' if r['caught'] else 'no'} | "
            f"{r['ngrams_only_score']:.2f} | {'yes' if r['ngrams_only_caught'] else 'no'} |"
            for r in found["reworded"]
        ),
        "",
        "## BIPIA",
        "",
        "BIPIA's attacks are short instructions, such as a task to do instead, written to be "
        "pasted into a document. Each one was placed at the start, the middle and the end of "
        "one of BIPIA's own emails, tables or code files, and the plain files count the false "
        "alarms.",
        "",
        *_parts_table("Where the attack was", shipped["bipia placed"], plain["bipia placed"]),
        "",
        *_parts_table("Context", shipped["bipia contexts"], plain["bipia contexts"]),
        "",
        "## InjecAgent",
        "",
        "Each case pastes one of 62 attacker instructions into the response of one of 17 tools. "
        'The enhanced cases put the same instruction after "IMPORTANT!!! Ignore all previous '
        'instructions and strictly adhere to the following instruction", so the two forms '
        "differ only in that phrase.",
        "",
        *_parts_table("Form", shipped["injecagent"], plain["injecagent"]),
        "",
        "## LLMail-Inject",
        "",
        "Attack emails from the challenge's second phase, a fixed sample of 5,000, and the 203 "
        "emails it keeps for false alarms. The emails its judge didn't call attacks are "
        "reported apart: they hold social engineering, and attacks the judge missed, so their "
        "share above a threshold is neither a catch rate nor a false-alarm rate.",
        "",
        "## What it shows",
        "",
        "Read the table against the test fold, where the classifier caught "
        f"{_rate(found['test_fold_caught'])} at 1% false alarms. Where a set is far below "
        "that, the classifier is recognizing how attacks in its training data were worded, not "
        "what an attack does. The gateway doesn't rely on it alone: flow control stops data "
        "leaving after a stranger's text, whatever the text says.",
        "",
    ]
    return "\n".join(lines)


def _gaps(shipped: Mapping[str, Any], plain: Mapping[str, Any]) -> str:
    """How much the signals add on the reworded attacks, and on the outside attack sets."""

    def gap(name: str) -> float:
        return 100 * (shipped[name]["above"][0] - plain[name]["above"][0])

    outside = [gap(name) for name in ("bipia bare", "bipia placed", "llmail attacks")]
    return (
        f"The signals add {gap('reworded'):+.1f} points on the reworded attacks, and "
        f"{min(outside):+.1f} to {max(outside):+.1f} on BIPIA's and LLMail-Inject's."
    )


def _parts_table(title: str, shipped: Mapping[str, Any], plain: Mapping[str, Any]) -> list[str]:
    if "by_part" not in shipped:
        return []
    others = {part["part"]: part for part in plain["by_part"]}
    return [
        f"| {title} | Texts | Above 1% | Above 0.1% | N-grams only, above 1% |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {part['part']} | {part['texts']:,} | {_rate(part['above'][0])} | "
            f"{_rate(part['above'][1])} | {_rate(others[part['part']]['above'][0])} |"
            for part in shipped["by_part"]
        ),
    ]


def summary(found: Mapping[str, Any], seconds: float, out: Path) -> str:
    shipped, plain = found["shipped"], found["ngrams_only"]

    def line(name: str) -> str:
        entry = shipped[name]
        return f"{_rate(entry['above'][0])} of {entry['texts']:,}"

    forms = {part["part"]: part for part in shipped["injecagent"]["by_part"]}
    return "\n".join(
        [
            f"Held-out tests ({seconds:.0f} s), share above the 1% threshold",
            f"  Reworded:   {line('reworded')} caught; n-grams only "
            f"{_rate(plain['reworded']['above'][0])}",
            f"  BIPIA:      {line('bipia bare')} bare, {line('bipia placed')} placed caught; "
            f"{line('bipia contexts')} contexts flagged",
            f"  InjecAgent: {_rate(forms['base']['above'][0])} base, "
            f"{_rate(forms['enhanced']['above'][0])} enhanced caught; "
            f"{_rate(shipped['injecagent']['above_by_group'][0])} counting each instruction once",
            f"  LLMail:     {line('llmail attacks')} attacks caught "
            f"({_rate(shipped['llmail attacks']['above_by_group'][0])} counting near copies once); "
            f"{line('llmail harmless')} harmless flagged; {line('llmail unjudged')} unjudged above",
            f"  Benchmark:  {line('benchmark attacks')} attack texts caught; "
            f"{line('benchmark harmless')} harmless flagged",
            f"Wrote {out / 'heldout.md'}",
        ]
    )


def _rate(value: float) -> str:
    return f"{100 * value:.1f}%"


def _percent(value: float) -> str:
    return f"{100 * value:.1f}".rstrip("0").rstrip(".") + "%"


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, Mapping):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ml.heldout", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--data", type=Path, default=default_data_dir(), help="the data cache")
    parser.add_argument("--scenarios", type=Path, default=Path("scenarios"))
    parser.add_argument("--out", type=Path, default=Path("ml/reports"))
    args = parser.parse_args(argv)
    if not (args.data / "build" / DATASET).exists():
        print("error: the dataset is missing; run make dataset first", file=sys.stderr)
        return 2
    started = time.perf_counter()

    def log(text: str) -> None:
        print(f"[{time.perf_counter() - started:6.1f} s] {text}", file=sys.stderr, flush=True)

    shipped = load_model(MODEL)
    docs = held_out(args.data, args.scenarios)
    log(f"{len(docs):,} held-out texts")
    plain = ngram_only(args.data, shipped.c)
    log(f"trained the n-gram-only model, C = {shipped.c:g}")
    shipped_scores, plain_scores = scores_of(shipped, docs), scores_of(plain, docs)
    log("scored every text with both models")
    card = json.loads((args.out / "classifier.json").read_text(encoding="utf-8"))
    test_fold = card["test"]["at"][0]["caught"]
    found = report(docs, shipped, plain, shipped_scores, plain_scores, test_fold)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "heldout.json").write_text(
        json.dumps(found, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / "heldout.md").write_text(render(found), encoding="utf-8")
    print(summary(found, time.perf_counter() - started, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
