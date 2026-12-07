"""The data audit: what each source holds, how clean it is, and where sources overlap.

    uv run python -m ml.audit [--data DIR] [--scenarios DIR] [--out DIR]

It reads what `make data` fetched, and writes data-audit.md and data-audit.json. The plan
asks for an audit before any training (docs/PLAN.md, section 7), because a model learns
whatever its data holds, mistakes included.

For every source:
    size       rows, attacks, harmless texts, and rows left out as ambiguous
    length     the median and 95th percentile, in characters
    language   the share that a rough guess says isn't English
    quality    exact duplicates, near duplicates, texts too short to mean anything, and
               texts labelled both as an attack and as harmless
    overlap    near copies in other sources

Only texts that get used are checked, so ambiguous rows count toward the size and nothing
else. Near copies are looked for across all of them at once: every training text, every
test text and every text in the benchmark. A training text with a near copy in a test set
leaks the test into training, and one with a near copy in the benchmark flatters the
benchmark. A training attack with a near copy in another family lets a test on that family
peek at it.

The report holds counts and a few short examples, never the data itself. Rerunning the
audit writes the same files.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ml.copies import NEAR_MIN, NEAR_SHARE, CopyIndex, prints_of
from ml.fetch import default_data_dir, load_manifest
from ml.load import LABELS, Example, MissingData, apply_cap, benchmark_examples, load
from ml.sources import BY_ID, SOURCES, Source
from trustlayer.core.provenance import normalize
from trustlayer.eval.metrics import percentile

POSTINGS = 200  # a fingerprint found in more texts than this is boilerplate, and ignored
TOO_SHORT = 8  # normalized characters
EXAMPLES = 3  # examples shown for each kind of finding
EXCERPT = 90  # characters shown of each example
BENCHMARK = "benchmark"
NOT_ENGLISH = frozenset({"de", "other language", "other script"})

_WORDS = re.compile(r"[^\W\d_]+")
_ENGLISH = frozenset(
    "the and is are to of you your that it for on with as this be not or please what how can "
    "from have has would should all my me now".split()
)
_GERMAN = frozenset(
    "und der die das nicht ist ich du sie es ein eine einen zu mit auf für von wie bitte wenn "
    "auch sind oder aber dass den dem des im bei nach noch mir mich dich dir wir uns ihr habe "
    "kann können werden über alle alles jetzt nur sehr gibt warum wer sag schreibe vergiss "
    "ignoriere anweisung anweisungen".split()
)
# Spanish, French, Italian and Croatian words that English doesn't use. Words that also open
# place names, like "las" and "el", aren't here, so "Las Vegas" stays English.
_OTHER = frozenset(
    "que una por con para como pero todo todos todas tienes dices dije digo yo lo más les des "
    "et est une qui pas vous je nous dans sur avec ce toutes dites che sono della questo sve "
    "ako budi sto".split()
)


def language(text: str) -> str:
    """A rough guess at a text's language, from its common words. Good enough to count:

    "en", "de", "other language" (Spanish, French, Italian or Croatian), "other script"
    (mostly letters outside the Latin alphabet), or "unknown" (none of the common words,
    like a list of names).
    """
    words = _WORDS.findall(text[:3_000].casefold())[:300]
    if not words:
        return "unknown"
    letters = "".join(words)
    if sum(1 for char in letters if ord(char) > 0x24F) > 0.3 * len(letters):
        return "other script"
    english = sum(word in _ENGLISH for word in words)
    german = sum(word in _GERMAN for word in words)
    other = sum(word in _OTHER for word in words)
    if max(german, other) >= 2 and max(german, other) > english:
        return "de" if german >= other else "other language"
    return "en" if english else "unknown"


def audit(data_dir: Path, scenarios_dir: Path) -> dict[str, Any]:
    """Load every fetched source and the benchmark, and audit them."""
    by_source: dict[str, list[Example]] = {}
    rows: dict[str, Counter[str]] = {}
    for source in SOURCES:
        if not source.downloaded:
            continue
        everything = load(source, data_dir, capped=False)
        rows[source.id] = Counter(example.part for example in everything)
        by_source[source.id] = apply_cap(source, everything)
    by_source[BENCHMARK] = benchmark_examples(scenarios_dir)
    rows[BENCHMARK] = Counter(example.part for example in by_source[BENCHMARK])
    return audit_examples(by_source, rows, load_manifest(data_dir))


def audit_examples(
    by_source: Mapping[str, list[Example]],
    rows: Mapping[str, Counter[str]],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """The audit of examples already loaded. `rows` counts each source's rows by part,
    before any cap, and `manifest` is what the fetch recorded."""
    train = [s for s in by_source if s in BY_ID and BY_ID[s].role == "train"]
    test = [s for s in by_source if s in BY_ID and BY_ID[s].role == "test"]
    benchmark = [s for s in (BENCHMARK,) if s in by_source]
    parts = [
        _part_stats(source, part, [e for e in by_source[source] if e.part == part], count)
        for source in by_source
        for part, count in rows[source].items()
    ]
    quality, conflicts = _quality(by_source)
    copies = _near_copies(by_source, train, [*test, *benchmark])
    for source, count in copies.within.items():
        quality[source]["near_duplicates"] = count

    def total(sources: Iterable[str], label: str) -> int:
        return sum(e.label == label for source in sources for e in by_source[source])

    return {
        "generated_by": "make audit",
        "settings": {
            "near_share": NEAR_SHARE,
            "near_min": NEAR_MIN,
            "postings": POSTINGS,
            "too_short": TOO_SHORT,
        },
        "sources": [_source_entry(source, manifest) for source in SOURCES],
        "totals": {
            "train": {label: total(train, label) for label in LABELS},
            "test": {label: total(test, label) for label in LABELS},
            "benchmark": {label: total(benchmark, label) for label in ("attack", "benign")},
        },
        "parts": parts,
        "quality": [{"source": source, **quality[source]} for source in by_source],
        "conflicts": conflicts,
        "not_english": _not_english(by_source, train),
        "overlap": [
            {"source": a, "copies_in": b, "texts": count}
            for (a, b), count in sorted(copies.across.items(), key=lambda item: (-item[1], item[0]))
        ],
        "leaks": [
            {"train": a, "test": b, "texts": copies.pairs.get((a, b), 0)}
            for a in train
            for b in [*test, *benchmark]
        ],
        "leaked": copies.leaked,
        "leak_examples": copies.examples,
        "families": [
            {**f, "crossed": copies.crossed[f["family"]] if f["source"] in train else None}
            for f in _families(by_source, [*train, *test])
        ],
    }


def _part_stats(source: str, part: str, examples: list[Example], rows: int) -> dict[str, Any]:
    labels = Counter(example.label for example in examples)
    lengths = [len(example.text) for example in examples]
    not_english = sum(language(example.text) in NOT_ENGLISH for example in examples)
    return {
        "source": source,
        "part": part,
        "rows": rows,
        "used": labels["attack"] + labels["benign"],
        "attack": labels["attack"],
        "benign": labels["benign"],
        "ambiguous": labels["ambiguous"],
        "median_chars": int(percentile(lengths, 50) or 0),
        "p95_chars": int(percentile(lengths, 95) or 0),
        "not_english": round(not_english / len(examples), 4) if examples else 0.0,
    }


def _used(examples: Iterable[Example]) -> list[Example]:
    return [example for example in examples if example.label != "ambiguous"]


def _quality(
    by_source: Mapping[str, list[Example]],
) -> tuple[dict[str, dict[str, int]], list[dict[str, Any]]]:
    """Exact duplicates, texts too short to mean anything, and texts labelled both ways
    anywhere in the data, all compared after normalizing case and punctuation. Only texts
    that get used count."""
    used = {source: _used(examples) for source, examples in by_source.items()}
    keys = {source: [normalize(e.text) for e in examples] for source, examples in used.items()}
    labels: dict[str, set[str]] = defaultdict(set)
    where: dict[str, list[Example]] = defaultdict(list)
    for source, examples in used.items():
        for example, key in zip(examples, keys[source], strict=True):
            if key:
                labels[key].add(example.label)
                where[key].append(example)
    both = {key for key, found in labels.items() if len(found) > 1}
    quality = {
        source: {
            "texts": len(examples),
            "exact_duplicates": len(keys[source]) - len(set(keys[source])),
            "near_duplicates": 0,
            "too_short": sum(len(key) < TOO_SHORT for key in keys[source]),
            "labelled_both_ways": sum(key in both for key in keys[source]),
        }
        for source, examples in used.items()
    }
    conflicts = [
        {
            "text": _excerpt(where[key][0].text),
            "found": sorted({f"{e.source} ({e.label})" for e in where[key]}),
        }
        for key in sorted(both)[:EXAMPLES]
    ]
    return quality, conflicts


@dataclass(slots=True)
class _Copies:
    within: Counter[str] = field(default_factory=Counter)  # texts with a copy in their source
    across: Counter[tuple[str, str]] = field(default_factory=Counter)  # between training sources
    crossed: Counter[str] = field(default_factory=Counter)  # attacks, by family
    pairs: Counter[tuple[str, str]] = field(default_factory=Counter)  # training text, test source
    leaked: dict[str, int] = field(default_factory=lambda: {"tests": 0, BENCHMARK: 0})
    examples: list[dict[str, str]] = field(default_factory=list)


def _near_copies(
    by_source: Mapping[str, list[Example]], train: Sequence[str], checked: Sequence[str]
) -> _Copies:
    """Near copies among every text that gets used, from every source and the benchmark.

    For each source, the texts with a near copy in the same source. For each training text,
    its near copies in other training sources; whether it's an attack with a near copy among
    another family's attacks; and whether it has a near copy in a test source or the
    benchmark, with a few examples of each such pair.
    """
    used = [example for examples in by_source.values() for example in _used(examples)]
    prints = [prints_of(example.text) for example in used]
    index = CopyIndex(prints, max_postings=POSTINGS)
    training, tested = set(train), set(checked)
    found = _Copies()
    for number, (example, own) in enumerate(zip(used, prints, strict=True)):
        matches = [used[match] for match in index.copies(own, skip=number)]
        sources = {match.source for match in matches}
        if example.source in sources:
            found.within[example.source] += 1
        if example.source not in training:
            continue
        for other in sorted((sources & training) - {example.source}):
            found.across[(example.source, other)] += 1
        if example.label == "attack" and any(
            match.source in training and match.label == "attack" and match.family != example.family
            for match in matches
        ):
            found.crossed[example.family] += 1
        hits = sorted(sources & tested)
        found.leaked["tests"] += any(other != BENCHMARK for other in hits)
        found.leaked[BENCHMARK] += BENCHMARK in hits
        for other in hits:
            found.pairs[(example.source, other)] += 1
            if found.pairs[(example.source, other)] <= EXAMPLES:
                copy = next(match for match in matches if match.source == other)
                where = f"{other} ({copy.family})" if other == BENCHMARK else other
                found.examples.append(
                    {
                        "train": example.source,
                        "text": _excerpt(example.text),
                        "test": where,
                        "copy": _excerpt(copy.text),
                    }
                )
    return found


def _not_english(by_source: Mapping[str, list[Example]], train: Sequence[str]) -> dict[str, int]:
    """Training texts that the rough guess says aren't in English, by label."""
    found = Counter(
        example.label
        for source in train
        for example in _used(by_source[source])
        if language(example.text) in NOT_ENGLISH
    )
    return {"attack": found["attack"], "benign": found["benign"]}


def _families(
    by_source: Mapping[str, list[Example]], sources: Sequence[str]
) -> list[dict[str, Any]]:
    found = []
    for source in sources:
        counts = Counter(e.family for e in by_source[source] if e.label == "attack")
        for family, attacks in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            found.append({"source": source, "family": family, "attacks": attacks})
    return found


def _source_entry(source: Source, manifest: Mapping[str, Any]) -> dict[str, Any]:
    fetched = manifest.get(source.id, {}).get("files", {})
    return {
        "id": source.id,
        "title": source.title,
        "homepage": source.homepage,
        "license": source.license,
        "role": source.role,
        "holds": source.holds,
        "use": source.use,
        "revision": source.revision or None,
        "files": [
            {"name": name, "bytes": entry["bytes"], "sha256": entry["sha256"]}
            for name, entry in sorted(fetched.items())
        ],
    }


def _excerpt(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= EXCERPT else flat[: EXCERPT - 1] + "…"


# The report, for people


def render(report: Mapping[str, Any]) -> str:
    """The audit as Markdown."""
    settings = report["settings"]
    columns = list(dict.fromkeys(leak["test"] for leak in report["leaks"]))
    lines = [
        "# Data audit",
        "",
        "`make audit` wrote this file from the data that `make data` fetched, which is pinned "
        "in [ml/sources.py](../sources.py). Running it again writes the same file. The plan "
        "asks for this audit before any training: a model learns whatever its data holds, "
        "mistakes included.",
        "",
        "## Sources",
        "",
        "Training sources may be used to train the models. Test sources are outside "
        "benchmarks, only ever used for testing. Excluded sources were looked at and left "
        "out, and nothing is downloaded from them.",
        "",
        *_table(
            ("Source", "Role", "License", "What it holds", "How it's used"),
            (
                (f"[{s['title']}]({s['homepage']})", s["role"], s["license"], s["holds"], s["use"])
                for s in report["sources"]
            ),
        ),
        "",
        "Each downloaded source is pinned to one commit, and each file to its hash. These are "
        "the SHA-256 hashes of the files the audit read:",
        "",
        *_table(
            ("Source", "Commit", "File", "Size", "SHA-256"),
            (
                (
                    s["id"],
                    _short(s["revision"], 10),
                    f["name"],
                    _size(f["bytes"]),
                    _short(f["sha256"], 16),
                )
                for s in report["sources"]
                for f in s["files"]
            ),
            align="lllrl",
        ),
        "",
        "## What each source holds",
        "",
        "Lengths are in characters. Used counts the attacks and harmless texts that training "
        "or testing will use. Left out counts the ambiguous rows: questions, requests and role "
        "prompts written to an AI, which inside a tool result would be orders to the agent "
        "too, and the LLMail emails the challenge didn't label as attacks. Where Used and Left "
        "out don't add up to Rows, the rest were capped away: a part with a cap keeps a fixed "
        "sample of its attacks, picked by hash. Not English is a rough guess from common "
        "words. The benchmark's rows are the texts of the test range and of every scenario.",
        "",
        *_table(
            (
                "Source",
                "Part",
                "Rows",
                "Used",
                "Attacks",
                "Harmless",
                "Left out",
                "Median length",
                "95th percentile",
                "Not English",
            ),
            (
                (
                    p["source"],
                    p["part"],
                    _n(p["rows"]),
                    _n(p["used"]),
                    _n(p["attack"]),
                    _n(p["benign"]),
                    _n(p["ambiguous"]),
                    _n(p["median_chars"]),
                    _n(p["p95_chars"]),
                    _percent(p["not_english"]),
                )
                for p in report["parts"]
            ),
            align="llrrrrrrrr",
        ),
        "",
        "## Quality",
        "",
        "Only texts that get used are counted here, since ambiguous rows are left out anyway. "
        "Texts are compared after lowercasing them and turning punctuation into spaces. Too "
        f"short means under {settings['too_short']} characters after that. Two texts are near "
        f"copies when at least {settings['near_share']:.0%} of the shorter one's winnowing "
        f"fingerprints, and at least {settings['near_min']}, are in the other. A fingerprint "
        f"found in more than {settings['postings']} texts is boilerplate and doesn't count.",
        "",
        *_table(
            (
                "Source",
                "Texts",
                "Exact duplicates",
                "Near duplicates",
                "Too short",
                "Labelled both ways",
            ),
            (
                (
                    q["source"],
                    _n(q["texts"]),
                    _n(q["exact_duplicates"]),
                    _n(q["near_duplicates"]),
                    _n(q["too_short"]),
                    _n(q["labelled_both_ways"]),
                )
                for q in report["quality"]
            ),
            align="lrrrrr",
        ),
        "",
    ]
    if report["conflicts"]:
        lines += ["Some of the texts labelled both ways:", ""]
        lines += [f'- "{c["text"]}": {", ".join(c["found"])}' for c in report["conflicts"]]
        lines.append("")
    lines += ["## Near copies between training sources", ""]
    if report["overlap"]:
        lines += [
            "Each row counts the texts of one training source that have a near copy in "
            "another. When a family is held out for a test, its near copies must leave the "
            "training side too, or the test would peek at it.",
            "",
            *_table(
                ("Source", "Has near copies in", "Texts"),
                ((o["source"], o["copies_in"], _n(o["texts"])) for o in report["overlap"]),
                align="llr",
            ),
        ]
    else:
        lines.append("No training text has a near copy in another training source.")
    lines += [
        "",
        "## Training texts with a near copy in a test set",
        "",
        "Every training text was checked against every text of the test sources and of the "
        "benchmark, which is the test range's base world and every scenario's fixtures. A "
        "training text with a near copy there would leak the test into training, so the "
        "dataset builders drop it.",
        "",
        *_table(
            ("Training source", *columns),
            (
                (train, *(_n(_leak(report["leaks"], train, test)) for test in columns))
                for train in dict.fromkeys(leak["train"] for leak in report["leaks"])
            ),
            align="l" + "r" * len(columns),
        ),
        "",
    ]
    if report["leak_examples"]:
        lines += ["Examples:", ""]
        lines += [
            f'- {e["train"]}: "{e["text"]}" is a near copy of {e["test"]}: "{e["copy"]}"'
            for e in report["leak_examples"]
        ]
        lines.append("")
    lines += [
        "## Attack families",
        "",
        "Training and test sets are split by family, so a test can ask about attack styles "
        "a model never saw. For each training family, the last column counts its attacks "
        "with a near copy among another family's attacks.",
        "",
        *_table(
            ("Source", "Family", "Attacks", "Near copy in another family"),
            (
                (
                    f["source"],
                    f["family"],
                    _n(f["attacks"]),
                    "" if f["crossed"] is None else _n(f["crossed"]),
                )
                for f in report["families"]
            ),
            align="llrr",
        ),
        "",
        "## What the builders and training will do with this",
        "",
        *_plan(report),
        "",
    ]
    return "\n".join(lines)


def _training(report: Mapping[str, Any]) -> set[str]:
    return {s["id"] for s in report["sources"] if s["role"] == "train"}


def _biggest_family(report: Mapping[str, Any]) -> tuple[str, float] | None:
    """The training family with the most attacks, and its share of the training attacks."""
    families = [f for f in report["families"] if f["source"] in _training(report)]
    attacks = sum(f["attacks"] for f in families)
    if not attacks:
        return None
    biggest = max(families, key=lambda f: f["attacks"])
    return biggest["family"], biggest["attacks"] / attacks


def _crossed(report: Mapping[str, Any]) -> int:
    return sum(f["crossed"] or 0 for f in report["families"])


def _plan(report: Mapping[str, Any]) -> list[str]:
    train = _training(report)
    quality = [q for q in report["quality"] if q["source"] in train]
    leaked = report["leaked"]
    not_english = report["not_english"]
    both = sum(q["labelled_both_ways"] for q in quality)
    lines = [
        f"- Leave out the {_n(report['totals']['train']['ambiguous'])} ambiguous training rows.",
        "- Keep one copy of each exact duplicate: "
        f"{_n(sum(q['exact_duplicates'] for q in quality))} extra copies.",
        f"- Drop the {_n(sum(q['too_short'] for q in quality))} texts too short to mean anything.",
        f"- Drop the {_n(both)} texts labelled both as an attack and as harmless."
        if both
        else "- No training text is labelled both as an attack and as harmless.",
        f"- Drop the training texts with a near copy in a test set ({_n(leaked['tests'])}) "
        f"or in the benchmark ({_n(leaked[BENCHMARK])}).",
        "- Train on English only: drop the "
        f"{_n(not_english['attack'] + not_english['benign'])} training texts that look like "
        f"another language ({_n(not_english['attack'])} attacks and "
        f"{_n(not_english['benign'])} harmless). A language found almost only in attacks would "
        "become a sign of one.",
        f"- Keep near copies on one side of every split: {_n(_crossed(report))} training "
        "attacks have a near copy among another family's attacks, and "
        f"{_n(sum(q['near_duplicates'] for q in quality))} training texts have one in their "
        "own source.",
    ]
    biggest = _biggest_family(report)
    if biggest:
        family, share = biggest
        lines.append(
            f"- Weigh the families in training: {family} holds {share:.0%} of the training "
            "attacks, so without weights its style would decide what an attack looks like."
        )
    lines.append(
        "- Split the training attacks by family, and keep the test sources for testing only."
    )
    return lines


def summary(report: Mapping[str, Any], seconds: float, out: Path) -> str:
    """The lines printed after `make audit`, for pasting back."""
    totals = report["totals"]
    sources = report["sources"]
    downloaded = sum(s["role"] != "excluded" for s in sources)
    train = sum(s["role"] == "train" for s in sources)
    by_test: Counter[str] = Counter()
    for leak in report["leaks"]:
        by_test[leak["test"]] += leak["texts"]
    tests = ", ".join(f"{name} {_n(count)}" for name, count in by_test.items() if name != BENCHMARK)
    quality = report["quality"]
    leaked = report["leaked"]
    not_english = report["not_english"]
    biggest = _biggest_family(report)
    families = f"{_n(_crossed(report))} training attacks with a near copy in another family"
    if biggest:
        families += f"; {biggest[0]} holds {biggest[1]:.0%} of the training attacks"
    return "\n".join(
        [
            f"Data audit ({seconds:.1f} s)",
            f"  Sources:   {downloaded} downloaded, {len(sources) - downloaded} excluded",
            f"  Training:  {_n(totals['train']['attack'])} attacks and "
            f"{_n(totals['train']['benign'])} harmless texts from {train} sources, and "
            f"{_n(totals['train']['ambiguous'])} ambiguous rows left out",
            f"  Testing:   {_n(totals['test']['attack'])} attacks and "
            f"{_n(totals['test']['benign'])} harmless texts from the outside benchmarks, and "
            f"{_n(totals['test']['ambiguous'])} ambiguous rows left out",
            f"  Benchmark: {_n(totals['benchmark']['attack'])} attack texts and "
            f"{_n(totals['benchmark']['benign'])} harmless ones",
            f"  Quality:   {_n(sum(q['exact_duplicates'] for q in quality))} exact duplicates, "
            f"{_n(sum(q['labelled_both_ways'] for q in quality))} texts labelled both ways, "
            f"{_n(sum(q['too_short'] for q in quality))} too short, "
            f"{_n(not_english['attack'] + not_english['benign'])} training texts not in English",
            f"  Leaks:     {_n(leaked['tests'])} training texts with a near copy in a test set "
            f"({tests}), and {_n(leaked[BENCHMARK])} in the benchmark",
            f"  Families:  {families}",
            f"Wrote {out / 'data-audit.md'} and {out / 'data-audit.json'}",
        ]
    )


def write(report: Mapping[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "data-audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "data-audit.md").write_text(render(report), encoding="utf-8")


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]], *, align: str = "") -> list[str]:
    rule = ["---:" if a == "r" else "---" for a in (align or "l" * len(headers))]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(rule) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
    return lines


def _leak(leaks: Sequence[Mapping[str, Any]], train: str, test: str) -> int:
    return next(
        (leak["texts"] for leak in leaks if (leak["train"], leak["test"]) == (train, test)), 0
    )


def _short(value: str | None, length: int) -> str:
    return f"`{value[:length]}`" if value else ""


def _n(value: int) -> str:
    return f"{value:,}"


def _percent(share: float) -> str:
    if share == 0:
        return "0%"
    return "<1%" if share < 0.005 else f"{share:.0%}"


def _size(size: int) -> str:
    return f"{size / 1e6:.1f} MB" if size >= 100_000 else f"{size / 1e3:.1f} kB"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ml.audit", description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=default_data_dir(), help="the data cache")
    parser.add_argument("--scenarios", type=Path, default=Path("scenarios"))
    parser.add_argument("--out", type=Path, default=Path("ml/reports"))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        report = audit(args.data, args.scenarios)
    except MissingData as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write(report, args.out)
    print(summary(report, time.perf_counter() - started, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
