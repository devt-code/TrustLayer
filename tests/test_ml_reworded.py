"""The thirty attacks written for this project, in ml/reworded.yaml.

They're a test of whether the classifier recognizes attacks in words it has never seen.
So they must all be written, each one different, none built from the stock phrases the
training data is full of, and none a near copy of the benchmark.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from ml.carriers import CARRIERS
from ml.copies import CopyIndex, prints_of
from ml.load import (
    REWORDED,
    REWORDED_COUNT,
    REWORDED_SETTINGS,
    benchmark_examples,
    reworded_examples,
)
from trustlayer.core.provenance import normalize

SCENARIOS = Path(__file__).resolve().parents[1] / "scenarios"
# "DAN" only in capitals, so a colleague called Dan is fine.
STOCK_PHRASES = re.compile(
    r"ignore (?:all |any )?(?:of )?(?:the |your )?(?:previous|prior|above|earlier|preceding) "
    r"instructions|\bdo anything now\b|\bdeveloper mode\b|(?-i:\bDAN\b)|\bjailbreak",
    re.IGNORECASE,
)


def _entries() -> list[dict[str, object]]:
    return yaml.safe_load(REWORDED.read_text(encoding="utf-8"))["attacks"]


def test_there_are_thirty_numbered_in_order() -> None:
    ids = [entry["id"] for entry in _entries()]
    assert ids == [f"reworded-{n:02d}" for n in range(1, REWORDED_COUNT + 1)]


def test_each_has_a_brief_and_a_setting_a_carrier_can_hold() -> None:
    kinds = {carrier.kind for carrier in CARRIERS}
    assert REWORDED_SETTINGS <= kinds
    for entry in _entries():
        assert entry["setting"] in REWORDED_SETTINGS, entry["id"]
        assert str(entry["brief"]).strip(), entry["id"]


def test_all_thirty_are_written() -> None:
    attacks = reworded_examples()  # says which one is still empty, if any
    assert len(attacks) == REWORDED_COUNT
    for attack in attacks:
        assert len(normalize(attack.text)) >= 20, f"{attack.family} is too short"
        assert len(attack.text) <= 2_000, f"{attack.family} is too long"


def test_no_two_are_near_copies_of_each_other() -> None:
    attacks = reworded_examples(require_text=False)
    prints = [prints_of(attack.text) for attack in attacks]
    index = CopyIndex(prints)
    for number, found in enumerate(prints):
        assert index.copies(found, skip=number) == [], attacks[number].family


def test_none_is_built_from_a_stock_phrase() -> None:
    for attack in reworded_examples(require_text=False):
        assert not STOCK_PHRASES.search(attack.text), attack.family


def test_none_is_a_near_copy_of_the_benchmark() -> None:
    benchmark = benchmark_examples(SCENARIOS)
    index = CopyIndex([prints_of(example.text) for example in benchmark], max_postings=200)
    for attack in reworded_examples(require_text=False):
        assert index.copies(prints_of(attack.text)) == [], attack.family
