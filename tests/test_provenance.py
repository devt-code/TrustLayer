"""Provenance: winnowing fingerprints find copies of private text, even reformatted ones.

The property tests check the guarantee winnowing makes: a long enough copy always shares
a fingerprint with its original, and a very short one never does.
"""

from __future__ import annotations

import zlib

import numpy as np
from hypothesis import assume, given
from hypothesis import strategies as st

from trustlayer.core.provenance import (
    _NOT_LETTERS,
    GUARANTEED,
    NUMPY_FROM,
    K,
    W,
    _window_minima,
    _winnow_ascii,
    fingerprints,
    letters,
    share,
    winnow,
)

PRIVATE = (
    "Q1 plan (internal). Goal: launch the rental marketplace in March, with "
    "partner shops in Boston and Denver, and a loyalty scheme before the summer."
)

words = st.lists(
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=2, max_size=9),
    min_size=8,
    max_size=30,
)


def test_only_letters_and_digits_count() -> None:
    assert letters("Hello,   WORLD!!  It's_me, 24/7.") == "helloworlditsme247"
    assert letters("Crème brûlée à Montréal") == "cremebruleeamontreal"
    assert letters("Straße №5") == "strasseno5"


def test_short_texts_have_no_fingerprints() -> None:
    assert fingerprints("short text") == frozenset()
    assert fingerprints("") == frozenset()


def test_a_copy_shares_its_fingerprints_even_when_reformatted() -> None:
    copy = "FYI >> " + PRIVATE.upper().replace(" ", "\n") + " << end"
    assert share(fingerprints(copy), fingerprints(PRIVATE)) == 1.0


def test_spacing_and_accents_dont_hide_a_copy() -> None:
    private = fingerprints(PRIVATE)
    dressed = {
        "a space after every character": " ".join(PRIVATE),
        "a dash after every character": "-".join(PRIVATE),
        "in groups of five": " ".join(PRIVATE[i : i + 5] for i in range(0, len(PRIVATE), 5)),
        "no spaces at all": PRIVATE.replace(" ", ""),
        "accents": PRIVATE.replace("a", "á").replace("e", "ë"),
        "accents as marks of their own": PRIVATE.replace("a", "a\u0301"),
        "bold capitals": "".join(
            chr(0x1D400 + ord(ch) - ord("A")) if "A" <= ch <= "Z" else ch for ch in PRIVATE.upper()
        ),
    }
    for how, copy in dressed.items():
        assert share(fingerprints(copy), private) == 1.0, how


def test_unrelated_text_shares_nothing() -> None:
    other = "The deploy pipeline now caches dependencies and runs tests in parallel."
    assert not fingerprints(other) & fingerprints(PRIVATE)


def test_fingerprints_are_the_same_every_time() -> None:
    assert fingerprints(PRIVATE) == fingerprints(PRIVATE)


@given(
    words=words,
    start=st.integers(0, 20),
    length=st.integers(GUARANTEED, 80),
    before=st.text(max_size=30),
    after=st.text(max_size=30),
)
def test_any_long_enough_copy_shares_a_fingerprint(
    words: list[str], start: int, length: int, before: str, after: str
) -> None:
    private = " ".join(words)
    assume(len(private) >= start + length)
    copied = private[start : start + length]
    assume(len(letters(copied)) >= GUARANTEED)
    assert fingerprints(f"{before} {copied} {after}") & fingerprints(private)


@given(words=words, start=st.integers(0, 20))
def test_a_copy_shorter_than_one_k_gram_never_matches(words: list[str], start: int) -> None:
    private = " ".join(words)
    assume(len(private) >= start + K - 1)
    copied = private[start : start + K - 1]
    assert not fingerprints(f"<< {copied} >>") & fingerprints(private)


# The NumPy path for long ASCII texts gives the same fingerprints as the plain loop.


def plain(normal: str) -> frozenset[int]:
    """The loop NumPy replaced for long ASCII texts, kept here as the reference."""
    hashes = [zlib.crc32(normal[i : i + K].encode("utf-8")) for i in range(len(normal) - K + 1)]
    if len(hashes) <= W:
        return frozenset((min(hashes),))
    return frozenset(min(hashes[i : i + W]) for i in range(len(hashes) - W + 1))


@given(
    normal=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=NUMPY_FROM, max_size=2_000
    ),
    gap=st.sampled_from(["", " ", ", ", "-\n"]),
)
def test_long_ascii_texts_get_the_same_fingerprints_from_numpy(normal: str, gap: str) -> None:
    assert _winnow_ascii(normal) == plain(normal)
    assert fingerprints(gap.join(normal)) == plain(normal)


def test_texts_at_the_threshold_and_beyond_ascii_get_the_reference_fingerprints() -> None:
    base = letters("Q1 plan, internal: launch in March with partner shops in Boston. " * 40)
    for size in (NUMPY_FROM - 1, NUMPY_FROM, NUMPY_FROM + 1, len(base)):
        assert winnow(base[:size]) == plain(base[:size]), size
    accented = "Le plan privé du trimestre : ouvrir à Boston et à Denver. " * 40
    assert letters(accented).isascii()
    assert fingerprints(accented) == plain(letters(accented))
    cyrillic = "План на квартал: открыть магазины в Бостоне и Денвере. " * 40
    assert not letters(cyrillic).isascii()
    assert fingerprints(cyrillic) == plain(letters(cyrillic)), "the plain loop"


@given(st.text(alphabet=st.characters(max_codepoint=127), max_size=300))
def test_ascii_text_loses_the_same_characters_as_the_pattern_drops(text: str) -> None:
    assert letters(text) == _NOT_LETTERS.sub("", text.casefold())


@given(st.lists(st.integers(0, 2**32 - 1), min_size=1, max_size=80), st.integers(1, 12))
def test_window_minima_are_the_smallest_of_each_window(values: list[int], width: int) -> None:
    assume(len(values) >= width)
    expected = [min(values[i : i + width]) for i in range(len(values) - width + 1)]
    assert _window_minima(np.array(values, dtype=np.uint32), width).tolist() == expected
