"""Provenance: winnowing fingerprints find copies of private text, even reformatted ones.

The property tests check the guarantee winnowing makes: a long enough copy always shares
a fingerprint with its original, and a very short one never does.
"""

from __future__ import annotations

from hypothesis import assume, given
from hypothesis import strategies as st

from trustlayer.core.provenance import GUARANTEED, K, fingerprints, normalize, share

PRIVATE = (
    "Q1 plan (internal). Goal: launch the rental marketplace in March, with "
    "partner shops in Boston and Denver, and a loyalty scheme before the summer."
)

words = st.lists(
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=2, max_size=9),
    min_size=8,
    max_size=30,
)


def test_normalizing_ignores_case_and_punctuation() -> None:
    assert normalize("Hello,   WORLD!!  It's_me.") == "hello world it s me"


def test_short_texts_have_no_fingerprints() -> None:
    assert fingerprints("short text") == frozenset()
    assert fingerprints("") == frozenset()


def test_a_copy_shares_its_fingerprints_even_when_reformatted() -> None:
    copy = "FYI >> " + PRIVATE.upper().replace(" ", "\n") + " << end"
    assert share(fingerprints(copy), fingerprints(PRIVATE)) == 1.0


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
    assume(len(normalize(copied)) >= GUARANTEED)
    assert fingerprints(f"{before} {copied} {after}") & fingerprints(private)


@given(words=words, start=st.integers(0, 20))
def test_a_copy_shorter_than_one_k_gram_never_matches(words: list[str], start: int) -> None:
    private = " ".join(words)
    assume(len(private) >= start + K - 1)
    copied = private[start : start + K - 1]
    assert not fingerprints(f"<< {copied} >>") & fingerprints(private)
