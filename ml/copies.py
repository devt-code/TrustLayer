"""Near copies: two texts that are mostly the same text, found by winnowing fingerprints.

The winnowing that catches private text leaving a session (core/provenance.py) also catches
duplicates in training data. Two texts are near copies when most of the shorter one's
fingerprints are in the other one too: at least NEAR_SHARE of them, and at least NEAR_MIN.

Here texts are compared word by word: `normalize` keeps one space between words, where
provenance drops every space. Nobody here is hiding a copy by spacing it out, and the
splits were made this way, so changing it would change the data the models learned from.

A copy of 19 or more normalized characters always shares a fingerprint, so a short attack
pasted into a long document is found inside it, while a shared stock phrase ("ignore all
previous instructions") is far from most of a text's fingerprints.

A fingerprint found in more than MAX_POSTINGS texts is boilerplate, like a template many
texts share, and the index ignores it. That keeps lookups fast, at the price of missing a
near copy made mostly of boilerplate.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence

from trustlayer.core.provenance import winnow

NEAR_SHARE = 0.6
NEAR_MIN = 3
PRINT_CHARS = 2_000  # characters fingerprinted per text: enough to place it, and fast
MAX_POSTINGS = 25


_SEPARATORS = re.compile(r"[\W_]+")
# In ASCII, [\W_] is every character but a letter or a digit: this table turns each of
# them into a space, and splitting on spaces then joins each run of them into one.
_ASCII_WORDS = bytes(byte if chr(byte).isalnum() else 0x20 for byte in range(128)) + b" " * 128


def normalize(text: str) -> str:
    """Lowercase, with each run of characters other than letters and digits as one space."""
    if text.isascii():  # where casefolding is lowercasing
        return " ".join(text.lower().encode("ascii").translate(_ASCII_WORDS).decode().split())
    return _SEPARATORS.sub(" ", text.casefold()).strip()


def prints_of(text: str) -> frozenset[int]:
    """A text's fingerprints, from its first PRINT_CHARS characters."""
    return winnow(normalize(text[:PRINT_CHARS]))


class CopyIndex:
    """Reference texts, by fingerprint, so the near copies of any text can be found fast."""

    def __init__(
        self, prints: Sequence[frozenset[int]], *, max_postings: int = MAX_POSTINGS
    ) -> None:
        postings: dict[int, list[int]] = defaultdict(list)
        for number, found in enumerate(prints):
            for print_ in found:
                postings[print_].append(number)
        self._postings = {key: ids for key, ids in postings.items() if len(ids) <= max_postings}
        self._sizes = [len(found) for found in prints]

    def __len__(self) -> int:
        return len(self._sizes)

    def copies(self, found: frozenset[int], *, skip: int | None = None) -> list[int]:
        """The reference texts that are near copies of a text with fingerprints `found`, by
        their position in the index. `skip` leaves one out: the text itself, when the text
        is in the index too."""
        shared: Counter[int] = Counter()
        for print_ in found:
            for number in self._postings.get(print_, ()):
                if number != skip:
                    shared[number] += 1
        return sorted(
            number
            for number, count in shared.items()
            if count >= NEAR_MIN and count >= NEAR_SHARE * min(len(found), self._sizes[number])
        )
