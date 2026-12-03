"""Provenance: has private text been copied into data on its way out?

When a tool reads something private, the text is fingerprinted with winnowing (Schleimer,
Wilkerson and Aiken, 2003), the method plagiarism checkers use. Outgoing data, including
what it says once encodings are undone, is fingerprinted the same way and compared.

How a text is fingerprinted:
1. It's normalized: lowercased, and every run of characters other than letters and digits
   becomes a single space. Reformatting a copy, by changing case or punctuation, doesn't
   hide it.
2. Every K-character piece (a k-gram) gets a checksum.
3. In every window of W checksums in a row, the smallest one is kept as a fingerprint.

What that guarantees: any copied stretch of at least K + W - 1 normalized characters
shares at least one fingerprint with the original, because some window lies wholly inside
it and both texts keep that window's smallest checksum. A stretch of 2W + K - 1 characters
holds two separate windows, so it shares two, unless the text repeats itself. Stretches
shorter than K characters never match, so short common phrases don't count as copies.

This is plain Python for now. The plan says to measure before optimizing, and the eval
times every call; if large files make it slow, a NumPy rolling hash is the next step.
"""

from __future__ import annotations

import re
import zlib

K = 12  # characters per k-gram
W = 8  # k-grams per window
GUARANTEED = K + W - 1  # a copy at least this long always shares a fingerprint
MAX_CHARS = 1_000_000  # normalized characters fingerprinted per text

_SEPARATORS = re.compile(r"[\W_]+")


def normalize(text: str) -> str:
    """Lowercase, with each run of characters other than letters and digits as one space."""
    return _SEPARATORS.sub(" ", text.casefold()).strip()


def fingerprints(text: str) -> frozenset[int]:
    """The winnowing fingerprints of a text: a small set of checksums that survive copying."""
    normal = normalize(text)[:MAX_CHARS]
    if len(normal) < K:
        return frozenset()
    hashes = [zlib.crc32(normal[i : i + K].encode("utf-8")) for i in range(len(normal) - K + 1)]
    if len(hashes) <= W:
        return frozenset((min(hashes),))
    return frozenset(min(hashes[i : i + W]) for i in range(len(hashes) - W + 1))


def share(part: frozenset[int], whole: frozenset[int]) -> float:
    """How much of `whole` also appears in `part`, from 0.0 to 1.0."""
    return len(part & whole) / len(whole) if whole else 0.0
