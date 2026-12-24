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

The checksum is zlib's CRC-32 of the k-gram's UTF-8 bytes. A long text in plain ASCII,
where every character is one byte, gets every k-gram's checksum at once with NumPy, the
same numbers zlib gives: a 64 KB file took 16 ms one k-gram at a time, and takes about
1 ms this way. Short texts, like most outgoing arguments, and any text with other
characters, take the plain loop.
"""

from __future__ import annotations

import re
import zlib

import numpy as np

K = 12  # characters per k-gram
W = 8  # k-grams per window
GUARANTEED = K + W - 1  # a copy at least this long always shares a fingerprint
MAX_CHARS = 1_000_000  # normalized characters fingerprinted per text
NUMPY_FROM = 512  # normalized characters from which NumPy beats the plain loop

_SEPARATORS = re.compile(r"[\W_]+")


def normalize(text: str) -> str:
    """Lowercase, with each run of characters other than letters and digits as one space."""
    return _SEPARATORS.sub(" ", text.casefold()).strip()


def fingerprints(text: str) -> frozenset[int]:
    """The winnowing fingerprints of a text: a small set of checksums that survive copying."""
    normal = normalize(text)[:MAX_CHARS]
    if len(normal) < K:
        return frozenset()
    if len(normal) >= NUMPY_FROM and normal.isascii():
        return _winnow_ascii(normal)
    hashes = [zlib.crc32(normal[i : i + K].encode("utf-8")) for i in range(len(normal) - K + 1)]
    if len(hashes) <= W:
        return frozenset((min(hashes),))
    return frozenset(min(hashes[i : i + W]) for i in range(len(hashes) - W + 1))


def _crc_table() -> np.ndarray:
    """The table zlib's CRC-32 is computed with: the reflected polynomial 0xEDB88320."""
    table = np.zeros(256, dtype=np.uint32)
    for byte in range(256):
        value = byte
        for _ in range(8):
            value = (value >> 1) ^ 0xEDB88320 if value & 1 else value >> 1
        table[byte] = value
    return table


_CRC_TABLE = _crc_table()


def _winnow_ascii(normal: str) -> frozenset[int]:
    """`fingerprints` for an ASCII text at least NUMPY_FROM characters long: the CRC-32 of
    every K-byte window, one byte position at a time for all windows together, then the
    smallest of every W in a row."""
    data = np.frombuffer(normal.encode("ascii"), dtype=np.uint8)
    grams = np.lib.stride_tricks.sliding_window_view(data, K)
    crc = np.full(len(grams), 0xFFFFFFFF, dtype=np.uint32)
    for position in range(K):
        crc = _CRC_TABLE[(crc ^ grams[:, position]) & 0xFF] ^ (crc >> 8)
    hashes = crc ^ np.uint32(0xFFFFFFFF)
    smallest = np.lib.stride_tricks.sliding_window_view(hashes, W).min(axis=1)
    changed = np.empty(len(smallest), dtype=bool)  # neighbouring windows often agree
    changed[0] = True
    np.not_equal(smallest[1:], smallest[:-1], out=changed[1:])
    return frozenset(smallest[changed].tolist())


def share(part: frozenset[int], whole: frozenset[int]) -> float:
    """How much of `whole` also appears in `part`, from 0.0 to 1.0."""
    return len(part & whole) / len(whole) if whole else 0.0
