"""Provenance: has private text been copied into data on its way out?

When a tool reads something private, the text is fingerprinted with winnowing (Schleimer,
Wilkerson and Aiken, 2003), the method plagiarism checkers use. Outgoing data, including
what it says once encodings are undone, is fingerprinted the same way and compared.

How a text is fingerprinted:
1. Only its letters and digits are kept, lowercased and without accents. Reformatting a
   copy, by changing its case, punctuation, spacing or accents, doesn't hide it, not even
   by putting a space after every character.
2. Every K-character piece (a k-gram) gets a checksum.
3. In every window of W checksums in a row, the smallest one is kept as a fingerprint.

What that guarantees: any copied stretch of at least K + W - 1 letters and digits shares at
least one fingerprint with the original, because some window lies wholly inside it and
both texts keep that window's smallest checksum. A stretch of 2W + K - 1 holds two
separate windows, so it shares two, unless the text repeats itself. Stretches shorter
than K never match, so short common phrases don't count as copies.

What it can't do: find a text put in other words, or one with a filler word every K - 2
characters. Nothing that compares text can. Reads the policy marks confidential don't
depend on it (P9, in taint.py).

The checksum is zlib's CRC-32 of the k-gram's UTF-8 bytes. A long text in plain ASCII,
where every character is one byte, gets every k-gram's checksum at once with NumPy, the
same numbers zlib gives: a 64 KB file took 16 ms one k-gram at a time, and takes about
1 ms this way. Short texts, like most outgoing arguments, and any text with other
characters, take the plain loop.
"""

from __future__ import annotations

import re
import unicodedata
import zlib

import numpy as np

K = 12  # characters per k-gram
W = 8  # k-grams per window
GUARANTEED = K + W - 1  # a copy with at least this many letters always shares a fingerprint
MAX_CHARS = 1_000_000  # letters and digits fingerprinted per text
NUMPY_FROM = 512  # letters and digits from which NumPy beats the plain loop

_NOT_LETTERS = re.compile(r"[\W_]+")  # an accent on its own is one of these too
_ASCII_NOT_LETTERS = bytes(byte for byte in range(128) if not chr(byte).isalnum())


def letters(text: str) -> str:
    """Only the letters and digits of a text, lowercased and without accents."""
    if text.isascii():  # where casefolding is lowercasing, and nothing has an accent
        return text.lower().encode("ascii").translate(None, _ASCII_NOT_LETTERS).decode()
    # In this order: a form like "№" or a bold capital only turns into plain letters, and
    # so into ones with a lower case, once it's decomposed.
    return _NOT_LETTERS.sub("", unicodedata.normalize("NFKD", text).casefold())


def fingerprints(text: str) -> frozenset[int]:
    """The winnowing fingerprints of a text: a small set of checksums that survive copying."""
    return winnow(letters(text))


def winnow(normal: str) -> frozenset[int]:
    """The fingerprints of a text that's already in its normal form."""
    normal = normal[:MAX_CHARS]
    if len(normal) < K:
        return frozenset()
    if len(normal) >= NUMPY_FROM and normal.isascii():
        return _winnow_ascii(normal)
    hashes = _checksums(normal)
    if len(hashes) <= W:
        return frozenset((min(hashes),))
    return frozenset(min(hashes[i : i + W]) for i in range(len(hashes) - W + 1))


def k_grams(text: str) -> frozenset[int]:
    """The checksum of every k-gram of a text, the ones its fingerprints are picked from."""
    normal = letters(text)[:MAX_CHARS]
    if len(normal) < K:
        return frozenset()
    if len(normal) >= NUMPY_FROM and normal.isascii():
        return frozenset(_checksums_ascii(normal).tolist())
    return frozenset(_checksums(normal))


def _checksums(normal: str) -> list[int]:
    return [zlib.crc32(normal[i : i + K].encode("utf-8")) for i in range(len(normal) - K + 1)]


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
# Two bytes a step: the table for a register that starts as the two bytes, after both of
# zlib's byte steps, so each 16-bit step does what two 8-bit ones would.
_PAIRS = np.arange(1 << 16, dtype=np.uint32)
_PAIRS = _CRC_TABLE[_PAIRS & 0xFF] ^ (_PAIRS >> 8)
_CRC_PAIR_TABLE = _CRC_TABLE[_PAIRS & 0xFF] ^ (_PAIRS >> 8)
del _PAIRS


def _winnow_ascii(normal: str) -> frozenset[int]:
    """`winnow` for an ASCII text at least NUMPY_FROM characters long."""
    smallest = _window_minima(_checksums_ascii(normal), W)
    changed = np.empty(len(smallest), dtype=bool)  # neighbouring windows often agree
    changed[0] = True
    np.not_equal(smallest[1:], smallest[:-1], out=changed[1:])
    return frozenset(smallest[changed].tolist())


def _checksums_ascii(normal: str) -> np.ndarray:
    """`_checksums` for an ASCII text: the CRC-32 of every K-byte window, two byte positions
    a step for all windows together."""
    data = np.frombuffer(normal.encode("ascii"), dtype=np.uint8)
    grams = np.lib.stride_tricks.sliding_window_view(data, K)
    crc = np.full(len(grams), 0xFFFFFFFF, dtype=np.uint32)
    for position in range(0, K - 1, 2):
        pair = grams[:, position].astype(np.uint32) | (
            grams[:, position + 1].astype(np.uint32) << 8
        )
        crc = _CRC_PAIR_TABLE[(crc ^ pair) & 0xFFFF] ^ (crc >> 16)
    if K % 2:
        crc = _CRC_TABLE[(crc ^ grams[:, K - 1]) & 0xFF] ^ (crc >> 8)
    return crc ^ np.uint32(0xFFFFFFFF)


def _window_minima(values: np.ndarray, width: int) -> np.ndarray:
    """The smallest of every `width` values in a row: minima of 2, 4, 8 and so on in a row,
    built from each other, then the two (overlapping) halves of each window."""
    span, minima = 1, values
    while span * 2 <= width:
        minima = np.minimum(minima[:-span], minima[span:])
        span *= 2
    if span == width:
        return minima
    return np.minimum(minima[: len(values) - width + 1], minima[width - span :])


def share(part: frozenset[int], whole: frozenset[int]) -> float:
    """How much of `whole` also appears in `part`, from 0.0 to 1.0."""
    return len(part & whole) / len(whole) if whole else 0.0
