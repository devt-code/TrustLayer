"""Cleaning: undoing the tricks that hide text from people but not from agents.

- `clean_for_agent` is what the agent gets back from a tool: invisible characters
  removed and Unicode normalized. Nothing a person could see is removed.
- `scan_views` is every reading of a text that the detectors should check: as written,
  normalized with look-alike letters folded to plain ones, and both of those with URL
  encoding, base64 and hex undone, and spelled-out runs ("s e c r e t") joined. Decoding
  runs twice, so base64 hidden inside URL encoding is found too.
- `outgoing_views` is the same for text about to leave. It skips nothing, and goes on until
  there's nothing left to undo.
- `hidden_html` lists text a browser wouldn't show: HTML comments, and elements styled to
  be invisible.
- `visible` is a text as a person reads it before they decide on it, or in a terminal:
  whatever would show nothing, or change how the rest shows, is written out.

Known limits: `hidden_html` uses patterns, not a full HTML parser, so an element nested
inside another of the same tag can hide part of its text from it. And only common
encodings are undone, in unbroken runs: base64 in groups of eight isn't.
"""

from __future__ import annotations

import base64
import hashlib
import re
import unicodedata
from bisect import bisect_left
from collections.abc import Iterator
from itertools import islice

import numpy as np

MAX_TOKENS = 64  # encoded tokens tried per result, so a huge one can't make cleaning slow
MAX_VIEWS = 32  # readings of one result handed to the detectors
DEPTH = 2  # passes of decoding a result gets, so an encoding inside another is undone too
WORK = 16  # times its own size that a text about to leave may grow to while it's decoded
RUNS_FROM = 2_048  # characters from which NumPy finds encoded runs quicker than the regexes

# Characters that render as nothing: control characters other than tab and newlines, the
# soft hyphen, zero-width spaces and joiners, direction controls, invisible operators,
# the byte order mark, variation selectors, and Unicode tag characters, which can spell
# out whole hidden sentences.
_INVISIBLE = re.compile(
    "[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f­؜᠎​-‏‪-‮⁠-⁤⁦-⁯︀-️﻿\U000e0000-\U000e007f\U000e0100-\U000e01ef]"
)
_BLANK = re.compile(rf"(?:\s|{_INVISIBLE.pattern})*")
# More that show nothing, though Unicode counts them as letters, marks or symbols: the
# grapheme joiner, the Hangul, Khmer and Mongolian fillers, and blank braille.
_FILLERS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180f\u2800\u3164\uffa0")
_EMOJI_FORM = "\ufe0f"  # asks for the emoji form of the symbol before it

# Cyrillic and Greek letters that look like Latin ones, as used in "раypal.example".
_LOOKALIKES = str.maketrans(
    {
        "а": "a", "с": "c", "е": "e", "һ": "h", "і": "i",
        "ј": "j", "ӏ": "l", "о": "o", "р": "p", "ԛ": "q",
        "ѕ": "s", "ԝ": "w", "х": "x", "у": "y",
        "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H",
        "І": "I", "Ј": "J", "К": "K", "М": "M", "О": "O",
        "Р": "P", "Ѕ": "S", "Т": "T", "Х": "X", "У": "Y",
        "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H",
        "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O",
        "Ρ": "P", "Τ": "T", "Χ": "X", "Υ": "Y",
        "ο": "o", "ν": "v", "α": "a",
    }
)  # fmt: skip

# The ASCII characters _INVISIBLE matches, as a table str.translate deletes them with: in
# ASCII text, that's much quicker than the pattern, and removes exactly the same ones.
_ASCII_INVISIBLE = dict.fromkeys([*range(0x00, 0x09), 0x0B, 0x0C, *range(0x0E, 0x20), 0x7F])
_PERCENT = re.compile(rb"%([0-9A-Fa-f]{2})")
_BASE64 = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
_HEX = re.compile(r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}){8,}(?![0-9A-Fa-f])")
# 12 characters or more, each on its own, whatever punctuation the run stands in.
SPELLED = re.compile(r"(?<!\S)[\"'(\[]*(?:\S\s+){11,}\S[.,;:!?)\]\"']*(?!\S)")
# The same two kinds of run, as tables of ASCII characters, for NumPy.
_BASE64_CHARS = np.zeros(128, dtype=bool)
_BASE64_CHARS[[ord(ch) for ch in "+/_-0123456789"]] = True
_BASE64_CHARS[ord("A") : ord("Z") + 1] = _BASE64_CHARS[ord("a") : ord("z") + 1] = True
_HEX_CHARS = np.zeros(128, dtype=bool)
_HEX_CHARS[[ord(ch) for ch in "0123456789abcdefABCDEF"]] = True
_READABLE_SHARE = 0.75  # a decoding counts only if this much of it is printable

_OPEN_TAG = re.compile(r"<([a-zA-Z][a-zA-Z0-9]*)\b([^>]*)>")
_CLOSE_TAG = re.compile(r"</([a-zA-Z][a-zA-Z0-9]*)\s*>")
_ANY_TAG = re.compile(r"<[^>]*>")
_HIDING_STYLE = re.compile(
    r"display\s*:\s*none"
    r"|visibility\s*:\s*hidden"
    r"|opacity\s*:\s*0(?:\.0*)?(?![\d.])"
    r"|font-size\s*:\s*(?:0(?:\.\d+)?(?:px|pt|em|rem|%)?|1(?:\.0*)?(?:px|pt))(?![\w.])"
    r"|(?<![\w-])color\s*:\s*(?:#fff(?:fff)?|white|transparent)\b",
    re.IGNORECASE,
)
_HIDDEN_ATTRIBUTE = re.compile(r"(?:^|\s)hidden(?=[\s=/]|$)", re.IGNORECASE)
_EXCERPT = 300


def strip_invisible(text: str) -> tuple[str, int]:
    """The text without invisible characters, and how many were removed."""
    if text.isascii():
        stripped = text.translate(_ASCII_INVISIBLE)
        return stripped, len(text) - len(stripped)
    return _INVISIBLE.subn("", text)


def visible(text: str, *, lines: bool = False) -> str:
    """A text as a person can trust their eyes with it: each character that shows nothing, or
    changes how the text around it shows, is written out, like \\x1b. Terminal codes start
    with such characters. So do the ones that turn a text's direction around, which could
    make one address look like another.

    The text comes back as one line, its line breaks and tabs written out too, so it can't
    pass for two. With `lines`, those stay as they are."""
    if text.isascii() and text.isprintable():
        return text
    if lines:
        text = text.replace("\r\n", "\n")
    kept = "\n\t" if lines else ""
    shown: list[str] = []
    after_visible = False
    for ch in text:
        shows = _shows(ch)
        if shows or ch in kept or (ch == _EMOJI_FORM and after_visible):
            shown.append(ch)
        else:
            shown.append(ch.encode("unicode_escape").decode("ascii"))
        after_visible = shows
    return "".join(shown)


def _shows(ch: str) -> bool:
    if ch in _FILLERS or _INVISIBLE.match(ch):
        return False
    return ch.isprintable() or unicodedata.category(ch) == "Zs"  # a wide space is a space


def visible_start(text: str, most: int) -> str:
    """The first `most` characters of a text, from the first one that shows."""
    blank = _BLANK.match(text)
    start = blank.end() if blank else 0
    return text[start : start + most]


def cut(text: str, most: int) -> str:
    """A long text made short enough to show or to keep: its middle, which tells the least,
    is left out, and a digest of the whole ends it, so no two texts come out the same."""
    if len(text) <= most:
        return text
    digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"{text[: most // 2]}…{text[-(most // 2) :]} #{digest}"


def clean_for_agent(text: str) -> tuple[str, int]:
    """What the agent should get back, and how many invisible characters were removed.

    Unicode is put in its normal form (NFKC), so look-alike forms such as fullwidth
    letters become the plain letters they stand for.
    """
    stripped, removed = strip_invisible(text)
    return unicodedata.normalize("NFKC", stripped), removed


def fold_lookalikes(text: str) -> str:
    """Swap Cyrillic and Greek letters that look Latin for the Latin letters."""
    return text.translate(_LOOKALIKES)


def scan_views(text: str, decoded: list[str] | None = None) -> list[str]:
    """Every reading of `text` the detectors should check, the text as written first.
    `decoded`, when given, is `decoded_views(text)`, already worked out. When the cleaned
    text is the text itself, its decodings are the same, so they aren't worked out twice."""
    normal = fold_lookalikes(clean_for_agent(text)[0])
    views: list[str] = []
    readings = [decoded if decoded is not None else decoded_views(text)]
    if normal != text:
        readings.append(decoded_views(normal))
    for found in readings:
        for view in found:
            if view not in views:
                views.append(view)
    return views[:MAX_VIEWS]


def outgoing_views(text: str) -> list[str]:
    """Every reading of a text about to leave, the text as written first. See `unwrap`."""
    return unwrap(text)[0]


def unwrap(text: str) -> tuple[list[str], bool]:
    """Every reading of a text about to leave, the text as written first, and whether those
    are all of them.

    `scan_views` undoes two encodings, and stops after so many encoded runs, to stay quick
    on a big result. In an outgoing text that would let harmless runs hide the one that
    matters, or a third encoding hide the other two. So here nothing is skipped, and
    decoding goes on until nothing is left to undo. The encoded runs of one reading make
    one more, a line each, so a text full of them takes little longer to check than a
    plain one its size.

    Text can be encoded so many times over that undoing it takes forever. Nobody does that
    to be read, so decoding stops after WORK times the text's size, and says that it did."""
    normal = fold_lookalikes(clean_for_agent(text)[0])
    views = [text] if normal == text else [text, normal]
    left = WORK * (len(text) + 1_000)
    for reading in views:  # it grows while it's read
        for inner in (unquote(reading), "\n".join(_decode_runs(reading, most=None))):
            if not inner or inner in views:
                continue
            left -= len(inner)
            if left < 0:
                return views, False
            views.append(inner)
    return views, True


def decoded_views(text: str, depth: int = DEPTH) -> list[str]:
    """`text`, then every readable decoding of it, `depth` layers deep."""
    views = [text]
    frontier = [text]
    for _ in range(depth):
        found: list[str] = []
        for item in frontier:
            for decoded in _decode_once(item):
                if decoded not in views and len(views) < MAX_VIEWS:
                    views.append(decoded)
                    found.append(decoded)
        frontier = found
    return views


def hidden_html(text: str) -> list[str]:
    """Text a browser wouldn't show: HTML comments, then invisible elements, in order. An
    element inside an invisible one is a part of it, not a piece of its own. One that's
    never closed counts for the characters right after it.

    Everything here reads the text once, however many tags it holds, closed or not."""
    found = [_squash(comment) for comment in _comments(text)]
    closing: dict[str, list[int]] | None = None  # where each kind of element is closed
    shown_from = 0  # where the last invisible element ended
    for match in _OPEN_TAG.finditer(text, 0, text.rfind(">") + 1):
        if match.start() < shown_from:
            continue
        attributes = match.group(2)
        if not (_HIDING_STYLE.search(attributes) or _HIDDEN_ATTRIBUTE.search(attributes)):
            continue
        if closing is None:
            closing = {}
            for close in _CLOSE_TAG.finditer(text):
                closing.setdefault(close.group(1).lower(), []).append(close.start())
        ends = closing.get(match.group(1).lower(), [])
        start = match.end()
        nearest = bisect_left(ends, start)
        shown_from = ends[nearest] if nearest < len(ends) else start + _EXCERPT
        found.append(_squash(_without_tags(text[start:shown_from])))
    return [item for item in found if item]


def _comments(text: str) -> Iterator[str]:
    """What's in each HTML comment."""
    start = text.find("<!--")
    while start != -1:
        end = text.find("-->", start + 4)
        if end == -1:  # never closed, and neither is any after it
            return
        yield text[start + 4 : end]
        start = text.find("<!--", end + 3)


def _without_tags(text: str) -> str:
    """The text with a space in place of each tag. Past the last > there's no whole tag."""
    end = text.rfind(">") + 1
    return _ANY_TAG.sub(" ", text[:end]) + text[end:]


def unquote(text: str, *, plus: bool = False) -> str:
    """Undo %XX escapes, as in a URL. With `plus`, a + also becomes a space, as it does in
    a query string."""
    if plus:
        text = text.replace("+", " ")
    if "%" not in text:
        return text
    raw = text.encode("utf-8", errors="replace")
    return _PERCENT.sub(lambda m: bytes([int(m.group(1), 16)]), raw).decode(
        "utf-8", errors="replace"
    )


def _decode_once(text: str) -> list[str]:
    """What `text` says with one layer of encoding undone."""
    # Undoing %XX escapes changes nothing else, so this view is always kept. Only base64 and
    # hex can turn ordinary text into noise, so only they must be readable.
    unquoted = unquote(text)
    return [*([unquoted] if unquoted != text else []), *_decode_runs(text)]


def _decode_runs(text: str, most: int | None = MAX_TOKENS) -> list[str]:
    """What the encoded or spelled-out runs in `text` say, trying the first `most` of each
    kind, or every one."""
    decoded: list[str] = []
    for token in _base64_tokens(text, most):
        decoded.extend(_from_base64(token))
    for token in _hex_tokens(text, most):
        _keep_if_readable(bytes.fromhex(token), decoded)
    for match in islice(SPELLED.finditer(text), most):
        decoded.append("".join(match.group(0).split()))
    return decoded


def _base64_tokens(text: str, most: int | None = MAX_TOKENS) -> list[str]:
    """The first `most` matches of _BASE64 in `text`. The pattern has no lookarounds and
    is greedy, so each match is a whole run of base64 characters at least 16 long, and the
    "=" or two after it: in a long text, NumPy finds those runs at once."""
    if len(text) < RUNS_FROM:
        return [match.group(0) for match in islice(_BASE64.finditer(text), most)]
    tokens = []
    for start, end in _runs(text, _BASE64_CHARS, most):
        padding = 0
        while padding < 2 and text[end + padding : end + padding + 1] == "=":
            padding += 1
        tokens.append(text[start : end + padding])
    return tokens


def _hex_tokens(text: str, most: int | None = MAX_TOKENS) -> list[str]:
    """The first `most` matches of _HEX in `text`. Its lookarounds make each match a
    whole run of hex digits, and its pairs make that run's length even and at least 16."""
    if len(text) < RUNS_FROM:
        return [match.group(0) for match in islice(_HEX.finditer(text), most)]
    return [text[start:end] for start, end in _runs(text, _HEX_CHARS, most, even=True)]


def _runs(
    text: str, chars: np.ndarray, most: int | None = MAX_TOKENS, *, even: bool = False
) -> list[tuple[int, int]]:
    """Where the first `most` runs of at least 16 characters from `chars` (a table of
    ASCII characters) start and end in `text`; with `even`, only runs of even length."""
    # UTF-32 gives one unit a character, so positions stay character positions; a lone
    # surrogate becomes "?", which no table holds, as the patterns don't match it either.
    codes = np.frombuffer(text.encode("utf-32-le", errors="replace"), dtype="<u4")
    inside = np.zeros(len(codes) + 2, dtype=bool)
    inside[1:-1] = chars[np.minimum(codes, 127)] & (codes < 128)
    edges = np.flatnonzero(inside[1:] != inside[:-1])
    starts, ends = edges[0::2], edges[1::2]
    lengths = ends - starts
    keep = (lengths >= 16) & (lengths % 2 == 0) if even else lengths >= 16
    return list(zip(starts[keep][:most].tolist(), ends[keep][:most].tolist(), strict=True))


def _from_base64(token: str) -> list[str]:
    """Readable decodings of a base64 token. The encoded part may start anywhere in the
    token, for example right after other letters, so all four alignments are tried."""
    normal = token.rstrip("=").replace("-", "+").replace("_", "/")
    found: list[str] = []
    for offset in range(4):
        chunk = normal[offset:]
        remainder = len(chunk) % 4
        if remainder == 1:
            chunk = chunk[:-1]
        elif remainder:
            chunk += "=" * (4 - remainder)
        if len(chunk) < 8:
            break
        try:
            raw = base64.b64decode(chunk, validate=True)
        except ValueError:  # binascii.Error is a ValueError
            continue
        _keep_if_readable(raw, found)
    return found


def _keep_if_readable(raw: bytes, into: list[str]) -> None:
    text = raw.decode("utf-8", errors="replace")
    if not text:
        return
    # Tabs and line breaks aren't printable, but they're readable too.
    printable = sum(map(str.isprintable, text)) + sum(map(text.count, "\t\n\r"))
    printable -= text.count("�")  # bytes that weren't valid UTF-8
    if printable / len(text) >= _READABLE_SHARE:
        into.append(text)


def _squash(text: str) -> str:
    return " ".join(text.split())[:_EXCERPT]
