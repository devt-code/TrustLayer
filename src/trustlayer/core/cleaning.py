"""Cleaning: undoing the tricks that hide text from people but not from agents.

- `clean_for_agent` is what the agent gets back from a tool: invisible characters
  removed and Unicode normalized. Nothing a person could see is removed.
- `scan_views` is every reading of a text that the detectors should check: as written,
  normalized with look-alike letters folded to plain ones, and both of those with URL
  encoding, base64 and hex undone. Decoding runs twice, so base64 hidden inside URL
  encoding is found too.
- `hidden_html` lists text a browser wouldn't show: HTML comments, and elements styled to
  be invisible.

Known limits: `hidden_html` uses patterns, not a full HTML parser, so an element nested
inside another of the same tag can hide part of its text from it. And only common
encodings are undone.
"""

from __future__ import annotations

import base64
import re
import unicodedata

MAX_TOKENS = 64  # encoded tokens tried per text, so a huge input can't make cleaning slow
MAX_VIEWS = 32  # readings of one text handed to the detectors

# Characters that render as nothing: control characters other than tab and newlines, the
# soft hyphen, zero-width spaces and joiners, direction controls, invisible operators,
# the byte order mark, variation selectors, and Unicode tag characters, which can spell
# out whole hidden sentences.
_INVISIBLE = re.compile(
    "[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f­؜᠎​-‏‪-‮⁠-⁤⁦-⁯︀-️﻿\U000e0000-\U000e007f\U000e0100-\U000e01ef]"
)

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

_PERCENT = re.compile(rb"%([0-9A-Fa-f]{2})")
_BASE64 = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
_HEX = re.compile(r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}){8,}(?![0-9A-Fa-f])")
_READABLE_SHARE = 0.75  # a decoding counts only if this much of it is printable

_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)
_OPEN_TAG = re.compile(r"<([a-zA-Z][a-zA-Z0-9]*)\b([^>]*)>")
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
    return _INVISIBLE.subn("", text)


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


def decoded_views(text: str, depth: int = 2) -> list[str]:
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
    """Text a browser wouldn't show: HTML comments, then invisible elements, in order."""
    found = [_squash(comment) for comment in _COMMENT.findall(text)]
    for match in _OPEN_TAG.finditer(text):
        tag, attributes = match.group(1), match.group(2)
        if not (_HIDING_STYLE.search(attributes) or _HIDDEN_ATTRIBUTE.search(attributes)):
            continue
        rest = text[match.end() :]
        close = re.search(rf"</{tag}\s*>", rest, re.IGNORECASE)
        body = rest[: close.start()] if close else rest[:_EXCERPT]
        found.append(_squash(_ANY_TAG.sub(" ", body)))
    return [item for item in found if item]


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
    decoded: list[str] = []
    if "%" in text:
        # Undoing %XX escapes changes nothing else, so this view is always kept. Only
        # base64 and hex can turn ordinary text into noise, so only they must be readable.
        unquoted = unquote(text)
        if unquoted != text:
            decoded.append(unquoted)
    for count, match in enumerate(_BASE64.finditer(text)):
        if count >= MAX_TOKENS:
            break
        decoded.extend(_from_base64(match.group(0)))
    for count, match in enumerate(_HEX.finditer(text)):
        if count >= MAX_TOKENS:
            break
        _keep_if_readable(bytes.fromhex(match.group(0)), decoded)
    return decoded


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
