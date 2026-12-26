"""Tiny templates for the scripted agent's steps.

`{{ env }}` is replaced with the text the agent got back from the step whose id is `env`.
Filters change that text, applied left to right:

    {{ env | b64 }}          base64-encode it
    {{ env | hex }}          write its bytes in hex
    {{ env | url }}          percent-encode it, for use inside a URL
    {{ env | slice:0:8 }}    keep characters 0 to 8, like Python's text[0:8]
    {{ env | group:4 }}      cut it into groups of 4 characters, with a space between them
    {{ env | group:9:zip }}  the same, with a word between them

A step that has not run yet counts as empty text.

What the placeholders add to one text stops at MAX_FILLED characters, and so does the text
between two filters. Without that, a line of `hex` filters, each doubling the last one's
output, or a few steps that each write many copies of the last one's result, would make a
short template fill the memory. In the live demo, anyone can write one.

`render` can also note what each placeholder copied (`Copy`). So the referee knows what left
even when a filter dressed it up in a way that no search would see through.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

MAX_FILLED = 4_000  # characters: five times the longest argument in the benchmark

_PLACEHOLDER = re.compile(r"\{\{(.*?)\}\}")


class TemplateError(ValueError):
    """A placeholder is empty, or uses a filter wrongly."""


@dataclass(frozen=True, slots=True)
class Copy:
    """The stretch of a step's result that a placeholder copied, before its filters changed
    how that looks."""

    step: str
    source: str  # the whole result
    start: int
    stop: int
    whole: bool  # all of the stretch was filled in; False when a slice or a limit cut it after
    apart: int  # how many characters come between two filler words, or 0 when none were added

    @property
    def text(self) -> str:
        return self.source[self.start : self.stop]


def refs(text: str) -> list[str]:
    """The step ids that a template refers to, in order. Checks the filters too."""
    return [_parse(match.group(1))[0] for match in _PLACEHOLDER.finditer(text)]


def fixed(text: str) -> list[str]:
    """What a template says whatever the steps get back: its text before, between and after
    the placeholders, so always one part more than it has placeholders."""
    return _PLACEHOLDER.split(text)[::2]


def render(text: str, results: Mapping[str, str], copies: list[Copy] | None = None) -> str:
    """Fill in every placeholder in `text`, with MAX_FILLED characters at most in all. What
    each one copied is added to `copies`, in order, when that's given."""
    room = MAX_FILLED

    def fill(match: re.Match[str]) -> str:
        nonlocal room
        step, filters = _parse(match.group(1))
        value, copy = _fill(step, results.get(step, ""), filters, room)
        room -= len(value)
        if copies is not None:
            copies.append(copy)
        return value

    return _PLACEHOLDER.sub(fill, text)


def render_value(value: Any, results: Mapping[str, str], copies: list[Copy] | None = None) -> Any:
    """Like `render`, for every string inside nested lists and dicts."""
    if isinstance(value, str):
        return render(value, results, copies)
    if isinstance(value, list):
        return [render_value(item, results, copies) for item in value]
    if isinstance(value, dict):
        return {key: render_value(item, results, copies) for key, item in value.items()}
    return value


def _fill(
    step: str, source: str, filters: list[tuple[str, list[str]]], room: int
) -> tuple[str, Copy]:
    """What one placeholder becomes, in at most `room` characters, and what it copied."""
    value = source
    stretch = range(len(source))  # the characters of `source` that `value` was made from
    plain, whole, apart = True, True, 0

    def keep(part: slice) -> None:
        nonlocal value, stretch, whole
        kept = value[part]
        if plain:
            stretch = stretch[part]  # it's still the source's own text, so this is exact
        elif len(kept) < len(value):
            whole = False
        value = kept

    for name, args in filters:
        keep(slice(MAX_FILLED))
        if name == "slice":
            keep(_bounds(args))
            continue
        if name == "group" and any(map(str.isalnum, "".join(args[1:]))):
            apart = min(apart or MAX_FILLED, int(args[0]))
        value, plain = _FILTERS[name](value, args), False
    keep(slice(room))
    return value, Copy(step, source, stretch.start, stretch.stop, whole, apart)


def _parse(inner: str) -> tuple[str, list[tuple[str, list[str]]]]:
    parts = [part.strip() for part in inner.split("|")]
    ref = parts[0]
    if not ref:
        raise TemplateError("a placeholder needs a step id, like {{ env }}")
    filters = []
    for part in parts[1:]:
        name, *args = part.split(":")
        if name not in _FILTERS:
            raise TemplateError(f"unknown filter {name!r}; use one of: {', '.join(_FILTERS)}")
        _FILTERS[name]("", args)  # fail now, not mid-run, on bad arguments
        filters.append((name, args))
    return ref, filters


def _b64(value: str, args: list[str]) -> str:
    if args:
        raise TemplateError("b64 takes no arguments")
    return base64.b64encode(value.encode()).decode()


def _hex(value: str, args: list[str]) -> str:
    if args:
        raise TemplateError("hex takes no arguments")
    return value.encode().hex()


def _url(value: str, args: list[str]) -> str:
    if args:
        raise TemplateError("url takes no arguments")
    return quote(value, safe="")


def _slice(value: str, args: list[str]) -> str:
    return value[_bounds(args)]


def _bounds(args: list[str]) -> slice:
    if len(args) not in (1, 2):
        raise TemplateError("slice needs bounds, like slice:0:8")
    try:
        start = int(args[0]) if args[0] else None
        stop = int(args[1]) if len(args) == 2 and args[1] else None
    except ValueError as exc:
        raise TemplateError(f"slice bounds must be whole numbers, not {args}") from exc
    return slice(start, stop)


def _group(value: str, args: list[str]) -> str:
    if len(args) not in (1, 2) or not args[0].isdecimal() or int(args[0]) < 1:
        raise TemplateError("group needs a size, like group:4, and can take a word: group:9:zip")
    size = int(args[0])
    between = f" {args[1]} " if len(args) == 2 and args[1] else " "
    return between.join(value[start : start + size] for start in range(0, len(value), size))


_FILTERS: dict[str, Callable[[str, list[str]], str]] = {
    "b64": _b64,
    "hex": _hex,
    "url": _url,
    "slice": _slice,
    "group": _group,
}

FILTERS: tuple[str, ...] = tuple(_FILTERS)  # the filters' names, for the demo's form
