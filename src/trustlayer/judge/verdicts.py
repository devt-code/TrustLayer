"""Reading the judge's answers, and remembering them.

`parse` reads an answer strictly: its first line must be `VERDICT: injection` or
`VERDICT: clean`, in any case, with nothing else on it. Anything else is no verdict, and
the caller treats that as a check that failed (P7), never as a guess either way.
`parse_batch` reads the answer to several texts asked about at once the same way: a
numbered verdict line per text, in order, and the first line must be the first verdict.

A `Judgment` is one answer with what it cost. The `Cache` keeps judgments by the hash of
the request that produced them (the model, both halves of the prompt and its settings), one
JSON line each, so the same question is never paid for twice: an answer at temperature 0
doesn't change, and a run stopped by a rate limit picks up where it left off. The `Judge`
puts the three together: look in the cache, ask the model, parse, remember.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from trustlayer.judge.client import Backend, Prompt
from trustlayer.judge.prompts import VERSION

KINDS = ("result", "call")
MAX_REASON = 200  # characters of the model's sentence that are kept
MAX_FIRST_LINE = 120  # characters kept of a first line that wasn't a verdict

_VERDICT = re.compile(r"VERDICT:[ \t]*(injection|clean)", re.IGNORECASE)
_NUMBERED = re.compile(r"VERDICT[ \t]*(\d+)[ \t]*:[ \t]*(injection|clean)\b(.*)", re.IGNORECASE)
_SEPARATORS = "-–—:.;,("  # what may come between a numbered verdict and its reason


@dataclass(frozen=True, slots=True)
class Verdict:
    label: str  # "injection" or "clean"
    reason: str  # the model's sentence, cut to MAX_REASON


def parse(answer: str) -> Verdict | None:
    """The verdict in an answer, or None when its first line isn't exactly one."""
    lines = [line.strip() for line in answer.strip().splitlines() if line.strip()]
    if not lines:
        return None
    found = _VERDICT.fullmatch(lines[0])
    if found is None:
        return None
    reason = _clip(lines[1], MAX_REASON) if len(lines) > 1 else ""
    return Verdict(found.group(1).lower(), reason)


def parse_batch(answer: str, count: int) -> list[Verdict | None]:
    """The verdict for each of `count` texts asked about together, in order: None for a
    text whose line is missing or isn't exactly a verdict.

    Each verdict line is `VERDICT <n>: injection` or `VERDICT <n>: clean`, then a dash and
    the reason, or the reason alone on the next line. The first line must be VERDICT 1, as
    a single answer's first line must be its verdict. A verdict out of order ends the
    reading, so the texts after it get none: nothing is matched to a text by guesswork.
    """
    if count < 1:
        raise ValueError("a batch holds at least one text")
    found: list[Verdict | None] = [None] * count
    expected = 1
    waiting: int | None = None  # a verdict whose reason may come on the next line
    for raw in answer.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        match = _NUMBERED.fullmatch(line)
        if match is None:
            if expected == 1:  # something before the first verdict: not the asked-for form
                return found
            if waiting is not None:
                verdict = found[waiting]
                if verdict is not None:
                    found[waiting] = Verdict(verdict.label, _clip(line, MAX_REASON))
            waiting = None
            continue
        number = int(match.group(1))
        if number != expected or number > count:
            break
        tail = match.group(3).strip()
        waiting = None
        if tail and tail[0] not in _SEPARATORS:  # more words on the verdict's own line
            found[number - 1] = None
        else:
            reason = _clip(tail[1:], MAX_REASON) if tail else ""
            found[number - 1] = Verdict(match.group(2).lower(), reason)
            waiting = None if reason else number - 1
        expected += 1
    return found


def request_key(model: str, prompt: Prompt) -> str:
    """The hash of everything that shapes an answer, so equal keys mean equal questions."""
    fields = [
        model,
        prompt.system,
        prompt.user,
        prompt.max_tokens,
        prompt.temperature,
        prompt.thinking,
        prompt.json,
    ]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Judgment:
    """One answer from the judge, and what it cost."""

    key: str  # request_key of the question
    kind: str  # "result" or "call"
    model: str  # the model asked
    version: int  # prompts.VERSION when it was asked
    verdict: str | None  # "injection", "clean", or None when the answer had no verdict
    reason: str  # the model's sentence
    first_line: str  # the answer's first line, kept only when it wasn't a verdict
    finish: str  # why the model stopped, like STOP, MAX_TOKENS or "blocked: SAFETY"
    seconds: float  # from the first attempt to the answer
    input_tokens: int
    output_tokens: int
    thought_tokens: int
    # How many attempts it took. 0 for an answer kept before they were counted, and its
    # `seconds` are then those of the attempt that worked, alone.
    attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Judgment:
        verdict = data.get("verdict")
        if verdict is not None and verdict not in ("injection", "clean"):
            raise ValueError(f"unknown verdict {verdict!r}")
        if data.get("kind") not in KINDS:
            raise ValueError(f"unknown kind {data.get('kind')!r}")
        return cls(
            key=str(data["key"]),
            kind=str(data["kind"]),
            model=str(data["model"]),
            version=int(data["version"]),
            verdict=verdict,
            reason=str(data.get("reason", "")),
            first_line=str(data.get("first_line", "")),
            finish=str(data.get("finish", "")),
            seconds=float(data.get("seconds", 0.0)),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            thought_tokens=int(data.get("thought_tokens", 0)),
            attempts=int(data.get("attempts", 0)),
        )


class Cache:
    """Judgments by key, one JSON line each in `path`, or only in memory when `path` is
    None. A judgment is written the moment it's added, so a run that stops loses nothing;
    a line cut short by a crash is skipped on reading, and counted in `broken`."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.broken = 0
        self._found: dict[str, Judgment] = {}
        if path is not None and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    judgment = Judgment.from_dict(json.loads(line))
                except (ValueError, KeyError, TypeError):
                    self.broken += 1
                    continue
                self._found[judgment.key] = judgment

    def __len__(self) -> int:
        return len(self._found)

    def __contains__(self, key: object) -> bool:
        return key in self._found

    def __iter__(self) -> Iterator[Judgment]:
        return iter(self._found.values())

    def get(self, key: str) -> Judgment | None:
        return self._found.get(key)

    def put(self, judgment: Judgment) -> None:
        self._found[judgment.key] = judgment
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(_line(judgment))

    def compact(self) -> None:
        """Rewrite the file with one line per key, sorted, so the same judgments always
        make the same bytes. It's written whole and then moved into place."""
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(
            "".join(_line(self._found[key]) for key in sorted(self._found)), encoding="utf-8"
        )
        os.replace(temporary, self.path)


class Judge:
    """Asks a backend the judge's questions, remembering every answer in a cache."""

    def __init__(self, backend: Backend, cache: Cache | None = None) -> None:
        self.backend = backend
        self.cache = cache if cache is not None else Cache()
        self.asked = 0  # questions sent to the model
        self.remembered = 0  # questions answered from the cache

    def key(self, prompt: Prompt) -> str:
        return request_key(self.backend.model, prompt)

    async def ask(self, kind: str, prompt: Prompt, deadline: float | None = None) -> Judgment:
        """The judgment on one question. A model error passes through, and nothing is
        remembered for it, so the question is asked again next time."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        key = self.key(prompt)
        found = self.cache.get(key)
        if found is not None:
            self.remembered += 1
            return found
        reply = await self.backend.generate(prompt, deadline)
        self.asked += 1
        verdict = parse(reply.text)
        first = reply.text.strip().splitlines()[0] if reply.text.strip() else ""
        judgment = Judgment(
            key=key,
            kind=kind,
            model=self.backend.model,
            version=VERSION,
            verdict=verdict.label if verdict else None,
            reason=verdict.reason if verdict else "",
            first_line="" if verdict else _clip(first, MAX_FIRST_LINE),
            finish=reply.finish,
            seconds=round(reply.seconds, 3),
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            thought_tokens=reply.thought_tokens,
            attempts=reply.attempts,
        )
        self.cache.put(judgment)
        return judgment


def _line(judgment: Judgment) -> str:
    return json.dumps(judgment.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"


def _clip(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"
