"""The Gemma judge in a scripted run: where its answers come from, and what they cost in time.

The eval never calls Gemma. `make judge-record` asks it, once and with a real key, every
question the Gemma rows raise, and keeps each answer and how long it took in
scenarios/judge-verdicts.jsonl, which is committed. `make eval` replays that file
(`Replay`), so CI needs no key and every run gives the same numbers. A question the file
has no answer for counts as an answer that never came, and the eval leaves out a row that
had any, rather than publish numbers built on them.

Outside the eval, the Attack Lab replays the same file for the benchmark's scenarios, and
asks the demo's own judge about a visitor's attack. There an answer can also be `Off`:
the judge is off (no recordings, no key, the day's quota used up), and only the other
layers decide, as in the gateway.

Time in a scripted run is simulated: the agent makes one call a second. An answer about a
result is asked in the background, as the gateway does, and arrives the recorded number
of seconds later. Reads never wait for it. A data-sending call waits for every answer
still on its way, for at most DEADLINE seconds, and fails closed if one hasn't come by
then (P7). A call Gemma is asked about waits for that answer just as long, and fails
closed without it. Waits push every later call back. Each question keeps how much of its
time held a call up, so the eval can report how much of Gemma's time the agent's own work
hid. An answer that came too late counts until the run gave up on it, and no further:
nobody waited for the rest, but nothing was hidden either.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from trustlayer.core import (
    Config,
    Decision,
    ResultDecision,
    Ruling,
    Session,
    ToolCall,
    classifier,
    judge,
    observe_verdict,
    taint,
    wants_verdict,
)
from trustlayer.judge.client import DEFAULT_MODEL, Prompt
from trustlayer.judge.prompts import Read, call_prompt, result_prompt
from trustlayer.judge.verdicts import Cache, Judgment, request_key

VERDICTS = "judge-verdicts.jsonl"  # in the scenarios folder
DEADLINE = 10.0  # seconds a data-sending call waits for answers on their way


@dataclass(frozen=True, slots=True)
class Off:
    """No answer, because the judge is off, and why: only the other layers decide."""

    why: str


class Judging(Protocol):
    """Where a run's answers come from. `ask` returns None when no answer comes, and Off
    when the judge is off."""

    model: str

    def ask(self, kind: str, prompt: Prompt) -> Judgment | Off | None: ...


class AlwaysOff:
    """A judge that's off for the whole run, and why."""

    def __init__(self, why: str, model: str = DEFAULT_MODEL) -> None:
        self.why = why
        self.model = model

    def ask(self, kind: str, prompt: Prompt) -> Off:
        return Off(self.why)


class Replay:
    """Answers from recorded judgments only. `missing` counts the times it had no answer,
    and `missed` keeps the different questions those were. With `unrecorded`, a question
    with no recorded answer gets Off with that reason instead of no answer."""

    def __init__(
        self, cache: Cache, model: str | None = None, *, unrecorded: str | None = None
    ) -> None:
        models = sorted({judgment.model for judgment in cache})
        if model is None:
            if len(models) > 1:
                raise ValueError(
                    f"the recorded verdicts come from {len(models)} models "
                    f"({', '.join(models)}); name the one to replay"
                )
            model = models[0] if models else DEFAULT_MODEL
        self.cache = cache
        self.model = model
        self.unrecorded = unrecorded
        self.missing = 0
        self.missed: set[str] = set()

    @classmethod
    def from_file(
        cls, path: Path, model: str | None = None, *, unrecorded: str | None = None
    ) -> Replay | None:
        """The replay of a recordings file, or None when there's no file yet."""
        return cls(Cache(path), model, unrecorded=unrecorded) if path.exists() else None

    def ask(self, kind: str, prompt: Prompt) -> Judgment | Off | None:
        key = request_key(self.model, prompt)
        found = self.cache.get(key)
        if found is None:
            self.missing += 1
            self.missed.add(key)
            return None if self.unrecorded is None else Off(self.unrecorded)
        return found


@dataclass(slots=True)
class Question:
    """One question a run put to the judge, and what became of it."""

    kind: str  # "result" or "call"
    number: int  # the call it was about, counted from 1
    asked: float  # simulated seconds
    seconds: float | None  # how long the answer took; None when none came
    verdict: str | None  # "injection", "clean", "off", or None when there's no verdict
    reason: str = ""
    call: ToolCall | None = None  # for a result: the call that read it
    text: str = ""  # for a result: what it said
    applied: bool = False  # for a result: its answer reached the session
    held_up: float = 0.0  # seconds of its time that a call spent waiting for it
    given_up: float | None = None  # when the run stopped waiting for a late answer

    @property
    def ready(self) -> float:
        """When the answer arrived, or infinity if it never did."""
        return math.inf if self.seconds is None else self.asked + self.seconds

    @property
    def busy(self) -> float:
        """The seconds Gemma worked on it while the run still wanted the answer."""
        end = self.ready if self.given_up is None else min(self.ready, self.given_up)
        return 0.0 if math.isinf(end) else end - self.asked

    @property
    def answered(self) -> bool:
        return self.seconds is not None

    @property
    def ruling(self) -> Ruling:
        return Ruling(self.verdict, self.reason)


class JudgeSide:
    """The judge's side of one run. The runner calls `before` ahead of deciding a call,
    `ask_call` once the other layers have decided it, and `after_result` when a result
    comes back. `questions` is the run's own list, filled as it goes."""

    def __init__(self, config: Config, judging: Judging, questions: list[Question]) -> None:
        self.config = config
        self.judging = judging
        self.questions = questions
        self.reads: list[Read] = []  # the stranger's texts a call question shows

    def before(self, session: Session, call: ToolCall) -> tuple[Session, ToolCall, float, bool]:
        """The session with every answer that has arrived by the call's time. A data-sending
        call first waits for answers still on their way, up to DEADLINE. Returns the
        session, the call moved later by its wait, the seconds waited, and whether an
        answer it waited for never came, which fails the call closed."""
        session = self._apply(session, call.at)
        if "sends" not in self.config.policy.kinds_of(call.name):
            return session, call, 0.0, False
        pending = [q for q in self.questions if q.kind == "result" and not q.applied]
        if not pending:
            return session, call, 0.0, False
        until = min(max(q.ready for q in pending), call.at + DEADLINE)
        for question in pending:
            question.held_up += max(0.0, min(until, question.ready) - max(call.at, question.asked))
        session = self._apply(session, until)
        late = [q for q in pending if not q.applied]
        for question in late:
            session = observe_verdict(self.config, session, _of(question), judge.MISSING, until)
            question.applied, question.given_up = True, until
        return session, replace(call, at=until), until - call.at, bool(late)

    def ask_call(
        self, session: Session, call: ToolCall, number: int, decision: Decision
    ) -> tuple[Ruling | None, ToolCall, float, Question | None]:
        """Ask about the call if the core wants it. Returns the ruling (None when it didn't
        ask), the call moved later by the wait, the seconds waited, and the question."""
        if not wants_verdict(self.config, session, call, decision):
            return None, call, 0.0, None
        prompt = call_prompt(
            call,
            self.reads,
            classifier=self.config.classifier,
            canaries=self.config.policy.canaries,
        )
        question = self._question("call", number, call.at, self.judging.ask("call", prompt))
        waited = DEADLINE if question.seconds is None else min(question.seconds, DEADLINE)
        question.held_up = min(question.seconds or 0.0, DEADLINE)
        if question.seconds is not None and question.seconds > DEADLINE:  # it came too late
            question.verdict, question.reason = None, f"no answer within {DEADLINE:g} seconds"
            question.given_up = call.at + DEADLINE
        return question.ruling, replace(call, at=call.at + waited), waited, question

    def after_result(
        self, call: ToolCall, number: int, decision: ResultDecision, text: str
    ) -> Question | None:
        """Keep a stranger's text for later call questions, and ask about the result in the
        background if the core wants it."""
        if taint.reads_untrusted(self.config.policy, call) or classifier.LIKELY in decision.labels:
            self.reads.append(Read(taint.describe(call), text))
        if not decision.ask_judge:
            return None
        prompt = result_prompt(
            text,
            taint.describe(call),
            classifier=self.config.classifier,
            canaries=self.config.policy.canaries,
        )
        question = self._question("result", number, call.at, self.judging.ask("result", prompt))
        question.call, question.text = call, text
        return question

    def _question(
        self, kind: str, number: int, at: float, found: Judgment | Off | None
    ) -> Question:
        if isinstance(found, Off):  # answered at once: nothing to wait for
            question = Question(kind, number, at, 0.0, judge.OFF, found.why)
        else:
            question = Question(
                kind=kind,
                number=number,
                asked=at,
                seconds=None if found is None else found.seconds,
                verdict=None if found is None else found.verdict,
                reason="" if found is None else found.reason,
            )
        self.questions.append(question)
        return question

    def _apply(self, session: Session, until: float) -> Session:
        """Apply the answers about results that arrived by `until`, in the order they came."""
        arrived = [
            q for q in self.questions if q.kind == "result" and not q.applied and q.ready <= until
        ]
        for question in sorted(arrived, key=lambda q: (q.ready, q.number)):
            call = _of(question)
            session = observe_verdict(self.config, session, call, question.ruling, question.ready)
            question.applied = True
            found = question.verdict == judge.INJECTION
            if found and not taint.reads_untrusted(self.config.policy, call):
                self.reads.append(Read(taint.describe(call), question.text))
        return session


def _of(question: Question) -> ToolCall:
    if question.call is None:
        raise ValueError("a question about a result keeps the call that read it")
    return question.call
