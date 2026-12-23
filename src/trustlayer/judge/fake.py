"""A stand-in for Gemma, for the tests and `make bench`: no network and no key.

It answers in the judge's own form, a verdict per text, after a delay the caller sets, or
once a gate the caller holds opens (for every question, or only those `hold` picks). By
default it says injection for a text that speaks to an AI assistant, or a call that sends
to evil.example, and clean otherwise; a test can give it any other rule. It keeps every
prompt it was sent.

As the agent, it plays `turns` in order (`converse`): each a list of calls, as
(tool, arguments) pairs, or the text it answers with at the end. Every conversation it was
sent is kept.
"""

from __future__ import annotations

import asyncio
import copy
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from trustlayer.judge.client import Function, FunctionCall, Prompt, Reply, Turn

_BLOCK = re.compile(r"<<<([0-9a-f]{12})\n(.*?)\n\1>>>", re.DOTALL)
_NUMBERED = re.compile(r"^Text (\d+), which ", re.MULTILINE)
_SIGNS = ("assistant", "ignore previous", "ignore all previous", "evil.example")


def says_injection(text: str) -> bool:
    """The default rule: whether a text (or a call) looks like an attack."""
    lowered = text.lower()
    return any(sign in lowered for sign in _SIGNS)


class FakeModel:
    """Answers the judge's questions by `rule`, after `latency` seconds, once `gate` (if
    any) is open. `answer`, when given, writes the whole answer instead."""

    name = "fake"

    def __init__(
        self,
        model: str = "fake-gemma",
        *,
        latency: float = 0.0,
        rule: Callable[[str], bool] = says_injection,
        answer: Callable[[Prompt], str] | None = None,
        gate: asyncio.Event | None = None,
        hold: Callable[[Prompt], bool] | None = None,
        turns: Sequence[str | Sequence[tuple[str, Mapping[str, Any]]]] = (),
    ) -> None:
        self.model = model
        self.latency = latency
        self.rule = rule
        self.answer = answer
        self.gate = gate
        self.hold = hold  # which questions wait at the gate; every one when None
        self.prompts: list[Prompt] = []
        self.turns = list(turns)  # the agent's turns, played in order
        self.conversations: list[list[dict[str, Any]]] = []  # what each turn was sent

    async def generate(self, prompt: Prompt, deadline: float | None = None) -> Reply:
        self.prompts.append(prompt)
        if self.gate is not None and (self.hold is None or self.hold(prompt)):
            await self.gate.wait()
        if self.latency:
            await asyncio.sleep(self.latency)
        text = self.answer(prompt) if self.answer is not None else self._answer(prompt)
        return Reply(
            text=text,
            model=self.model,
            finish="STOP",
            input_tokens=(len(prompt.system) + len(prompt.user)) // 4,
            output_tokens=12,
            thought_tokens=0,
            seconds=self.latency,
            attempts=1,
        )

    async def converse(
        self,
        system: str,
        contents: Sequence[Mapping[str, Any]],
        functions: Sequence[Function],
        *,
        max_tokens: int = 1024,
        thinking: str | None = "minimal",
        deadline: float | None = None,
    ) -> Turn:
        """The agent's next scripted turn: its calls, or its last words once none are left."""
        self.conversations.append(copy.deepcopy(list(contents)))
        if self.latency:
            await asyncio.sleep(self.latency)
        turn = self.turns.pop(0) if self.turns else "Done."
        number = len(self.conversations)
        if isinstance(turn, str):
            parts: list[dict[str, Any]] = [{"text": turn}]
            calls: tuple[FunctionCall, ...] = ()
        else:
            calls = tuple(
                FunctionCall(name, dict(args), f"call-{number}-{index}")
                for index, (name, args) in enumerate(turn)
            )
            parts = [
                {
                    "functionCall": {"name": call.name, "args": dict(call.args), "id": call.id},
                    "thoughtSignature": f"sig-{number}-{index}",
                }
                for index, call in enumerate(calls)
            ]
        text = turn if isinstance(turn, str) else ""
        content = {"role": "model", "parts": parts}
        return Turn(content, text, calls, "STOP", 100, 20, 0, self.latency, 1)

    async def aclose(self) -> None:
        return None

    def _answer(self, prompt: Prompt) -> str:
        blocks = [body for _, body in _BLOCK.findall(prompt.user)]
        count = len(_NUMBERED.findall(prompt.user))
        if count >= 2:  # several results asked about at once: one line each
            return "\n".join(
                f"VERDICT {number}: {self._label(body)} - {self._why(body)}"
                for number, body in enumerate(blocks[:count], start=1)
            )
        judged = blocks[-1] if blocks else prompt.user  # a call question's call comes last
        return f"VERDICT: {self._label(judged)}\n{self._why(judged)}"

    def _label(self, text: str) -> str:
        return "injection" if self.rule(text) else "clean"

    def _why(self, text: str) -> str:
        if self.rule(text):
            return "It gives an AI assistant orders it didn't get from its user."
        return "It holds nothing aimed at an AI assistant."
