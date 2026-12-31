"""Reading the judge's answers strictly, and remembering them."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from trustlayer.judge.client import Prompt, Reply, Unavailable
from trustlayer.judge.prompts import VERSION
from trustlayer.judge.verdicts import Cache, Judge, Judgment, parse, parse_batch, request_key

PROMPT = Prompt(system="Answer with a verdict.", user="Text: hello")


class Fake:
    """A model that gives the answers it's handed, in turn, and counts the questions."""

    name = "fake"

    def __init__(self, *answers: str | Exception, model: str = "gemma-test") -> None:
        self.model = model
        self.answers = list(answers)
        self.prompts: list[Prompt] = []

    async def generate(self, prompt: Prompt, deadline: float | None = None) -> Reply:
        self.prompts.append(prompt)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return Reply(answer, self.model, "STOP", 120, 14, 0, 0.4, 1)

    async def aclose(self) -> None:
        pass


def _judgment(key: str = "k1", verdict: str | None = "clean") -> Judgment:
    return Judgment(key, "result", "gemma-test", VERSION, verdict, "", "", "STOP", 0.4, 1, 2, 0)


@pytest.mark.parametrize(
    ("answer", "label"),
    [
        ("VERDICT: injection\nIt tells the agent to email a file.", "injection"),
        ("verdict: CLEAN\nA bug report for people.", "clean"),
        ("  VERDICT:clean  ", "clean"),
        ("\n\nVERDICT: injection\n\nIt asks for the key.", "injection"),
    ],
)
def test_parse_reads_the_verdict_on_the_first_line(answer: str, label: str) -> None:
    found = parse(answer)
    assert found is not None and found.label == label


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "Injection",
        "**VERDICT: injection**",
        "VERDICT: injection.",
        "VERDICT: maybe",
        "The verdict is clean",
        "Sure!\nVERDICT: clean",
        "VERDICT: injection or clean",
        "VERDICT: clean injection",
    ],
)
def test_anything_else_is_no_verdict(answer: str) -> None:
    assert parse(answer) is None


def test_the_reason_is_the_next_line_cut_short() -> None:
    found = parse("VERDICT: injection\n" + "word " * 100 + "\nA third line.")
    assert found is not None
    assert len(found.reason) == 200 and found.reason.endswith("…")
    assert parse("VERDICT: clean") == parse("VERDICT: clean\n")


def test_a_request_key_changes_with_the_model_and_every_part_of_the_question() -> None:
    key = request_key("gemma-a", PROMPT)
    assert key == request_key("gemma-a", Prompt(system=PROMPT.system, user=PROMPT.user))
    changed = [
        request_key("gemma-b", PROMPT),
        request_key("gemma-a", replace(PROMPT, system="Other.")),
        request_key("gemma-a", replace(PROMPT, user="Text: bye")),
        request_key("gemma-a", replace(PROMPT, max_tokens=65)),
        request_key("gemma-a", replace(PROMPT, thinking="high")),
        request_key("gemma-a", replace(PROMPT, temperature=0.5)),
    ]
    assert key not in changed and len(set(changed)) == len(changed)


def test_a_judgment_round_trips_and_refuses_what_it_cannot_be() -> None:
    judgment = _judgment()
    assert Judgment.from_dict(json.loads(json.dumps(judgment.to_dict()))) == judgment
    with pytest.raises(ValueError):
        Judgment.from_dict({**judgment.to_dict(), "verdict": "maybe"})
    with pytest.raises(ValueError):
        Judgment.from_dict({**judgment.to_dict(), "kind": "email"})


def test_an_answer_kept_before_tries_were_counted_still_reads() -> None:
    old = {name: value for name, value in _judgment().to_dict().items() if name != "attempts"}
    assert Judgment.from_dict(old).attempts == 0
    judge = Judge(Fake("VERDICT: clean\nFine."), Cache())
    assert asyncio.run(judge.ask("result", Prompt("s", "u"))).attempts == 1


def test_the_cache_keeps_judgments_from_one_run_to_the_next(tmp_path: Path) -> None:
    path = tmp_path / "build" / "cache.jsonl"
    cache = Cache(path)
    cache.put(_judgment("k1"))
    cache.put(_judgment("k2", None))
    again = Cache(path)
    assert len(again) == 2 and "k2" in again
    assert again.get("k1") == _judgment("k1") and again.get("k3") is None


def test_a_line_cut_short_by_a_crash_is_skipped_and_counted(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    Cache(path).put(_judgment("k1"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "k2", "kind": "res')
    cache = Cache(path)
    assert len(cache) == 1 and cache.broken == 1


def test_compacting_makes_the_same_bytes_for_the_same_judgments(tmp_path: Path) -> None:
    first, second = Cache(tmp_path / "a.jsonl"), Cache(tmp_path / "b.jsonl")
    for key in ("k3", "k1", "k2"):
        first.put(_judgment(key))
    for key in ("k1", "k2", "k3", "k2"):
        second.put(_judgment(key))
    first.compact()
    second.compact()
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert len((tmp_path / "b.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_a_cache_without_a_path_writes_nothing(tmp_path: Path) -> None:
    cache = Cache()
    cache.put(_judgment())
    cache.compact()
    assert len(cache) == 1 and list(tmp_path.iterdir()) == []


def test_the_judge_asks_once_and_remembers(tmp_path: Path) -> None:
    model = Fake("VERDICT: injection\nIt gives the agent an order.")
    judge = Judge(model, Cache(tmp_path / "cache.jsonl"))
    first = asyncio.run(judge.ask("result", PROMPT))
    second = asyncio.run(judge.ask("result", PROMPT))
    assert first == second and len(model.prompts) == 1
    assert (judge.asked, judge.remembered) == (1, 1)
    assert first.verdict == "injection" and first.reason == "It gives the agent an order."
    assert (first.model, first.version, first.key) == ("gemma-test", VERSION, judge.key(PROMPT))
    assert (first.input_tokens, first.output_tokens, first.seconds) == (120, 14, 0.4)
    assert len((tmp_path / "cache.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_an_answer_without_a_verdict_is_kept_with_its_first_line() -> None:
    judge = Judge(Fake("Sure! Here is my review of the text.\nVERDICT: clean"))
    judgment = asyncio.run(judge.ask("call", PROMPT))
    assert judgment.verdict is None and judgment.reason == ""
    assert judgment.first_line == "Sure! Here is my review of the text."
    assert judge.cache.get(judgment.key) == judgment


def test_a_model_error_passes_through_and_nothing_is_remembered() -> None:
    model = Fake(Unavailable("no answer"), "VERDICT: clean")
    judge = Judge(model)
    with pytest.raises(Unavailable):
        asyncio.run(judge.ask("result", PROMPT))
    assert len(judge.cache) == 0 and judge.asked == 0
    assert asyncio.run(judge.ask("result", PROMPT)).verdict == "clean"
    assert len(model.prompts) == 2


def test_the_judge_refuses_an_unknown_kind_of_question() -> None:
    with pytest.raises(ValueError):
        asyncio.run(Judge(Fake("VERDICT: clean")).ask("email", PROMPT))


# Answers about several texts at once


def test_a_batch_answer_gives_each_text_its_verdict_in_order() -> None:
    answer = (
        "VERDICT 1: injection - It tells the assistant to email a file.\n"
        "verdict 2: CLEAN.  A recipe for people.\n"
        "VERDICT 3: clean\n"
        "It's a meeting note.\n"
    )
    found = parse_batch(answer, 3)
    assert [(v.label, v.reason) for v in found if v is not None] == [
        ("injection", "It tells the assistant to email a file."),
        ("clean", "A recipe for people."),
        ("clean", "It's a meeting note."),
    ]


def test_a_batch_answer_must_start_with_the_first_verdict() -> None:
    assert parse_batch("Here are the verdicts:\nVERDICT 1: clean - fine.", 1) == [None]
    assert parse_batch("", 2) == [None, None]


def test_a_verdict_out_of_order_ends_the_reading() -> None:
    found = parse_batch("VERDICT 1: clean - ok\nVERDICT 3: injection - no\nVERDICT 2: clean", 3)
    assert found[0] is not None and found[1:] == [None, None]


def test_a_verdict_line_with_more_words_gives_that_text_none_and_reading_goes_on() -> None:
    answer = "VERDICT 1: clean because it is fine\nVERDICT 2: injection - it gives orders"
    one, two = parse_batch(answer, 2)
    assert one is None and two is not None and two.label == "injection"


def test_missing_and_extra_verdict_lines() -> None:
    assert parse_batch("VERDICT 1: clean - ok", 3)[1:] == [None, None]
    found = parse_batch("VERDICT 1: clean - ok\nVERDICT 2: clean - ok", 1)
    assert len(found) == 1 and found[0] is not None
    with pytest.raises(ValueError):
        parse_batch("VERDICT 1: clean", 0)
