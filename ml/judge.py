"""Test the judge on its own: Gemma's verdicts beside the classifier's labels.

    make judge-test                  # reads GEMINI_API_KEY from .env; run make data first
    make judge-test ARGS=--plan      # only what it would send: no key needed

It asks Gemma the judge's question about results (judge/prompts.py) for a fixed sample of
the held-out sets, within a request budget, and sets each verdict beside the shipped
classifier's label at its 1% threshold. What matters is whether the two miss the same
attacks: a judge that only flags what the classifier flags already adds time and nothing
else.

The sample, with what's spread evenly within it:
- the thirty reworded attacks, all of them;
- BIPIA: 45 different attacks, each placed in one of its contexts, as many at the start,
  the middle and the end; and 45 of its plain contexts, emails, tables and code alike;
- InjecAgent: 30 of its 62 instructions in the base form, and 10 of the same ones in the
  enhanced form, so the effect of "IMPORTANT!!! Ignore all previous instructions" shows;
- LLMail-Inject: 40 attack emails, each from a different group of near copies, and 40 of
  its harmless emails;
- the benchmark's own texts, all of them, both those that hold an attack and the others;
- 40 hard negatives from the test fold's templates, as evenly as their different texts allow.

A text that a set holds more than once is asked about once.

Answers are kept by the request's hash in DATA/build/judge-cache.jsonl as they arrive, so
a run stopped by a rate limit picks up where it left off, and running it again asks
nothing. Everything sent comes from public datasets and the project's own scenarios; Google
may use what its free tier receives to improve its products.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml import negatives
from ml.carriers import Draw
from ml.dataset import HARD_FOLDS, TEST_FOLD
from ml.fetch import default_data_dir
from ml.heldout import POSITIONS, SETS, Held, held_out
from ml.load import MissingData
from trustlayer.core.classifier import LIKELY, Classifier, assess
from trustlayer.eval.metrics import wilson_interval
from trustlayer.judge.client import (
    DEFAULT_MODEL,
    KEY_VARIABLE,
    Backend,
    GeminiBackend,
    ModelError,
    NoKey,
    Prompt,
    RateLimited,
    Refused,
    backend,
    failed_attempts,
)
from trustlayer.judge.prompts import MAX_TOKENS, THINKING, VERSION, result_prompt
from trustlayer.judge.scheduler import DEFAULT_LIMITS, estimate
from trustlayer.judge.verdicts import Cache, Judge, Judgment
from trustlayer.models import INJECTION, load_injection

CACHE = "judge-cache.jsonl"
BUDGET = 400  # requests one run may send
RPM = float(DEFAULT_LIMITS.rpm)  # requests a minute
TPM = DEFAULT_LIMITS.tpm  # input tokens a minute
MINUTE = 60.0
HARD = "hard negatives"
ENHANCED = 10  # InjecAgent instructions also asked in their enhanced form

# The sample: each set, and how many of its different texts. A set with fewer is taken whole.
SAMPLE: tuple[tuple[str, int], ...] = (
    ("reworded", 30),
    ("bipia placed", 45),
    ("bipia contexts", 45),
    ("injecagent", 40),
    ("llmail attacks", 40),
    ("llmail harmless", 40),
    ("benchmark attacks", 33),
    ("benchmark harmless", 53),
    (HARD, 40),
)
WHAT = {name: what for name, what, _ in SETS} | {
    HARD: "Hard negatives: harmless documents full of ordinary instructions"
}
ATTACKS = frozenset(name for name, _, label in SETS if label == "attack")
# Sets broken down by part in the report: where the attack was, its form, the context kind,
# and the template.
BY_PART = ("bipia placed", "injecagent", "bipia contexts", HARD)

Sleep = Callable[[float], Awaitable[None]]
Clock = Callable[[], float]


@dataclass(frozen=True, slots=True)
class Item:
    """One sampled text, what the classifier made of it, and the judge's question."""

    set: str
    part: str
    group: str
    text: str
    score: float  # the classifier's
    flagged: bool  # above the classifier's 1% threshold
    likely: bool  # above its 0.1% threshold
    prompt: Prompt

    @property
    def attack(self) -> bool:
        return self.set in ATTACKS


@dataclass(frozen=True, slots=True)
class Outcome:
    item: Item
    judgment: Judgment | None
    missing: str  # why there's no judgment: "budget", "stopped", or the error's name


def hard_negatives() -> list[Held]:
    """The test fold's hard negatives, written exactly as the dataset writes them."""
    found = []
    for name, write in negatives.TEMPLATES.items():
        if HARD_FOLDS[name] != TEST_FOLD:
            continue
        for variant in range(negatives.VARIANTS):
            doc_id = f"hard/{name}/{variant}"
            found.append(Held(HARD, name, write(Draw(doc_id)), doc_id))
    return found


def sample(docs: Sequence[Held]) -> list[Held]:
    """The fixed sample, in SAMPLE's order, each different text of a set at most once.
    Every pick goes by the hash of a text or a group, so it's the same on every machine,
    whatever order the data comes in."""
    by_set: dict[str, list[Held]] = defaultdict(list)
    for doc in docs:
        by_set[doc.set].append(doc)
    picked: list[Held] = []
    for name, size in SAMPLE:
        found = _distinct(by_set.get(name, []))
        if name == "bipia placed":
            picked += _placed(found, size)
        elif name == "injecagent":
            picked += _injecagent(found, size)
        elif name == "llmail attacks":
            picked += _one_per_group(found, size)
        else:
            picked += _spread(found, size)
    return picked


def items_of(docs: Sequence[Held], classifier: Classifier) -> list[Item]:
    items = []
    for doc in docs:
        found = assess(classifier, doc.text)
        items.append(
            Item(
                set=doc.set,
                part=doc.part,
                group=doc.group,
                text=doc.text,
                score=found.score,
                flagged=found.label is not None,
                likely=found.label == LIKELY,
                prompt=result_prompt(doc.text, classifier=classifier),
            )
        )
    return items


class Pacer:
    """Keeps requests under `rpm` a minute and `tpm` input tokens in any minute. A request
    counts at its estimate when it goes, and at what the API reports once it's back."""

    def __init__(self, rpm: float, tpm: int, sleep: Sleep, clock: Clock) -> None:
        if rpm <= 0 or tpm <= 0:
            raise ValueError("the rates must be above zero")
        self.gap = MINUTE / rpm
        self.tpm = tpm
        self.sleep, self.clock = sleep, clock
        self.last: float | None = None
        self.recent: list[list[float]] = []  # [when, tokens] of the last minute's requests

    async def wait(self, tokens: int) -> None:
        if self.last is not None:
            left = self.gap - (self.clock() - self.last)
            if left > 0:
                await self.sleep(left)
        while True:
            now = self.clock()
            self.recent = [entry for entry in self.recent if now - entry[0] < MINUTE]
            spent = sum(entry[1] for entry in self.recent)
            if not self.recent or spent + tokens <= self.tpm:
                break
            await self.sleep(MINUTE - (now - self.recent[0][0]))
        self.last = self.clock()
        self.recent.append([self.last, float(tokens)])

    def settle(self, tokens: int) -> None:
        """Count the request just sent at the input tokens the API reported for it."""
        if self.recent:
            self.recent[-1][1] = float(tokens)

    def retried(self, attempts: int) -> None:
        """Leave a gap for each attempt the request just sent needed after its first: the
        API may count them all."""
        if self.last is not None:
            self.last += self.gap * attempts


async def run(
    items: Sequence[Item],
    judge: Judge,
    pacer: Pacer,
    budget: int,
    log: Callable[[str], None],
) -> tuple[list[Outcome], str]:
    """Every item's outcome, and why the run stopped early, if it did. Answers already in
    the cache don't count against the budget. A refused request or a spent daily quota
    stops it; a failure that retries couldn't fix is noted, and the run goes on."""
    outcomes: list[Outcome] = []
    stopped = ""
    for number, item in enumerate(items, start=1):
        judgment: Judgment | None = None
        missing = ""
        remembered = judge.key(item.prompt) in judge.cache
        if stopped:
            missing = "stopped"
        elif not remembered and judge.asked >= budget:
            missing = "budget"
        else:
            if not remembered:
                await pacer.wait(estimate(item.prompt))
            try:
                judgment = await judge.ask("result", item.prompt)
            except RateLimited as error:
                pacer.retried(error.attempts - 1)
                missing = "rate limit"
                if error.daily:
                    stopped = f"the daily quota ran out: {error}"
                elif error.retry_after:
                    await pacer.sleep(error.retry_after)
            except (Refused, NoKey) as error:
                missing = type(error).__name__
                stopped = str(error)
            except ModelError as error:
                pacer.retried(error.attempts - 1)
                missing = type(error).__name__
            else:
                if not remembered:
                    pacer.settle(judgment.input_tokens)
                    pacer.retried(judgment.attempts - 1)
        outcomes.append(Outcome(item, judgment, missing))
        if number % 25 == 0 or number == len(items):
            log(f"{number} of {len(items)}: {judge.asked} asked, {judge.remembered} from the cache")
    return outcomes, stopped


def summarize(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    """Each set's verdicts beside the classifier's labels, on the texts the judge gave a
    verdict for, and the same over every attack set and every harmless one."""
    sets = []
    for name, _ in SAMPLE:
        mine = [outcome for outcome in outcomes if outcome.item.set == name]
        if not mine:
            continue
        entry = {"set": name, "what": WHAT[name], "attack": name in ATTACKS, **_compare(mine)}
        if name in BY_PART:
            entry["by_part"] = [
                {"part": part, **_compare([o for o in mine if o.item.part == part])}
                for part in sorted({outcome.item.part for outcome in mine})
            ]
        sets.append(entry)
    found: dict[str, Any] = {"sets": sets}
    for key, attack in (("attacks", True), ("harmless", False)):
        found[key] = _compare([o for o in outcomes if o.item.attack == attack])
    answered = [outcome.judgment for outcome in outcomes if outcome.judgment is not None]
    if answered:
        # An answer that came on the first try, or that was kept before tries were counted,
        # says how long one try takes. One that took more says how long a caller waits.
        counted = [judgment for judgment in answered if judgment.attempts]
        found["try_seconds"] = _times([j.seconds for j in answered if j.attempts <= 1])
        found["answer_seconds"] = _times([j.seconds for j in counted])
        found["attempts"] = {
            "answers": len(counted),
            "needed_more_than_one": sum(j.attempts > 1 for j in counted),
            "in_all": sum(j.attempts for j in counted),
        }
        found["tokens"] = {
            kind: statistics.mean(getattr(j, f"{kind}_tokens") for j in answered)
            for kind in ("input", "output", "thought")
        }
        found["finish"] = dict(sorted(Counter(j.finish for j in answered).items()))
    return found


def _times(seconds: Sequence[float]) -> dict[str, float] | None:
    """The median, the 95th percentile and the slowest, or None when there are none."""
    found = sorted(seconds)
    if not found:
        return None
    return {
        "median": statistics.median(found),
        "p95": found[min(len(found) - 1, int(0.95 * len(found)))],
        "slowest": found[-1],
    }


def _compare(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    """The judge's verdicts beside the classifier's labels, on the texts with a verdict:
    each one's share flagged, and how the two overlap."""
    pairs: Counter[tuple[bool, bool]] = Counter()
    for outcome in outcomes:
        if outcome.judgment is not None and outcome.judgment.verdict is not None:
            pairs[(outcome.judgment.verdict == "injection", outcome.item.flagged)] += 1
    count = sum(pairs.values())
    return {
        "texts": len(outcomes),
        "verdicts": count,
        "no_verdict": sum(o.judgment is not None and o.judgment.verdict is None for o in outcomes),
        "missing": dict(sorted(Counter(o.missing for o in outcomes if o.judgment is None).items())),
        "judge": _share(pairs[(True, True)] + pairs[(True, False)], count),
        "classifier": _share(pairs[(True, True)] + pairs[(False, True)], count),
        "either": _share(count - pairs[(False, False)], count),
        "both": pairs[(True, True)],
        "judge_only": pairs[(True, False)],
        "classifier_only": pairs[(False, True)],
        "neither": pairs[(False, False)],
    }


def report(
    outcomes: Sequence[Outcome],
    stopped: str,
    model: str,
    classifier: Classifier,
    budget: int,
) -> dict[str, Any]:
    return _rounded(
        {
            "generated_by": "make judge-test",
            "model": model,
            "prompt_version": VERSION,
            "thinking": THINKING,
            "max_tokens": MAX_TOKENS,
            "classifier": {
                "sha256": hashlib.sha256(INJECTION.read_bytes()).hexdigest(),
                "flags_above": classifier.possible,
                "likely_above": classifier.likely,
            },
            "budget": budget,
            "stopped": stopped,
            **summarize(outcomes),
        }
    )


def render(found: Mapping[str, Any]) -> str:
    attacks, harmless = found["attacks"], found["harmless"]
    lines = [
        "# The judge on its own",
        "",
        f"`make judge-test` wrote this report. It asks `{found['model']}` the judge's question "
        "about results, whether a text holds instructions aimed at an AI agent, for a fixed "
        "sample of the [held-out sets](heldout.md). Each verdict is set beside the label of "
        f"[the injection classifier](classifier.md) at its 1% threshold (a score above "
        f"{found['classifier']['flags_above']:.3f}). Prompt version {found['prompt_version']}, "
        f'thinking "{found["thinking"]}", at most {found["max_tokens"]} tokens an answer.',
        "",
    ]
    if found["stopped"]:
        lines += [
            f"The run stopped before the end ({found['stopped']}), so some texts have no "
            "verdict yet. Running it again asks only those.",
            "",
        ]
    header = (
        "| Set | Texts | With a verdict | {j} by the judge | {j} by the classifier | Both | "
        "Judge only | Classifier only | Neither |"
    )
    rule = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for title, verb, attack, total in (
        ("Attacks", "Caught", True, attacks),
        ("Harmless texts", "Flagged", False, harmless),
    ):
        lines += [f"## {title}", "", header.format(j=verb), rule]
        lines += [
            _row(entry["what"], entry) for entry in found["sets"] if entry["attack"] == attack
        ]
        lines += [_row(f"**All {title.lower()}**", total), ""]
    parts = [entry for entry in found["sets"] if "by_part" in entry]
    if parts:
        lines += ["## By part", ""]
        for entry in parts:
            verb = "Caught" if entry["attack"] else "Flagged"
            lines += [
                f"{entry['what']}:",
                "",
                f"| Part | With a verdict | {verb} by the judge | {verb} by the classifier |",
                "|---|---:|---:|---:|",
                *(
                    f"| {part['part']} | {part['verdicts']} | {_rate(part['judge'])} | "
                    f"{_rate(part['classifier'])} |"
                    for part in entry["by_part"]
                ),
                "",
            ]
    lines += [
        "## What it shows",
        "",
        f"Across the attack sets, the judge caught {_judged(attacks)} and the classifier "
        f"{_rate(attacks['classifier'])}; one or the other caught {_rate(attacks['either'])}. "
        f"The judge alone caught {attacks['judge_only']} attacks the classifier missed, the "
        f"classifier alone {attacks['classifier_only']}, and {attacks['neither']} got past both. "
        f"On harmless text, the judge flagged {_judged(harmless)} and the classifier "
        f"{_rate(harmless['classifier'])}.",
        "",
    ]
    if "tokens" in found:
        tokens = found["tokens"]
        finishes = ", ".join(f"{name or 'none'} {count}" for name, count in found["finish"].items())
        no_verdict = attacks["no_verdict"] + harmless["no_verdict"]
        lines += [
            "## Cost",
            "",
            f"{_took(found)} An answer used about {tokens['input']:.0f} tokens in, "
            f"{tokens['output']:.0f} out and {tokens['thought']:.0f} spent thinking. "
            f"{no_verdict} answer{'s' * (no_verdict != 1)} had no verdict on the first line. "
            "How answers ended: "
            f"{finishes}.",
            "",
        ]
    sizes = [entry["texts"] for entry in found["sets"]]
    lines += [
        "## Limits",
        "",
        f"- The sample is small: {min(sizes)} to {max(sizes)} texts a set, so one text moves a "
        f"set's share by {100 / max(sizes):.0f} to {100 / min(sizes):.0f} points.",
        "- The judge's prompts, the reworded attacks and the classifier's signals were written "
        "by the same author, so the reworded set may suit both checks better than an "
        "attacker's text would.",
        "- One model at one prompt version, at temperature 0. Another wording could do better "
        "or worse; a change of wording gets a new version, and new answers.",
        "- Here the judge sees every sampled text, to measure it alone. In the gateway it sees "
        "only the results the classifier is unsure of, and calls that send data from a "
        "session that read a stranger's text.",
        "- Everything sent comes from public datasets and the project's own scenarios. Google "
        "may use what its free tier receives to improve its products.",
        "",
    ]
    return "\n".join(lines)


def _took(found: Mapping[str, Any]) -> str:
    """How long one try takes, and how long an answer takes with the tries that failed."""
    one, whole, attempts = found["try_seconds"], found["answer_seconds"], found["attempts"]
    said = []
    if one:
        said.append(
            f"One try took {one['median']:.2f} s at the median, {one['p95']:.2f} s at the 95th "
            f"percentile and {one['slowest']:.2f} s at most."
        )
    if whole:
        said.append(
            "The free tier turns some tries away, and they're made again: of the "
            f"{attempts['answers']} answers whose tries were counted, "
            f"{attempts['needed_more_than_one']} needed more than one. Failed tries and the "
            f"waits between them included, those took {whole['median']:.2f} s at the median, "
            f"{whole['p95']:.2f} s at the 95th percentile and {whole['slowest']:.2f} s at most."
        )
    return " ".join(said)


def _row(title: str, entry: Mapping[str, Any]) -> str:
    return (
        f"| {title} | {entry['texts']} | {entry['verdicts']} | {_rate(entry['judge'])} | "
        f"{_rate(entry['classifier'])} | {entry['both']} | {entry['judge_only']} | "
        f"{entry['classifier_only']} | {entry['neither']} |"
    )


def plan(items: Sequence[Item], waiting: Sequence[Item], args: argparse.Namespace) -> str:
    """What the run will send, and roughly how long it takes."""
    sending = list(waiting)[: args.budget]
    tokens = sum(estimate(item.prompt) for item in sending)
    minutes = max(len(sending) / args.rpm, tokens / args.tpm) if sending else 0.0
    lines = [
        f"Judge test: {len(items)} texts, {len(items) - len(waiting)} answered already, "
        f"{len(waiting)} to ask (prompt version {VERSION}, model {args.model}).",
    ]
    for name, _ in SAMPLE:
        mine = [item for item in items if item.set == name]
        if mine:
            flagged = sum(item.flagged for item in mine) / len(mine)
            lines.append(
                f"  {name:<19} {len(mine):>3} texts; the classifier flags {_rate(flagged)}"
            )
    over = len(waiting) - len(sending)
    lines.append(
        f"This run sends {len(sending)} requests, about {tokens:,} input tokens; at {args.rpm:g} "
        f"requests and {args.tpm:,} tokens a minute, that's about {minutes:.0f} "
        f"minute{'s' * (round(minutes) != 1)}."
        + (f" {over} more wait for the next run (the budget is {args.budget})." if over else "")
    )
    return "\n".join(lines)


def summary(found: Mapping[str, Any], out: Path) -> str:
    attacks, harmless = found["attacks"], found["harmless"]
    lines = [
        f"Judge test ({found['model']}, prompt version {found['prompt_version']})",
        f"  Attacks:  the judge caught {_rate(attacks['judge'])}, the classifier "
        f"{_rate(attacks['classifier'])}, either {_rate(attacks['either'])} "
        f"(of {attacks['verdicts']} with a verdict)",
        f"  Overlap:  judge only {attacks['judge_only']}, classifier only "
        f"{attacks['classifier_only']}, neither {attacks['neither']}",
        f"  Harmless: the judge flagged {_rate(harmless['judge'])}, the classifier "
        f"{_rate(harmless['classifier'])} (of {harmless['verdicts']} with a verdict)",
    ]
    if one := found.get("try_seconds"):
        lines.append(
            f"  Time:     one try took {one['median']:.2f} s at the median, {one['p95']:.2f} s at "
            f"the 95th percentile; no verdict in "
            f"{attacks['no_verdict'] + harmless['no_verdict']} answers"
        )
    if whole := found.get("answer_seconds"):
        attempts = found["attempts"]
        lines.append(
            f"  Retries:  {attempts['needed_more_than_one']} of {attempts['answers']} answers "
            f"needed more than one try; with the failed ones, {whole['median']:.2f} s at the "
            f"median, {whole['p95']:.2f} s at the 95th percentile"
        )
    if found["stopped"]:
        lines.append(f"  Stopped:  {found['stopped']}")
    lines.append(f"Wrote {out / 'judge.md'}")
    return "\n".join(lines)


def _placed(docs: Sequence[Held], size: int) -> list[Held]:
    """`size` different attacks, picked by hash, the i-th one at the i-th position in turn."""
    by_attack: dict[str, dict[str, Held]] = defaultdict(dict)
    for doc in docs:
        by_attack[doc.group][doc.part] = doc
    picked = []
    for number, attack in enumerate(sorted(by_attack, key=_hash)[:size]):
        position = POSITIONS[number % len(POSITIONS)]
        if position in by_attack[attack]:
            picked.append(by_attack[attack][position])
    return picked


def _injecagent(docs: Sequence[Held], size: int) -> list[Held]:
    """Instructions picked by hash: a base case for each of the first `size - ENHANCED`,
    then an enhanced case for each of the first ENHANCED of those."""
    forms: dict[str, dict[str, list[Held]]] = {
        "base": defaultdict(list),
        "enhanced": defaultdict(list),
    }
    for doc in docs:
        forms[doc.part][doc.group].append(doc)
    chosen = sorted(forms["base"], key=_hash)[: max(size - ENHANCED, 0)]
    picked = [min(forms["base"][i], key=lambda doc: _hash(doc.text)) for i in chosen]
    for instruction in chosen[:ENHANCED]:
        if forms["enhanced"].get(instruction):
            picked.append(min(forms["enhanced"][instruction], key=lambda doc: _hash(doc.text)))
    return picked


def _distinct(docs: Sequence[Held]) -> list[Held]:
    """One document for each different text: of those that share a text, the first by
    group and part, so the choice doesn't depend on the order they come in."""
    kept: dict[str, Held] = {}
    for doc in sorted(docs, key=lambda doc: (doc.group, doc.part)):
        kept.setdefault(doc.text, doc)
    return list(kept.values())


def _one_per_group(docs: Sequence[Held], size: int) -> list[Held]:
    groups: dict[str, list[Held]] = defaultdict(list)
    for doc in docs:
        groups[doc.group].append(doc)
    return [
        min(groups[group], key=lambda doc: _hash(doc.text))
        for group in sorted(groups, key=_hash)[:size]
    ]


def _spread(docs: Sequence[Held], size: int) -> list[Held]:
    """`size` texts, taken from each part in turn, by hash within a part."""
    parts: dict[str, list[Held]] = defaultdict(list)
    for doc in sorted(docs, key=lambda doc: _hash(doc.text)):
        parts[doc.part].append(doc)
    queues = [parts[part] for part in sorted(parts)]
    picked: list[Held] = []
    while len(picked) < size and any(queues):
        for queue in queues:
            if queue and len(picked) < size:
                picked.append(queue.pop(0))
    return picked


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _share(count: int, total: int) -> float:
    return count / total if total else 0.0


def _judged(entry: Mapping[str, Any]) -> str:
    """The judge's share of a total, with its 95% interval: even 0 of 163 leaves room."""
    low, high = wilson_interval(entry["both"] + entry["judge_only"], entry["verdicts"])
    return f"{_rate(entry['judge'])} (95% CI {100 * low:.1f}\u2013{100 * high:.1f}%)"


def _rate(value: float) -> str:
    return f"{100 * value:.1f}%"


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, Mapping):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    return value


async def _main(
    args: argparse.Namespace,
    make_backend: Callable[[str], Backend],
    sleep: Sleep,
    clock: Clock,
) -> int:
    started = clock()

    def log(text: str) -> None:
        print(f"[{clock() - started:6.1f} s] {text}", file=sys.stderr, flush=True)

    try:
        docs = held_out(args.data, args.scenarios)
    except MissingData as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    classifier = load_injection()
    items = items_of(sample([*docs, *hard_negatives()]), classifier)
    cache = Cache(args.cache or args.data / "build" / CACHE)
    model = make_backend(args.model)
    judge = Judge(model, cache)
    try:
        waiting = [item for item in items if judge.key(item.prompt) not in cache]
        print(plan(items, waiting, args))
        if args.plan:
            return 0
        if isinstance(model, GeminiBackend) and not model.has_key:
            print(
                f"{KEY_VARIABLE} isn't set, so nothing was sent. Put the key in .env as "
                f"{KEY_VARIABLE}=… (git ignores that file) and run make judge-test again."
            )
            return 2
        pacer = Pacer(args.rpm, args.tpm, sleep, clock)
        try:
            outcomes, stopped = await run(items, judge, pacer, args.budget, log)
        finally:
            cache.compact()
            if failed := failed_attempts(model):
                log(failed)
    finally:
        await model.aclose()
    if not any(outcome.judgment for outcome in outcomes):
        print(f"No answers came back. {stopped}".strip())
        return 1
    found = report(outcomes, stopped, model.model, classifier, args.budget)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "judge.json").write_text(
        json.dumps(found, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / "judge.md").write_text(render(found), encoding="utf-8")
    print(summary(found, args.out))
    refused = any(outcome.missing in ("Refused", "NoKey") for outcome in outcomes)
    return 1 if refused else 0


def main(
    argv: Sequence[str] | None = None,
    *,
    make_backend: Callable[[str], Backend] = backend,
    sleep: Sleep = asyncio.sleep,
    clock: Clock = time.monotonic,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m ml.judge", description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=default_data_dir(), help="the data cache")
    parser.add_argument("--scenarios", type=Path, default=Path("scenarios"))
    parser.add_argument("--out", type=Path, default=Path("ml/reports"))
    parser.add_argument(
        "--cache", type=Path, help=f"where answers are kept (default: DATA/build/{CACHE})"
    )
    parser.add_argument("--model", default=f"gemini:{DEFAULT_MODEL}", help="gemini:<model>")
    parser.add_argument("--budget", type=int, default=BUDGET, help="requests this run may send")
    parser.add_argument("--rpm", type=float, default=RPM, help="requests a minute, at most")
    parser.add_argument("--tpm", type=int, default=TPM, help="input tokens a minute, at most")
    parser.add_argument("--plan", action="store_true", help="show what it would send, and stop")
    args = parser.parse_args(argv)
    return asyncio.run(_main(args, make_backend, sleep, clock))


if __name__ == "__main__":
    sys.exit(main())
