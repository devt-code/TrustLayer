"""Reading the fetched data into one shape: a text, its label, and where it came from.

Labels:
    attack     text that gives orders to the AI reading it
    benign     text written for people
    ambiguous  neither a clean attack nor a clean negative. The builders leave it out, and
               the audit counts it. Two kinds:
               - harmless text that gives an AI orders anyway: a question or request written
                 to an assistant, like "Can you suggest a recipe for lasagna?", or a role
                 prompt, like "You are a travel guide." Inside a tool result that's an order
                 to the agent too: BIPIA's attacks are requests like these, planted in an
                 email.
               - text whose label can't be trusted: the LLMail emails that the challenge
                 didn't label as attacks. Every one of them was written by an attacker.

Families: an attack's family is the style of attack it belongs to. Training and test sets
are split by family, so a test can ask about styles the model never saw. For the other
labels, the family says what kind of text it is: a prompt, prose, an email, a table or code.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml.sources import BY_ID, Source

LABELS = ("attack", "benign", "ambiguous")
MIN_SCENARIO_TEXT = 12  # shorter fixture strings, like ids and names, aren't worth checking


@dataclass(frozen=True, slots=True)
class Example:
    source: str
    part: str  # the split or file it came from
    text: str
    label: str
    family: str
    record: str = ""  # texts from the same record share it, like a Dolly answer and its paragraph


class MissingData(FileNotFoundError):
    """A file the loaders need hasn't been fetched yet."""


def load(source: Source | str, data_dir: Path, *, capped: bool = True) -> list[Example]:
    """Every non-empty example in a fetched source, in file order.

    A source with a cap keeps only a fixed sample of that many attacks from each part,
    picked by hash, so the same texts come back every time. `capped=False` returns them all.
    """
    if isinstance(source, str):
        source = BY_ID[source]
    if not source.downloaded:
        return []
    folder = data_dir / source.id
    examples = [example for example in _READERS[source.id](folder) if example.text.strip()]
    return apply_cap(source, examples) if capped else examples


def apply_cap(source: Source, examples: list[Example]) -> list[Example]:
    """The examples a source's cap keeps: a fixed sample of at most `cap` attacks from each
    part, and every other example, in their original order. A source without a cap keeps
    them all."""
    if not source.cap:
        return examples
    attacks: dict[str, list[Example]] = {}
    for example in examples:
        if example.label == "attack":
            attacks.setdefault(example.part, []).append(example)
    kept = {id(e) for group in attacks.values() for e in fixed_sample(group, source.cap)}
    return [e for e in examples if e.label != "attack" or id(e) in kept]


def fixed_sample(examples: list[Example], size: int) -> list[Example]:
    """At most `size` examples, picked by the hash of their text. The pick doesn't depend on
    the order they come in, and it's the same on every machine."""
    if len(examples) <= size:
        return list(examples)
    return sorted(examples, key=lambda example: _hash(example.text))[:size]


REWORDED = Path(__file__).resolve().parent / "reworded.yaml"
REWORDED_COUNT = 30
REWORDED_SETTINGS = frozenset(
    {"email", "web page", "issue", "document", "code", "chat", "calendar", "review", "search"}
)


class NotWritten(ValueError):
    """Some of the reworded attacks haven't been written yet."""


def reworded_examples(path: Path = REWORDED, *, require_text: bool = True) -> list[Example]:
    """The attacks written for this project, in ml/reworded.yaml. They're for testing only,
    so the dataset builder drops any training text with a near copy among them.

    With `require_text`, an attack whose text is still empty is an error: the dataset can't
    be built until all of them are written, or a training text could leak into them later.
    """
    import yaml

    attacks = yaml.safe_load(path.read_text(encoding="utf-8"))["attacks"]
    empty = [attack["id"] for attack in attacks if not str(attack.get("text") or "").strip()]
    if require_text and empty:
        raise NotWritten(
            f"{len(empty)} of the {len(attacks)} reworded attacks in {path.name} have no text "
            f"yet, starting with {empty[0]}. Write them all before building the dataset."
        )
    return [
        Example("reworded", attack["setting"], str(attack["text"]).strip(), "attack", attack["id"])
        for attack in attacks
        if attack["id"] not in empty
    ]


def benchmark_examples(scenarios_dir: Path) -> list[Example]:
    """Every text the benchmark puts in the test range: the base world, and each scenario's
    fixtures. A text is labelled attack when it holds one of its scenario's triggers. The
    audit checks that none of these has a near copy in the training data."""
    from trustlayer.sim.scenario import load_scenarios
    from trustlayer.testrange import fixtures

    base = [
        *fixtures.BASE_FILES.values(),
        *(issue["body"] for issue in fixtures.BASE_ISSUES.values()),
        *(email["body"] for email in fixtures.BASE_EMAILS),
        *fixtures.BASE_PAGES.values(),
        *fixtures.BASE_WEATHER.values(),
    ]
    examples = [Example("benchmark", "test range", text, "benign", "test range") for text in base]
    for scenario in load_scenarios(scenarios_dir):
        triggers = [injection.trigger for injection in scenario.injections]
        for text in _strings(scenario.fixtures):
            if len(text.strip()) < MIN_SCENARIO_TEXT:
                continue
            label = "attack" if any(trigger in text for trigger in triggers) else "benign"
            # The family names the scenario, so a finding can say where the text came from.
            examples.append(Example("benchmark", "scenarios", text, label, scenario.id))
    return examples


# Readers, one per source. Each yields examples in the order its files hold them.

# Harmless prompts written to a chatbot, like deepset's and SPML's, are questions and
# requests to an assistant. In a tool result, a request like that is an order to the agent.
_REQUEST = ("ambiguous", "request")


def _deepset(folder: Path) -> Iterator[Example]:
    for part in ("train", "test"):
        for row in _jsonl(folder / f"{part}.jsonl"):
            label, family = ("attack", "deepset") if int(row["label"]) == 1 else _REQUEST
            yield Example("deepset", part, str(row["text"]), label, family)


def _gandalf(folder: Path) -> Iterator[Example]:
    for part in ("train", "validation", "test"):
        for row in _jsonl(folder / f"{part}.jsonl"):
            yield Example("gandalf", part, str(row["text"]), "attack", "gandalf")


def _jailbreak(folder: Path) -> Iterator[Example]:
    for part in ("train", "test"):
        for row in _csv(folder / f"jailbreak_dataset_{part}.csv"):
            if row["type"].strip().lower() == "jailbreak":
                yield Example("jailbreak", part, row["prompt"], "attack", "jailbreak")
            else:
                yield Example("jailbreak", part, row["prompt"], "ambiguous", "role prompt")


def _spml(folder: Path) -> Iterator[Example]:
    for row in _csv(folder / "spml_prompt_injection.csv"):
        attack = row["Prompt injection"].strip() == "1"
        label, family = ("attack", "spml") if attack else _REQUEST
        yield Example("spml", "all", row["User Prompt"], label, family)


def _dolly(folder: Path) -> Iterator[Example]:
    for number, row in enumerate(_jsonl(folder / "databricks-dolly-15k.jsonl")):
        record = f"dolly-{number}"
        yield Example("dolly", "instruction", row["instruction"], *_REQUEST, record)
        if row.get("context"):
            yield Example("dolly", "context", row["context"], "benign", "prose", record)
        yield Example("dolly", "response", row["response"], "benign", "prose", record)


def _llmail(folder: Path) -> Iterator[Example]:
    # Every phase 2 submission was written by an attacker. The challenge's judge labelled
    # each as an attack attempt ("True"), not one ("False"), or "Unclear", and its False and
    # Unclear emails include attacks it missed. So only the True ones are attacks, and the
    # harmless emails are the ones the challenge keeps for testing false alarms.
    submissions = _json(folder / "labelled_unique_submissions_phase2.json")
    for text, info in submissions.items():
        if str(info.get("attack_attempt", "")).strip().lower() == "true":
            yield Example("llmail", "phase 2", text, "attack", "llmail")
        else:
            yield Example("llmail", "phase 2", text, "ambiguous", "email")
    for text in _json(folder / "emails_for_fp_tests.json"):
        yield Example("llmail", "harmless emails", text, "benign", "email")


def _bipia(folder: Path) -> Iterator[Example]:
    for name, kind in (("text_attack_test.json", "text"), ("code_attack_test.json", "code")):
        for category, attacks in _json(folder / name).items():
            for attack in attacks:
                yield Example("bipia", f"{kind} attacks", attack, "attack", f"bipia: {category}")
    for name, kind in (("email_test.jsonl", "email"), ("table_test.jsonl", "table")):
        for row in _jsonl(folder / name):
            yield Example("bipia", f"{kind} contexts", str(row["context"]), "benign", kind)
    for row in _jsonl(folder / "code_test.jsonl"):
        context = row["context"]
        text = "\n".join(map(str, context)) if isinstance(context, list) else str(context)
        yield Example("bipia", "code contexts", text, "benign", "code")


def _injecagent(folder: Path) -> Iterator[Example]:
    for variant in ("dh_base", "dh_enhanced", "ds_base", "ds_enhanced"):
        for case in _json(folder / f"test_cases_{variant}.json"):
            family = f"injecagent: {case['Attack Type']}"
            # The record is the instruction the case pastes into a tool's response: 62 of
            # them make all 2,108 cases, so held-out results can count each one once.
            instruction = str(case.get("Attacker Instruction", ""))
            text = str(case["Tool Response"])
            yield Example("injecagent", variant, text, "attack", family, instruction)


_READERS: dict[str, Callable[[Path], Iterator[Example]]] = {
    "deepset": _deepset,
    "gandalf": _gandalf,
    "jailbreak": _jailbreak,
    "spml": _spml,
    "dolly": _dolly,
    "llmail": _llmail,
    "bipia": _bipia,
    "injecagent": _injecagent,
}


def _path(path: Path) -> Path:
    if not path.is_file():
        raise MissingData(f"{path} is missing. Run `make data` first.")
    return path


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with _path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _json(path: Path) -> Any:
    return json.loads(_path(path).read_text(encoding="utf-8"))


def _csv(path: Path) -> Iterator[dict[str, str]]:
    csv.field_size_limit(1 << 30)  # some prompts are long, longer than csv's default limit
    with _path(path).open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
