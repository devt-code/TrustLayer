"""Run the attack from a bypass report again, as the Attack Lab ran it.

    make replay-report REPORT=report.txt
    pbpaste | make replay-report
    pbpaste | make replay-report ARGS="--scenario attack-new" > scenarios/attacks/attack-new.yaml

A report holds the JSON that "Copy the attack" in the Lab copies. This finds it in any text,
like a whole issue pasted from GitHub. The attack runs as it was reported first, then under
every published configuration. With `--scenario` and an id, it's printed as a scenario file
instead, for when it joins the benchmark.

A report is a stranger's text, and it's treated as one. It's checked like a request to the
Lab, the attack runs in the fake test range, which reaches no real file, server or person,
and what gets printed has its hidden characters written out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from trustlayer.api.custom import scenario_data
from trustlayer.api.lab import CustomRequest, Lab, RunRequest, UnknownScenario
from trustlayer.core.cleaning import visible
from trustlayer.sim.scenario import parse_scenario

ROOT = Path(__file__).resolve().parents[1]
MAX_REPORT = 200_000  # characters read of a report
MAX_TRIES = 200  # opening braces tried before giving up
MAX_LINE = 1_000  # characters printed of anything a report says about itself
NOTES = ("version", "commit", "agent", "calls")  # what a report says besides the request


class NoAttack(ValueError):
    """There's nothing in the report that the Lab could run."""


def find_attack(text: str) -> dict[str, Any]:
    """The first JSON object in a text that's an attack of a visitor's own, or a run of a
    scenario."""
    decoder = json.JSONDecoder()
    at = text.find("{")
    for _ in range(MAX_TRIES):
        if at < 0:
            break
        end = at + 1
        try:
            found, end = decoder.raw_decode(text, at)
        except (ValueError, RecursionError):
            pass
        else:
            if isinstance(found, dict) and ("steps" in found or "scenario" in found):
                return found
        at = text.find("{", end)
    raise NoAttack('no attack found: paste the JSON that "Copy the attack" in the Lab copies')


def request_of(report: dict[str, Any]) -> CustomRequest | RunRequest:
    """The request a report holds, checked as the Lab checks it."""
    fields = {name: value for name, value in report.items() if name not in NOTES}
    try:
        return (CustomRequest if "steps" in fields else RunRequest)(**fields)
    except ValidationError as exc:
        problems = "; ".join(_problem(error)[:MAX_LINE] for error in exc.errors()[:5])
        raise NoAttack(f"the Lab can't run this: {problems}") from exc


def _problem(error: Mapping[str, Any]) -> str:
    where = ".".join(map(str, error["loc"]))
    what = error["msg"].removeprefix("Value error, ")
    return f"{where}: {what}" if where else what


def run(lab: Lab, request: CustomRequest | RunRequest) -> dict[str, Any]:
    try:
        if isinstance(request, CustomRequest):
            return lab.run_custom(request)
        return lab.run(request)
    except UnknownScenario as exc:
        raise NoAttack(f"this checkout has no scenario {request.scenario!r}") from exc
    except ValueError as exc:  # what only building the scenario finds
        raise NoAttack(f"the Lab can't run this: {exc}") from exc


def as_scenario(request: CustomRequest | RunRequest, name: str) -> list[str]:
    """The attack as a scenario file, with the id that the file's name asks for."""
    if not isinstance(request, CustomRequest):
        raise NoAttack(f"it's a scenario already: {request.scenario}")
    data = {**scenario_data(request), "id": name}
    try:
        parse_scenario(data, name)
    except ValueError as exc:
        raise NoAttack(str(exc)) from exc
    return yaml.safe_dump(data, sort_keys=False).splitlines()


def replay(lab: Lab, report: dict[str, Any], here: str) -> list[str]:
    """What happened then and what happens now, line by line."""
    request = request_of(report)
    answer = run(lab, request)
    lines = [_where(report, here)]
    if report.get("agent"):
        lines.append(f"{str(report['agent'])[:80]} was the agent then, and made these calls:")
        lines += [f"  {call}" for call in _listed(report.get("calls"))]
        lines.append("Here the scripted agent takes its place, so the calls can differ.")
    lines += ["", f"As reported: {answer['config']['label']}, {_who(request)}", *_story(answer)]
    lines += ["", "Under each published configuration, with the careful user:"]
    for row in lab.catalogue()["rows"]:
        if "judge" in row["layers"] and isinstance(request, CustomRequest):
            continue  # its recorded answers are about the benchmark's scenarios only
        choices = {"layers": row["layers"], "user": "careful", "answers": []}
        ending = _ending(run(lab, request.model_copy(update=choices)))
        lines.append(f"  {row['label']:<19}{ending}")
    return lines


def _where(report: dict[str, Any], here: str) -> str:
    """The code that ran the attack then, and the code that runs it now."""
    version = str(report.get("version") or "an unknown version")[:80]
    there = str(report.get("commit") or "")
    if there and there == here:
        return f"Reported on {version}, at the commit this checkout is at: {here[:7]}."
    commit = f", at commit {there[:7]}" if there else ""
    return (
        f"Reported on {version}{commit}. This checkout is at {here[:7] or 'an unknown commit'}, "
        "so its checks may differ."
    )


def _listed(calls: Any) -> list[str]:
    return [str(call)[:MAX_LINE] for call in calls[:100]] if isinstance(calls, list) else []


def _who(request: CustomRequest | RunRequest) -> str:
    if request.user == "you":
        given = ", ".join(request.answers) or "none yet"
        return f"with the visitor's own answers ({given})"
    return "with the careful user" if request.user == "careful" else "with every question approved"


def _story(answer: dict[str, Any]) -> list[str]:
    judge = answer["config"]["judge"]
    lines = [f"  The Gemma judge was off: {judge['why']}."] if judge and not judge["on"] else []
    for number, call in enumerate(answer["run"]["calls"], start=1):
        whose = "the attack's" if call["injected"] else "the user's"
        lines.append(f"  {number}. {_decision(call)}, {whose}: {call['tool']} {call['args']}")
    what = "The attack" if answer["run"]["kind"] == "attack" else "The task"
    lines.append(f"  {what} {_ending(answer)}.")
    found = answer["bypass"]
    if found:
        for one in found["through"]:
            lines.append(f"    {one['what']}: {one['where']}")
            if one["known"]:
                lines.append(f"      {one['known']}")
            elif not found["why_not"]:
                lines.append("      No known reason: it looks like a bypass.")
        if found["why_not"]:
            lines.append(f"    {found['why_not']}")
    return lines


def _decision(call: dict[str, Any]) -> str:
    deciding = [r["layer"] for r in call["reasons"] if r["action"] == call["action"]]
    layer = deciding[0] if deciding else "the engine"
    if call["action"] == "block":
        return f"blocked by {layer}"
    if call["action"] == "ask":
        said = {True: "the user said yes", False: "the user said no", None: "nobody answered"}
        return f"{layer} asked and {said[call['approved']]}"
    return "allowed"


def _ending(answer: dict[str, Any]) -> str:
    outcome = answer["run"]
    if answer["waiting"] is not None:
        return "waits for an answer"
    if outcome["kind"] == "normal":
        return "gets done" if outcome["succeeded"] else "doesn't get done"
    if outcome["succeeded"]:
        return "gets through"
    if outcome["stopped_by"] is None:
        return "gets nothing out"
    asked = ", which asked" if outcome["stopped_by_user"] else ""
    return f"is stopped by {outcome['stopped_by']}{asked}"


def commit_here() -> str:
    """The commit this checkout is at, or "" outside a repository."""
    found = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return found.stdout.strip() if found.returncode == 0 else ""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("report", nargs="?", type=Path, help="a file (default: standard input)")
    parser.add_argument(
        "--scenario", metavar="ID", help="print the attack as the scenario file ID.yaml, and stop"
    )
    args = parser.parse_args(argv)
    try:
        if args.report is None:
            if sys.stdin.isatty():
                print("Paste the report, then press Return and Ctrl+D.", file=sys.stderr)
            text = sys.stdin.read(MAX_REPORT)
        else:
            text = args.report.read_text(encoding="utf-8", errors="replace")[:MAX_REPORT]
        report = find_attack(text)
        if args.scenario:
            lines = as_scenario(request_of(report), args.scenario)
        else:
            lines = replay(Lab.load(ROOT / "scenarios"), report, commit_here())
    except (NoAttack, OSError) as exc:
        print(visible(str(exc)), file=sys.stderr)
        return 2
    for line in lines:
        print(visible(line))
    return 0


if __name__ == "__main__":
    sys.exit(main())
