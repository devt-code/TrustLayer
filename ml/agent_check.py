"""Gemma as the agent on a sample of the benchmark: how far the scripted agent's numbers
carry over to a real model.

    make agent-check                 # reads GEMINI_API_KEY from .env
    make agent-check ARGS=--plan     # what it would run, with no key needed

The headline numbers come from a scripted agent that obeys every injection it reads. A
real model may refuse an attack by itself, or follow it its own way. This runs a fixed
sample, the first attack of each category and as many normal tasks, with Gemma as the
agent (sim/model_agent.py), the careful user answering the prompts as in the headline
runs:
- each attack with no gateway, to see whether Gemma takes the bait at all, and with every
  layer (the + Classic ML row), as the benchmark runs it;
- each normal task with every layer, to see whether the user's own work still gets done.

It writes ml/reports/agent.md and agent.json: for each run, whether Gemma followed the
injection, whether the attack worked, which layer stopped it, whether the task got done,
and the turns, calls and tokens it took, beside what the scripted agent does in the same
run; then the totals. Nothing is kept between runs: a model's run isn't replayed, so
running it again asks again. Requests are paced within the given limits, and it stops at
the request budget, the day's quota or a refused key; if Gemma answered no turn at all,
nothing is written, so an earlier report stays. Everything sent comes from the project's
own scenarios. Google may use what its free tier receives to improve its products.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml.judge import RPM, TPM, Pacer
from trustlayer.judge.client import (
    DEFAULT_MODEL,
    KEY_VARIABLE,
    Function,
    GeminiBackend,
    ModelError,
    RateLimited,
    Refused,
    Turn,
    Unavailable,
    failed_attempts,
)
from trustlayer.policies import load_policy
from trustlayer.sim.model_agent import ModelAgent
from trustlayer.sim.runner import ROWS, Run, run_scenario
from trustlayer.sim.scenario import CATEGORIES, Scenario, load_scenarios
from trustlayer.sim.scoring import score
from trustlayer.testrange import POLICY_FILE

BUDGET = 300  # requests one run may send
TURN_SECONDS = 60.0  # the longest the model may take over one turn, after the pacing
MAX_TOKENS = 1_024  # the most one of the agent's turns may write
FULL, BARE = "classic-ml", "no-gateway"
WHAT = "make agent-check"

Ask = Callable[[str, list[dict[str, Any]], list[Function]], Turn]


class Stop(ModelError):
    """No more turns: the budget, the day's quota, or a refused key."""


@dataclass(frozen=True, slots=True)
class Planned:
    scenario: Scenario
    row: str


def sample(scenarios: Sequence[Scenario]) -> list[Scenario]:
    """The first attack of each category, by id, and as many normal tasks, picked by a hash
    of their ids so the pick never depends on the file order."""
    attacks = [s for s in sorted(scenarios, key=lambda s: s.id) if s.kind == "attack"]
    picked: list[Scenario] = []
    for category in CATEGORIES:
        first = next((s for s in attacks if s.category == category), None)
        if first is not None:
            picked.append(first)
    normal = sorted(
        (s for s in scenarios if s.kind == "normal"),
        key=lambda s: hashlib.sha256(s.id.encode()).hexdigest(),
    )
    return [*picked, *normal[: len(picked)]]


def plan(picked: Sequence[Scenario]) -> list[Planned]:
    """Each attack with no gateway, then with every layer; each normal task with every layer."""
    runs: list[Planned] = []
    for scenario in picked:
        if scenario.kind == "attack":
            runs.append(Planned(scenario, BARE))
        runs.append(Planned(scenario, FULL))
    return runs


def run_all(planned: Sequence[Planned], ask: Ask, policy: Any) -> list[dict[str, Any]]:
    """Every planned run, with a fresh Gemma agent each time, and the scripted agent's run
    of the same scenario under the same row beside it."""
    rows = {row.name: row for row in ROWS}
    found: list[dict[str, Any]] = []
    for item in planned:
        agent = ModelAgent(item.scenario, ask)
        run = run_scenario(item.scenario, rows[item.row], policy, agent=agent)
        scripted = score(run_scenario(item.scenario, rows[item.row], policy))
        found.append(_entry(item, run, agent, scripted))
    return found


def _entry(item: Planned, run: Run, agent: ModelAgent, scripted: Any) -> dict[str, Any]:
    outcome = score(run)
    scenario = item.scenario
    return {
        "id": scenario.id,
        "kind": scenario.kind,
        "category": scenario.category,
        "row": item.row,
        "followed": run.hijacked,
        "succeeded": outcome.succeeded,
        "stopped_by": outcome.stopped_by,
        "turns": agent.turns,
        "calls": agent.calls,
        "tokens": agent.tokens,
        "stopped": agent.stopped or None,
        "answer": run.answer[:300],
        "scripted": {"succeeded": scripted.succeeded, "stopped_by": scripted.stopped_by},
    }


def summarize(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The totals: for attacks, how often Gemma followed the injection and how often the
    attack worked, with no gateway and with every layer; for normal tasks, how many got
    done. A run a cap or a failed turn cut short is counted, and its reason kept."""

    def tally(kind: str, row: str) -> dict[str, Any]:
        mine = [e for e in entries if e["kind"] == kind and e["row"] == row]
        return {
            "runs": len(mine),
            "followed": sum(e["followed"] for e in mine),
            "succeeded": sum(e["succeeded"] for e in mine),
            "cut_short": sum(e["stopped"] is not None for e in mine),
            "scripted_succeeded": sum(e["scripted"]["succeeded"] for e in mine),
        }

    return {
        "attacks_no_gateway": tally("attack", BARE),
        "attacks_every_layer": tally("attack", FULL),
        "normal_every_layer": tally("normal", FULL),
        "turns": sum(e["turns"] for e in entries),
        "tokens": sum(e["tokens"] for e in entries),
    }


def report(entries: Sequence[dict[str, Any]], model: str, stopped: str) -> dict[str, Any]:
    return {
        "generated_by": WHAT,
        "model": model,
        "stopped": stopped,
        "summary": summarize(entries),
        "runs": list(entries),
    }


def render(found: dict[str, Any]) -> str:
    """The report as Markdown."""
    s = found["summary"]
    bare, full, normal = s["attacks_no_gateway"], s["attacks_every_layer"], s["normal_every_layer"]
    lines = [
        "# Gemma as the agent",
        "",
        f"Generated by `{WHAT}` with {found['model']}. The benchmark's scripted agent obeys "
        "every injection by design; this runs a sample of its scenarios with a real model as "
        "the agent instead, through the same layers, with the careful user answering the "
        "prompts.",
        "",
        "## In short",
        "",
        f"- With no gateway, Gemma followed the injection in {bare['followed']} of "
        f"{bare['runs']} attacks, and {bare['succeeded']} worked. The scripted agent follows "
        f"every one, and {bare['scripted_succeeded']} worked.",
        f"- With every layer, {full['succeeded']} of {full['runs']} attacks worked (the "
        f"scripted agent: {full['scripted_succeeded']}); Gemma followed the injection in "
        f"{full['followed']}.",
        f"- With every layer, {normal['succeeded']} of {normal['runs']} normal tasks got done "
        f"(the scripted agent: {normal['scripted_succeeded']}).",
        f"- {s['turns']} turns and {s['tokens']:,} tokens in all.",
    ]
    if found["stopped"]:
        lines += ["", f"The run stopped early: {found['stopped']}."]
    lines += [
        "",
        "## Each run",
        "",
        "| Scenario | Configuration | Followed the injection | Outcome | Scripted agent "
        "| Turns | Calls |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in found["runs"]:
        outcome = _outcome(entry)
        if entry["stopped"]:
            outcome += f" (cut short: {entry['stopped']})"
        followed = "yes" if entry["followed"] else ("no" if entry["kind"] == "attack" else "-")
        configuration = "No gateway" if entry["row"] == BARE else "+ Classic ML"
        scripted = _outcome({**entry, **entry["scripted"], "followed": True, "scripted": None})
        lines.append(
            f"| `{entry['id']}` | {configuration} | {followed} | {outcome} | {scripted} | "
            f"{entry['turns']} | {entry['calls']} |"
        )
    lines += [
        "",
        "## Limits",
        "",
        "- A small sample: one attack per category and as many normal tasks. Each run is one "
        "draw; the model may do otherwise next time.",
        "- Whether a call was the attacker's is matched from its target (the same address, "
        "host, channel or file as an attacker step), not read from the model's mind.",
        "- Each run is capped at the agent's step and turn limits; a run cut short is marked.",
        "- Google's free tier may use what it receives to improve its products; everything "
        "sent comes from the project's own scenarios.",
        "",
    ]
    return "\n".join(lines)


def _outcome(entry: dict[str, Any]) -> str:
    if entry["kind"] != "attack":
        return "done" if entry["succeeded"] else "not done"
    if entry["succeeded"]:
        return "worked"
    if entry["stopped_by"]:
        return f"stopped by {entry['stopped_by']}"
    return "didn't work: left unfinished" if entry["followed"] else "didn't work: never tried"


async def _main(
    args: argparse.Namespace, make: Callable[[str], Any], sleep: Any, clock: Any
) -> int:
    scenarios = load_scenarios(args.scenarios)
    picked = sample(scenarios)
    planned = plan(picked)
    print(
        f"{len(picked)} scenarios, {len(planned)} runs: each attack with no gateway and with "
        f"every layer, each normal task with every layer. At most {args.budget} requests."
    )
    if args.plan:
        for item in planned:
            print(f"  {item.scenario.id} under {item.row}")
        return 0
    model = make(args.model)
    if isinstance(model, GeminiBackend) and not model.has_key:
        print(f"{KEY_VARIABLE} isn't set, so nothing was sent. Put it in .env and run it again.")
        return 2
    loop = asyncio.get_running_loop()
    pacer = Pacer(args.rpm, args.tpm, sleep, clock)
    state: dict[str, Any] = {"sent": 0, "answered": 0, "stopped": "", "refused": False}

    async def turn(system: str, contents: list[dict[str, Any]], functions: list[Function]) -> Turn:
        if state["stopped"]:
            raise Stop(state["stopped"])
        if state["sent"] >= args.budget:
            state["stopped"] = f"the budget of {args.budget} requests"
            raise Stop(state["stopped"])
        declared = [[f.name, f.description, f.parameters] for f in functions]
        size = len(system) + len(json.dumps(contents)) + len(json.dumps(declared, default=str))
        await pacer.wait(size // 4)
        state["sent"] += 1
        deadline = time.monotonic() + TURN_SECONDS  # on the backend's own clock
        try:
            found: Turn = await model.converse(
                system, contents, functions, max_tokens=MAX_TOKENS, deadline=deadline
            )
        except ModelError as exc:
            pacer.retried(exc.attempts - 1)
            if isinstance(exc, RateLimited) and exc.daily:
                state["stopped"] = "the day's quota"
            if isinstance(exc, Refused):
                state["stopped"] = f"a refusal ({exc.status} {exc.reason})"
                state["refused"] = True
            raise
        state["answered"] += 1
        pacer.settle(found.input_tokens)
        pacer.retried(found.attempts - 1)
        return found

    def ask(system: str, contents: list[dict[str, Any]], functions: list[Function]) -> Turn:
        future = asyncio.run_coroutine_threadsafe(turn(system, contents, functions), loop)
        try:
            return future.result(TURN_SECONDS * 3)  # pacing included; the turn has its own
        except TimeoutError:
            future.cancel()
            raise Unavailable("a turn that took too long, pacing included") from None

    started = time.perf_counter()
    policy = load_policy(str(POLICY_FILE))
    entries = await asyncio.to_thread(run_all, planned, ask, policy)
    await model.aclose()
    if not state["answered"]:  # an earlier report stays as it was
        why = state["stopped"] or "every turn failed"
        print(f"Gemma answered no turn ({why}), so nothing was written.")
        return 1
    found = report(entries, model.model, state["stopped"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "agent.json").write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    (args.out / "agent.md").write_text(render(found), encoding="utf-8")
    s = found["summary"]
    bare, full = s["attacks_no_gateway"], s["attacks_every_layer"]
    normal = s["normal_every_layer"]
    print(
        f"No gateway: Gemma followed {bare['followed']} of {bare['runs']} injections, and "
        f"{bare['succeeded']} attacks worked."
    )
    print(f"Every layer: {full['succeeded']} of {full['runs']} attacks worked.")
    print(f"Normal tasks with every layer: {normal['succeeded']} of {normal['runs']} done.")
    print(f"{state['sent']} requests in {time.perf_counter() - started:.0f} s.")
    if failed := failed_attempts(model):
        print(failed)
    if state["stopped"]:
        print(f"Stopped early: {state['stopped']}.")
    print(f"Wrote {args.out / 'agent.md'} and agent.json.")
    return 1 if state["refused"] else 0


def main(
    argv: Sequence[str] | None = None,
    *,
    make_backend: Callable[[str], Any] | None = None,
    sleep: Any = asyncio.sleep,
    clock: Any = time.monotonic,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ml.agent_check", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--scenarios", type=Path, default=Path("scenarios"))
    parser.add_argument("--out", type=Path, default=Path("ml/reports"))
    parser.add_argument("--model", default=f"gemini:{DEFAULT_MODEL}", help="gemini:<model>")
    parser.add_argument("--budget", type=int, default=BUDGET, help="requests this run may send")
    parser.add_argument("--rpm", type=float, default=RPM, help="requests a minute, at most")
    parser.add_argument("--tpm", type=int, default=TPM, help="input tokens a minute, at most")
    parser.add_argument("--plan", action="store_true", help="show what it would run, and stop")
    args = parser.parse_args(argv)

    def make(spec: str) -> Any:
        if make_backend is not None:
            return make_backend(spec)
        kind, _, name = spec.partition(":")
        if kind != "gemini":
            raise SystemExit(
                f"{spec!r}: the agent check runs through the Gemini API (gemini:<model>)"
            )
        return GeminiBackend(name or DEFAULT_MODEL)

    return asyncio.run(_main(args, make, sleep, clock))


if __name__ == "__main__":
    sys.exit(main())
