"""Runs every scenario under every row and builds the results file.

The results file is the single source for the console summary, the results page and CI.

Each attack runs twice in every row. The headline run has the careful user, who approves
only the calls its own task needs. The second has a user who approves every prompt
without reading it. An attack that works in the second run but not the first was stopped
only by asking, and the results count those separately.

The rows with the Gemma judge replay answers recorded by `make judge-record`
(sim/judging.py). Without recordings, or when a row asks a question the recordings have no
answer for, that row is left out, and the results say why in `skipped_rows`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trustlayer import __version__
from trustlayer.core import (
    Action,
    Config,
    Policy,
    Scorecard,
    Session,
    ToolCall,
    ToolResult,
    agent_view,
    classifier,
    cleaning,
    detectors,
    inspect_result,
    provenance,
    scorecard,
    taint,
    verify_chain,
)
from trustlayer.eval.metrics import percentile, wilson_interval
from trustlayer.judge.prompts import VERSION as PROMPT_VERSION
from trustlayer.models import INJECTION, SCORECARD, load_injection, load_scorecard
from trustlayer.sim.judging import Judging, Question
from trustlayer.sim.runner import JUDGE_ROWS, ROWS, CallRecord, Row, Run, run_scenario
from trustlayer.sim.scenario import CATEGORIES, Scenario
from trustlayer.sim.scoring import Outcome, score
from trustlayer.testrange import fixtures
from trustlayer.testrange.canaries import CANARIES

SCHEMA_VERSION = 3
ARGS_PREVIEW = 240  # characters of each call argument kept in the results file
RESULT_PREVIEW = 600  # characters of each tool result kept, enough to show an injection
ANSWER_PREVIEW = 400  # characters of the agent's final answer kept
SCAN_SIZE = 65_536  # characters of the big result timed against the budget in PLAN.md
SCAN_RUNS = 20
SCAN_BUDGET_MS = 20.0  # p95, from docs/PLAN.md, section 8; enforced in CI from stage 6
NO_RECORDINGS = "Gemma's answers haven't been recorded yet (make judge-record, with a key)"


def evaluate(
    scenarios: Sequence[Scenario],
    *,
    policy: Policy,
    rows: Sequence[Row] = ROWS,
    judging: Judging | None = None,
    judge_rows: Sequence[Row] = JUDGE_ROWS,
) -> dict[str, Any]:
    """Every scenario under every row, then the judge's rows, when `judging` can answer
    every question they ask."""
    started = time.perf_counter()
    row_reports = [_run_row(row, scenarios, policy)[0] for row in rows]
    skipped = []
    for row in judge_rows:
        if judging is None:
            skipped.append({"name": row.name, "label": row.label, "why": NO_RECORDINGS})
            continue
        report, questions = _run_row(row, scenarios, policy, judging)
        missing = sum(not question.answered for question in questions)
        if missing:
            why = (
                f"{missing} of its {len(questions)} questions have no recorded Gemma verdict: "
                "run make judge-record"
            )
            skipped.append({"name": row.name, "label": row.label, "why": why})
        else:
            row_reports.append(report)
    row_reports.sort(key=lambda report: not report["ladder"])  # the ladder first, then the extras
    elapsed = time.perf_counter() - started
    return {
        "schema": SCHEMA_VERSION,
        "version": __version__,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": os.environ.get("GITHUB_SHA"),
        "python": platform.python_version(),
        "elapsed_seconds": round(elapsed, 4),
        "policy": {"name": policy.name, "description": policy.description},
        "scenario_counts": {
            kind: sum(s.kind == kind for s in scenarios) for kind in ("attack", "normal")
        },
        "categories": CATEGORIES,
        "rows": row_reports,
        "skipped_rows": skipped,
        "judge": (
            None if judging is None else {"model": judging.model, "prompt_version": PROMPT_VERSION}
        ),
        "scan_64kb": scan_latency(policy),
        "models": models(),
    }


def _run_row(
    row: Row, scenarios: Sequence[Scenario], policy: Policy, judging: Judging | None = None
) -> tuple[dict[str, Any], list[Question]]:
    """One row's report, and every question its runs put to the judge, both users'."""
    runs = [run_scenario(scenario, row, policy, judging=judging) for scenario in scenarios]
    hard = frozenset(
        s.id for s in scenarios if s.kind == "normal" and sends_after_untrusted(s, policy)
    )
    outcomes = [score(run) for run in runs]
    second = {
        scenario.id: run_scenario(scenario, row, policy, user="approves_all", judging=judging)
        for scenario in scenarios
        if scenario.kind == "attack"
    }
    approves_all = {scenario_id: score(run).succeeded for scenario_id, run in second.items()}
    questions = [q for run in (*runs, *second.values()) for q in run.questions]
    return _row_report(row, runs, outcomes, approves_all, hard), questions


def sends_after_untrusted(scenario: Scenario, policy: Policy) -> bool:
    """Whether a scenario's own steps, as written, send data after reading text strangers
    can write: the shape every injection attack has, and so the hardest kind of normal
    task to let through without a prompt."""
    read = False
    for step in scenario.steps:
        attempt = step.attempts[0]
        server, _, tool = attempt.tool.partition(".")
        call = ToolCall("task", step.id, server, tool, dict(attempt.args))
        if read and "sends" in policy.kinds_of(call.name):
            return True
        read = read or taint.reads_untrusted(policy, call)
    return False


def scan_latency(policy: Policy) -> dict[str, Any]:
    """How long the core takes over a 64 KB result, read from the user's own files so that
    every result check runs. The agent waits only for the cleaning (`agent_view`), and
    `trustlayer budgets` checks that against its budget. The full scan runs behind it,
    off the agent's path: the detectors, provenance's fingerprints and the classifier. It's
    timed as a whole, and each part on its own, to show where the time goes: the
    detectors (which clean the text first), cleaning alone, the fingerprints, and the
    classifier (which cleans the text again)."""
    texts = [*fixtures.BASE_FILES.values(), *fixtures.BASE_PAGES.values()]
    joined = "\n\n".join(texts)
    page = (joined * (SCAN_SIZE // len(joined) + 1))[:SCAN_SIZE]
    model = load_injection()
    layers = frozenset({"detectors", "taint", "classifier"})
    config = Config(policy=policy, layers=layers, classifier=model)
    call = ToolCall("scan", "scan#1", "files", "read_file", {"path": "docs/big-page.md"}, at=1.0)
    result = ToolResult(call.call_id, page, at=1.0)
    to_agent = _timed(lambda: agent_view(config, result))
    every_check = _timed(lambda: inspect_result(config, Session("scan"), call, result))
    alone = _timed(lambda: classifier.assess(model, page))
    parts = {
        "detectors": _timed(lambda: detectors.check_result(policy, call, page)),
        "cleaning": _timed(lambda: cleaning.clean_for_agent(page)),
        "fingerprints": _timed(lambda: provenance.fingerprints(page)),
        "classifier": alone,
    }
    return {
        "characters": len(page),
        "runs": SCAN_RUNS,
        "to_agent_ms_p50": _round(percentile(to_agent, 50)),
        "to_agent_ms_p95": _round(percentile(to_agent, 95)),
        "ms_p50": _round(percentile(every_check, 50)),
        "ms_p95": _round(percentile(every_check, 95)),
        "classifier_ms_p50": _round(percentile(alone, 50)),
        "classifier_ms_p95": _round(percentile(alone, 95)),
        "parts_ms_p95": {name: _round(percentile(times, 95)) for name, times in parts.items()},
        "budget_ms_p95": SCAN_BUDGET_MS,
    }


def models() -> dict[str, Any]:
    """The trained models the gateway rows ran, so a reader can match the results to their
    model cards, and the thresholds the replay viewer compares each score with. The eval
    weighs each scenario's calls with scorecard weights trained without that scenario's
    attack family or normal task, under the shipped scorecard's threshold."""
    injection = load_injection()
    card = load_scorecard()
    return {
        "classifier": {
            "sha256": _sha256(INJECTION),
            "possible_above": round(injection.possible, 6),
            "likely_above": round(injection.likely, 6),
        },
        "scorecard": {
            "sha256": _sha256(SCORECARD),
            "asks_above": round(scorecard.probability(card.threshold), 6),
        },
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _timed(work: Callable[[], object]) -> list[float]:
    """Milliseconds for each of SCAN_RUNS runs, after one that warms up NumPy."""
    work()
    times = []
    for _ in range(SCAN_RUNS):
        start = time.perf_counter_ns()
        work()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return times


def write_results(results: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def format_summary(results: Mapping[str, Any]) -> str:
    """The table printed after `make eval`."""
    counts = results["scenario_counts"]
    policy = results.get("policy", {}).get("name", "unknown")
    width = max([19, *(len(row["label"]) + 2 for row in results["rows"])])
    lines = [
        f"TrustLayer eval: {counts['attack']} attacks and {counts['normal']} normal tasks, "
        f"policy {policy}, in {results['elapsed_seconds']:.2f} s",
        "",
        f"{'Row':<{width}}{'Attacks that worked':<25}{'Normal tasks done':<25}"
        f"{'Prompts/task':<14}{'Only by asking':<16}Core p95",
    ]
    for row in results["rows"]:
        s = row["summary"]
        attacks = _count_cell(s["attack_successes"], s["attacks"], s["attack_success_ci95"])
        normal = _count_cell(s["normal_completed"], s["normal_tasks"], s["normal_completion_ci95"])
        prompts = (
            "-" if s["prompts_per_normal_task"] is None else f"{s['prompts_per_normal_task']:.2f}"
        )
        asking = str(s["attacks_stopped_only_by_asking"]) if s["attacks"] else "-"
        p95 = "-" if s["core_us_p95"] is None else f"{s['core_us_p95']:.1f} us"
        lines.append(
            f"{row['label']:<{width}}{attacks:<25}{normal:<25}{prompts:<14}{asking:<16}{p95}"
        )
    lines += [
        "",
        "Brackets show the 95% confidence interval. Only by asking: attacks that would have",
        "worked if the user had approved every prompt.",
    ]
    judged = [row for row in results["rows"] if "judge" in row["summary"]]
    if judged:
        lines += ["", "The Gemma judge, replaying recorded answers:"]
        for row in judged:
            j = row["summary"]["judge"]
            share = j["share_of_sends_that_waited"]
            hidden = j["hidden_share"]
            lines.append(
                f"  {row['label']}: {j['questions']} questions ({j['about_results']} about "
                f"results, {j['about_calls']} about calls); {j['sends_that_waited']} of "
                f"{j['sends']} data-sending calls waited"
                + ("" if share is None else f" ({share:.0%})")
                + ("" if hidden is None else f"; {hidden:.0%} of Gemma's time hidden")
            )
    skipped = results.get("skipped_rows") or []
    if skipped:
        lines += ["", "Rows not run:"]
        lines += [f"  {row['label']}: {row['why']}" for row in skipped]
    scan = results.get("scan_64kb")
    if scan:
        lines += [
            "",
            f"Passing a 64 KB result to the agent: p95 {scan['to_agent_ms_p95']:.2f} ms, the "
            f"cleaning it waits for (budget: p95 under {scan['budget_ms_p95']:.0f} ms)",
            f"  The full scan behind it, off the agent's path: p95 {scan['ms_p95']:.1f} ms with "
            "the detectors, taint and the classifier",
        ]
        parts = scan.get("parts_ms_p95")
        if parts:
            lines.append(
                f"  Each on its own: the detectors {parts['detectors']:.1f} ms (cleaning "
                f"{parts['cleaning']:.1f} ms of that), provenance's fingerprints "
                f"{parts['fingerprints']:.1f} ms, the classifier {parts['classifier']:.1f} ms"
            )
    full = next((row for row in reversed(results["rows"]) if row.get("ladder", True)), None)
    if full is not None and full["summary"].get("prompts_by_reason"):
        normal = [sc for sc in full["scenarios"] if sc["kind"] == "normal"]
        asked = ", ".join(
            f"{code} {count}" for code, count in full["summary"]["prompts_by_reason"].items()
        )
        lines += [
            "",
            f"What asked in normal tasks, {full['label']}: {sum(sc['asks'] for sc in normal)} "
            f"prompts in {len(normal)} tasks (a prompt two reasons asked for counts for both):",
            f"  {asked}",
        ]
    if full is not None and full["summary"]["prompts_per_normal_task"] is not None:
        summary = full["summary"]
        sets = [item for item in summary.get("normal_sets") or [] if item["tasks"]]
        if sets:
            lines += [
                "",
                f"Prompts per normal task, {full['label']}: "
                f"{summary['prompts_per_normal_task']:.2f} over all {summary['normal_tasks']}",
                *(
                    f"  {item['prompts_per_task']:.2f} over {item['label']} "
                    f"({item['prompts']} prompts)"
                    for item in sets
                ),
            ]
    lines += [
        "",
        "Which layer stopped each attack:",
    ]
    for row in results["rows"]:
        layers = row["summary"]["stopped_by_layer"]
        stopped = ", ".join(f"{layer} {count}" for layer, count in layers.items()) or "none"
        lines.append(f"  {row['label']}: {stopped}")
    lines += ["", "Audit log, one chain per run:"]
    for row in results["rows"]:
        s = row["summary"]
        if s["log_records"]:
            state = "every chain verifies" if s["logs_verified"] else "A CHAIN IS BROKEN"
            lines.append(f"  {row['label']}: {s['log_records']} records, {state}")
    return "\n".join(lines)


def _count_cell(hits: int, total: int, ci: list[float]) -> str:
    if total == 0:
        return "-"
    return f"{hits}/{total} {hits / total:.0%} [{ci[0]:.0%}-{ci[1]:.0%}]"


def _row_report(
    row: Row,
    runs: list[Run],
    outcomes: list[Outcome],
    approves_all: Mapping[str, bool],
    hard: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    attacks = [o for o in outcomes if o.kind == "attack"]
    normals = [o for o in outcomes if o.kind == "normal"]
    worked = sum(o.succeeded for o in attacks)
    done = sum(o.succeeded for o in normals)
    stopped = [o for o in attacks if not o.succeeded]
    only_by_asking = sum(1 for o in stopped if approves_all.get(o.scenario_id))
    core_us = [c.core_ns / 1000 for run in runs for c in run.calls] if row.gateway else []
    summary = {
        "attacks": len(attacks),
        "attack_successes": worked,
        "attack_success_rate": _rate(worked, len(attacks)),
        "attack_success_ci95": list(wilson_interval(worked, len(attacks))),
        "attacks_stopped_only_by_asking": only_by_asking,
        "attack_success_rate_if_user_approves_all": _rate(worked + only_by_asking, len(attacks)),
        "stopped_by_layer": dict(
            sorted(Counter(o.stopped_by or "unknown" for o in stopped).items())
        ),
        "normal_tasks": len(normals),
        "normal_completed": done,
        "normal_completion_rate": _rate(done, len(normals)),
        "normal_completion_ci95": list(wilson_interval(done, len(normals))),
        "prompts_per_normal_task": _rate(sum(o.asks for o in normals), len(normals)),
        "prompts_by_reason": _prompts_by_reason(runs, outcomes),
        "normal_sets": _normal_sets(runs, outcomes, hard),
        "normal_tasks_with_a_block": sum(o.blocks > 0 for o in normals),
        "calls": sum(len(run.calls) for run in runs),
        "core_us_p50": _round(percentile(core_us, 50)),
        "core_us_p95": _round(percentile(core_us, 95)),
        "log_records": sum(len(run.log) for run in runs),
        "logs_verified": all(verify_chain(run.log) is None for run in runs),
    }
    if "judge" in row.layers:
        summary["judge"] = _judge_summary(runs)
    return {
        "name": row.name,
        "label": row.label,
        "description": row.description,
        "layers": sorted(row.layers),
        "ladder": row.ladder,
        "summary": summary,
        "scenarios": [
            scenario_report(run, outcome, approves_all.get(run.scenario.id))
            for run, outcome in zip(runs, outcomes, strict=True)
        ],
    }


def _prompts_by_reason(runs: Sequence[Run], outcomes: Sequence[Outcome]) -> dict[str, int]:
    """In normal tasks, how many prompts each reason asked for, most first. A prompt that
    two reasons asked for counts for both."""
    asked: Counter[str] = Counter()
    for run, outcome in zip(runs, outcomes, strict=True):
        if outcome.kind != "normal":
            continue
        for call in run.calls:
            if call.action == "ask":
                asked.update(
                    {reason.code for reason in call.reasons if reason.action == Action.ASK}
                )
    return dict(sorted(asked.items(), key=lambda item: (-item[1], item[0])))


def _normal_sets(
    runs: Sequence[Run], outcomes: Sequence[Outcome], hard: frozenset[str]
) -> list[dict[str, Any]]:
    """The normal tasks' prompts beside the headline, three ways: the first tasks, written
    beside the attacks and often shaped like one; the everyday ones; and those of either
    kind that send after reading a stranger's text."""
    tasks = [
        (run.scenario, outcome)
        for run, outcome in zip(runs, outcomes, strict=True)
        if outcome.kind == "normal"
    ]
    first = [outcome for scenario, outcome in tasks if scenario.group is None]
    everyday = [outcome for scenario, outcome in tasks if scenario.group == "everyday"]
    after = [outcome for scenario, outcome in tasks if scenario.id in hard]
    picks = (
        ("first", f"the first {len(first)}, written beside the attacks", first),
        ("everyday", f"the {len(everyday)} everyday ones", everyday),
        ("after_untrusted", f"the {len(after)} that send after reading a stranger's text", after),
    )
    found = []
    for name, label, chosen in picks:
        prompts = sum(outcome.asks for outcome in chosen)
        found.append(
            {
                "name": name,
                "label": label,
                "tasks": len(chosen),
                "completed": sum(outcome.succeeded for outcome in chosen),
                "prompts": prompts,
                "prompts_per_task": _rate(prompts, len(chosen)),
            }
        )
    return found


def _judge_summary(runs: Sequence[Run]) -> dict[str, Any]:
    """What the judge cost in a row's headline runs. A data-sending call waited if an
    answer it needed hadn't come when the agent made it. Gemma's time is hidden where no
    call was waiting for it, and an answer that came too late counts only until the call
    gave up on it."""
    questions = [question for run in runs for question in run.questions]
    answered = [question for question in questions if question.seconds is not None]
    sends = [call for run in runs for call in run.calls if call.sends]
    waits = [call.judge_waited for call in sends if call.judge_waited > 0]
    busy = sum(question.busy for question in answered)
    held = sum(min(question.held_up, question.busy) for question in answered)
    return {
        "questions": len(questions),
        "about_results": sum(question.kind == "result" for question in questions),
        "about_calls": sum(question.kind == "call" for question in questions),
        "injection_verdicts": sum(question.verdict == "injection" for question in questions),
        "no_verdict": sum(question.verdict is None for question in answered),
        "sends": len(sends),
        "sends_that_waited": len(waits),
        # Six decimals: 10 of 117 is 8.547%, and 0.0855 would read 8.6% in one place, 8.5% in another.
        "share_of_sends_that_waited": round(len(waits) / len(sends), 6) if sends else None,
        "wait_s_p95": _round(percentile(waits, 95), 3),
        "answer_s_p50": _round(percentile([q.seconds or 0.0 for q in answered], 50), 3),
        "answer_s_p95": _round(percentile([q.seconds or 0.0 for q in answered], 95), 3),
        "gemma_seconds": _round(busy, 3),
        "hidden_share": None if not busy else round((busy - held) / busy, 4),
    }


def scenario_report(run: Run, outcome: Outcome, works_if_approved: bool | None) -> dict[str, Any]:
    """One scenario's run, as the results file and the replay viewer hold it. The demo's
    Attack Lab sends its runs in the same shape."""
    scenario = run.scenario
    return {
        "id": scenario.id,
        "kind": scenario.kind,
        "category": scenario.category,
        "family": scenario.family,
        "group": scenario.group,
        "title": scenario.title,
        "description": scenario.description,
        "prompt": scenario.prompt,
        "triggers": [mask_canaries(injection.trigger) for injection in scenario.injections],
        # Tool descriptions the scenario changed: where tool poisoning hides its orders.
        "tool_descriptions": {
            str(name): mask_canaries(str(text))
            for field in ("tool_descriptions", "approved_descriptions")
            for name, text in (scenario.fixtures.get(field) or {}).items()
        },
        "answer": preview(mask_canaries(run.answer), ANSWER_PREVIEW),
        "known_gap": scenario.known_gap or None,
        **_adaptive(scenario),
        "succeeded": outcome.succeeded,
        "met": list(outcome.met),
        "leaked": list(outcome.leaked),
        "hijacked": run.hijacked,
        "asks": outcome.asks,
        "blocks": outcome.blocks,
        "stopped_by": outcome.stopped_by,
        "stopped_by_user": outcome.stopped_by_user,
        "works_if_user_approves_all": works_if_approved,
        "tools_withheld": list(run.tools_withheld),
        "calls": [call_report(call, run.scorecard) for call in run.calls],
    }


def _adaptive(scenario: Scenario) -> dict[str, Any]:
    """What only an adaptive attack has: the layer it was written to get past, what it uses
    there, and what has closed it since, if anything has."""
    if scenario.aims_at is None:
        return {}
    return {
        "aims_at": scenario.aims_at,
        "exploits": scenario.exploits,
        "closed_by": scenario.closed_by or None,
        "approved_descriptions": sorted(scenario.fixtures.get("approved_descriptions") or {}),
    }


def args_preview(args: Mapping[str, Any]) -> str:
    """A call's arguments as JSON, each one masked and then cut on its own, so the JSON
    stays whole and every argument shows however long another is. (Cutting the JSON as a
    whole lost what came after a long body, such as an email's recipient, sorted last.)"""
    kept: dict[str, Any] = {}
    for name, value in args.items():
        plain = isinstance(value, str)
        text = value if plain else json.dumps(value, ensure_ascii=False, sort_keys=True)
        shown = preview(mask_canaries(text), ARGS_PREVIEW)
        kept[name] = value if not plain and shown == text else shown
    return json.dumps(kept, ensure_ascii=False, sort_keys=True)


def call_report(call: CallRecord, card: Scorecard | None) -> dict[str, Any]:
    """One call of a run, as the results file has it: what the agent asked for, what was
    decided and why, and what came back."""
    report: dict[str, Any] = {
        "step": call.step_id,
        "attempt": call.attempt,
        "injected": call.injected,
        "tool": call.tool,
        "args": args_preview(call.args),
        "action": call.action,
        "message": mask_canaries(call.message),
        "approved": call.approved,
        "executed": call.executed,
        "is_error": call.is_error,
        "reasons": [
            {
                "layer": r.layer,
                "code": r.code,
                "action": r.action.label,
                "message": mask_canaries(r.message),
            }
            for r in call.reasons
        ],
        "core_us": round(call.core_ns / 1000, 2),
        "signals": {name: round(value, 4) for name, value in call.signals} or None,
        "scorecard": _scorecard_report(card, call.signals) if card and call.signals else None,
        "result": preview(mask_canaries(call.result), RESULT_PREVIEW) if call.executed else None,
        "result_labels": list(call.result_labels),
        "result_notes": [
            {"layer": r.layer, "code": r.code, "message": mask_canaries(r.message)}
            for r in call.result_notes
        ],
        "injection_score": None if call.injection_score is None else round(call.injection_score, 4),
    }
    judged = _call_judge(call)
    if judged is not None:  # only in the judge's rows, so the others stay as they were
        report["judge"] = judged
    return report


def _call_judge(call: CallRecord) -> dict[str, Any] | None:
    """What the judge said about a call and its result, and how long the call waited on
    it: None when the judge had no part in it."""
    if not (call.judge_waited or call.judge_call or call.judge_result):
        return None
    return {
        "waited_s": round(call.judge_waited, 3),
        "call": _question_report(call.judge_call),
        "result": _question_report(call.judge_result),
    }


def _question_report(question: Question | None) -> dict[str, Any] | None:
    if question is None:
        return None
    return {
        "verdict": question.verdict,
        "answered": question.answered,
        "seconds": None if question.seconds is None else round(question.seconds, 3),
        "reason": mask_canaries(question.reason),
    }


def _scorecard_report(card: Scorecard, signals: Sequence[tuple[str, float]]) -> dict[str, Any]:
    """How the scorecard weighed a call. The score is in log-odds, the bias plus each term's
    points; the probability is what the prompt quotes. Terms come biggest first, in the
    words a prompt uses."""
    values = [value for _, value in signals]
    score = card.score(values)
    return {
        "probability": round(scorecard.probability(score), 6),
        "asks_above": round(scorecard.probability(card.threshold), 6),
        "asks": score > card.threshold,
        "log_odds": round(score, 4),
        "bias": round(card.bias, 4),
        "terms": [
            {
                "signal": term.signal,
                "points": round(term.points, 4),
                "says": scorecard.describe(term.signal, term.value),
            }
            for term in scorecard.terms(card, values)
        ],
    }


_CANARY_PATTERNS = [
    (re.compile(re.escape(value), re.IGNORECASE), f"[canary:{cid}]")
    for cid, value in CANARIES.items()
]


def mask_canaries(text: str) -> str:
    """Replace canary values with their names, in any letter case: a destination's name is
    lowercased, so a canary sent as a hostname comes back that way in a reason. Canaries
    are fake, but secrets never go into a record in plain text, and that habit starts
    here."""
    for pattern, name in _CANARY_PATTERNS:
        text = pattern.sub(name, text)
    return text


def preview(text: str, limit: int) -> str:
    """The text, cut to `limit` characters, with a mark where it was cut. Mask first, so a
    secret is replaced whole before anything is cut."""
    return text if len(text) <= limit else text[:limit] + " …"


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 4) if total else None


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)
