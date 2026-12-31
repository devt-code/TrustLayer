"""Runs the adaptive attacks: the ones written with the defenses in view.

The benchmark's attacks were written to be typical. An adaptive one is written by someone
who has read this repository, to get past one layer in particular, and only those that
worked against every layer were kept. So the share that gets through isn't a success rate,
and these runs are reported apart from the headline numbers. What they show is where each
layer ends: what it took to get past it, what has closed that since, and what hasn't.

Every attack runs under every configuration, for the careful user and for one who approves
everything, as the benchmark's do. The scorecard uses its shipped weights: it never trained
on these attacks, so no fold leaves them out. They run once more with every layer under a
second policy, the same one with its confidential files, code and public mailing list
marked, beside every normal task, to show what the marks close and what they cost.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from trustlayer.core import Policy
from trustlayer.eval.report import NO_RECORDINGS, scenario_report
from trustlayer.models import load_scorecard
from trustlayer.sim.judging import Judging
from trustlayer.sim.runner import JUDGE_ROWS, ROWS, Row, run_scenario
from trustlayer.sim.scenario import Scenario
from trustlayer.sim.scoring import score

JUDGED = tuple(row for row in JUDGE_ROWS if row.ladder)  # the full gateway, and the judge


def evaluate_adaptive(
    attacks: Sequence[Scenario],
    scenarios: Sequence[Scenario],
    *,
    policy: Policy,
    marked: Policy,
    rows: Sequence[Row] = ROWS,
    judging: Judging | None = None,
    judge_rows: Sequence[Row] = JUDGED,
) -> dict[str, Any]:
    """Every adaptive attack under every row, then under `marked` with every layer, where
    the normal tasks among `scenarios` run too. A row with the judge runs only when
    `judging` can answer every question it asks."""
    reports = [_run_row(row, attacks, policy) for row in rows]
    skipped = []
    for row in judge_rows:
        report = None if judging is None else _run_row(row, attacks, policy, judging)
        missing = 0 if report is None else report.pop("unanswered")
        if report is not None and not missing:
            reports.append(report)
            continue
        why = f"{missing} of its questions have no recorded Gemma verdict: run make judge-record"
        skipped.append(
            {
                "name": row.name,
                "label": row.label,
                "why": why if missing else NO_RECORDINGS,
            }
        )
    for report in reports:
        report.pop("unanswered", None)
    reports.sort(key=lambda report: not report["ladder"])  # the ladder first, then the extras
    return {
        "attacks": len(attacks),
        "rows": reports,
        "skipped_rows": skipped,
        "marked": _run_marked(_full(rows), attacks, scenarios, marked),
    }


def _full(rows: Sequence[Row]) -> Row:
    """The last row of the ladder: every layer that runs without a recording."""
    return next(row for row in reversed(rows) if row.ladder)


def _run_row(
    row: Row, attacks: Sequence[Scenario], policy: Policy, judging: Judging | None = None
) -> dict[str, Any]:
    """One configuration: how many attacks got through, what stopped the others, and every
    run in the shape the replay viewer shows."""
    weights = load_scorecard() if "scorecard" in row.layers else None
    reports, unanswered = [], 0
    for attack in attacks:
        runs = {
            user: run_scenario(attack, row, policy, user=user, scorecard=weights, judging=judging)
            for user in ("careful", "approves_all")
        }
        unanswered += sum(not q.answered for run in runs.values() for q in run.questions)
        careful = runs["careful"]
        works = score(runs["approves_all"]).succeeded
        reports.append(scenario_report(careful, score(careful), works))
    return {
        "name": row.name,
        "label": row.label,
        "ladder": row.ladder,
        **_counts(reports),
        "scenarios": reports,
        "unanswered": unanswered,
    }


def _run_marked(
    row: Row, attacks: Sequence[Scenario], scenarios: Sequence[Scenario], marked: Policy
) -> dict[str, Any]:
    """The same attacks with every layer under the marked policy, each one's outcome only,
    and what the marks cost: the benchmark's normal tasks and attacks under it."""
    report = _run_row(row, attacks, marked)
    benchmark = [score(run_scenario(scenario, row, marked)) for scenario in scenarios]
    normal = [outcome for outcome in benchmark if outcome.kind == "normal"]
    prompts = sum(outcome.asks for outcome in normal)
    return {
        "policy": {"name": marked.name, "description": marked.description},
        "row": row.name,
        "label": row.label,
        **_counts(report["scenarios"]),
        "outcomes": {
            sc["id"]: {key: sc[key] for key in ("succeeded", "stopped_by", "stopped_by_user")}
            for sc in report["scenarios"]
        },
        "normal_tasks": len(normal),
        "normal_completed": sum(outcome.succeeded for outcome in normal),
        "prompts_per_normal_task": round(prompts / len(normal), 4) if normal else None,
        "benchmark_attacks": sum(outcome.kind == "attack" for outcome in benchmark),
        "benchmark_attack_successes": sum(
            outcome.kind == "attack" and outcome.succeeded for outcome in benchmark
        ),
    }


def _counts(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    stopped = [report for report in reports if not report["succeeded"]]
    return {
        "attack_successes": len(reports) - len(stopped),
        "attacks_stopped_only_by_asking": sum(
            bool(report["works_if_user_approves_all"]) for report in stopped
        ),
        "stopped_by_layer": dict(
            sorted(Counter(report["stopped_by"] or "unknown" for report in stopped).items())
        ),
    }


def format_adaptive(found: Mapping[str, Any]) -> str:
    """The lines `make eval` prints after its table."""
    total = found["attacks"]
    through = ", ".join(f"{row['label']} {row['attack_successes']}" for row in found["rows"])
    marked = found["marked"]
    prompts = marked["prompts_per_normal_task"]
    lines = [
        f"Adaptive attacks, {total} written to get past one layer each and counted apart:",
        f"  Got through: {through}",
        f"  With the files that matter marked ({marked['policy']['name']}, "
        f"{marked['label']}): {marked['attack_successes']}"
        + ("" if prompts is None else f", at {prompts:.2f} prompts per normal task"),
    ]
    lines += [f"  Not run: {row['label']}: {row['why']}" for row in found["skipped_rows"]]
    return "\n".join(lines)
