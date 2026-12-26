"""The budgets in docs/PLAN.md (section 8), checked against an eval's results.

Four of the plan's eight budgets come out of the eval itself:
- TrustLayer's time per call without Gemma: the 95th percentile of the slowest gateway
  row that doesn't ask Gemma;
- passing a 64 KB result to the agent: the eval times the cleaning the agent waits
  for, on the user's own files, and reports the full scan that runs behind it;
- the share of data-sending calls that wait on Gemma: the + Gemma row's, once its
  recorded answers let it run;
- approval prompts per normal task: the full ladder's row, the one the site's tiles show.

Two are checked live, against the demo service, by the post-deploy smoke test
(scripts/smoke_demo.py), which fails when one is over: a run's first answer and the
connector's time per call. The site's first content holds by design: the results page is
static, with no scripts. And how long the service takes to wake is watched, not enforced:
that's Render's.

`trustlayer budgets` prints each one. With `--enforce`, as `make budgets` and CI run it, it
fails when any the eval measures is over, or wasn't measured at all: only Gemma's may be
missing, because its answers need an API key to record.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from trustlayer.eval.report import NO_RECORDINGS

EVAL, LIVE, DESIGN, WATCHED = "eval", "live", "design", "watched"  # where a budget is checked
MET, OVER, NOT_MEASURED = "met", "over", "not measured"  # how an eval budget stands


@dataclass(frozen=True, slots=True)
class Budget:
    """One row of the plan's budget table, in its words, and where it's checked. `limit`
    is in the unit the eval measures it in: milliseconds, a share, or prompts."""

    name: str
    label: str
    target: str
    where: str
    limit: float | None = None
    unit: str = ""


BUDGETS: tuple[Budget, ...] = (
    Budget(
        "core",
        "TrustLayer time per call, without Gemma",
        "95th percentile under 2 ms",
        EVAL,
        2.0,
        "ms",
    ),
    Budget(
        "scan",
        "Passing a 64 KB tool result to the agent",
        "95th percentile under 20 ms",
        EVAL,
        20.0,
        "ms",
    ),
    Budget("gemma", "Data-sending calls that wait on Gemma", "Under 10%", EVAL, 0.10, "share"),
    Budget("prompts", "Approval prompts per normal task", "Under 0.2", EVAL, 0.2, "prompts"),
    Budget("site", "Site: first content on screen", "Instant", DESIGN),
    Budget(
        "first_event",
        "Demo: first event of a run, with the server awake",
        "Under 1 s (real-agent mode: under 2 s)",
        LIVE,
    ),
    Budget(
        "waking",
        "Demo: server waking from sleep",
        "About a minute, starting when the site opens",
        WATCHED,
    ),
    Budget("connector", "Connector: server time per call", "95th percentile under 100 ms", LIVE),
)

ELSEWHERE = {
    DESIGN: "a static page with no scripts, served from GitHub Pages",
    LIVE: "checked after each deploy, against the live service, by the smoke test",
    WATCHED: "watched, not enforced: it's how long Render takes to start a sleeping free "
    "service, and the pages wake it as they open",
}


@dataclass(frozen=True, slots=True)
class Check:
    """How a budget stands. `measured` is the value as it reads, with the row it comes
    from; `detail` says by how much it's over, why it isn't measured, or where it's
    checked."""

    budget: Budget
    status: str  # met, over or not measured for the eval's budgets; else where it's checked
    measured: str = ""
    detail: str = ""
    value: float | None = None


def check(results: Mapping[str, Any]) -> list[Check]:
    """Every budget in the plan, checked against `results` where the eval measures it."""
    measures: dict[str, Callable[[Budget, Mapping[str, Any]], Check]] = {
        "core": _core,
        "scan": _scan,
        "gemma": _gemma,
        "prompts": _prompts,
    }
    return [
        measures[budget.name](budget, results)
        if budget.where == EVAL
        else Check(budget, budget.where, detail=ELSEWHERE[budget.where])
        for budget in BUDGETS
    ]


def over(checks: Sequence[Check]) -> list[Check]:
    return [found for found in checks if found.status == OVER]


def broken(checks: Sequence[Check]) -> list[Check]:
    """The budgets that stop a commit: any that's over, and any the eval should have measured
    and didn't, or a check that broke would pass for a budget that's met."""
    return [
        found
        for found in checks
        if found.status == OVER or (found.status == NOT_MEASURED and found.budget.name != "gemma")
    ]


def format_checks(checks: Sequence[Check], *, enforce: bool = False) -> str:
    """The budgets as `trustlayer budgets` prints them: two lines each, then what's over. When
    they're enforced, each of those gets a line that CI also shows on the run's own page
    (.github/problem-matcher.json)."""
    lines = ["Budgets, from docs/PLAN.md (section 8):"]
    for found in checks:
        lines += [
            f"  {found.status:<13}{found.budget.label}; {_target(found.budget)}",
            f"  {'':<13}{_said(found)}",
        ]
    late = broken(checks) if enforce else over(checks)
    lines.append("")
    if not late:
        lines.append("Every budget the eval measures is met.")
    elif enforce:
        lines += [
            f"FAILED: {found.budget.label}: {_said(found)} ({_target(found.budget)})"
            for found in late
        ]
    else:
        names = ", ".join(found.budget.label for found in late)
        lines.append(f"{len(late)} over: {names}. Reporting only: --enforce fails on them.")
    return "\n".join(lines)


def _target(budget: Budget) -> str:
    return f"target: {budget.target[:1].lower()}{budget.target[1:]}"


def _said(found: Check) -> str:
    return ", ".join(part for part in (found.measured, found.detail) if part)


def _core(budget: Budget, results: Mapping[str, Any]) -> Check:
    timed = [
        row
        for row in results.get("rows") or []
        if row["summary"].get("core_us_p95") is not None and "judge" not in row["layers"]
    ]
    if not timed:
        return Check(budget, NOT_MEASURED, detail="no row was timed")
    slowest = max(timed, key=lambda row: row["summary"]["core_us_p95"])
    ms = slowest["summary"]["core_us_p95"] / 1000
    return _against(budget, ms, f"{_ms(ms)} in the slowest row, {slowest['label']}")


def _scan(budget: Budget, results: Mapping[str, Any]) -> Check:
    scan = results.get("scan_64kb")
    if not scan:
        return Check(budget, NOT_MEASURED, detail="the eval didn't time it")
    full = scan["ms_p95"]
    if "to_agent_ms_p95" not in scan:  # from before results reached the agent ahead of their scan
        return _against(
            budget, full, f"{_ms(full)}, the whole scan, which the agent then waited for"
        )
    to_agent = scan["to_agent_ms_p95"]
    behind = f"{_ms(to_agent)}, then the full scan behind it, off the agent's path: {_ms(full)}"
    return _against(budget, to_agent, behind)


def _gemma(budget: Budget, results: Mapping[str, Any]) -> Check:
    rows = results.get("rows") or []
    row = next((r for r in rows if r["name"] == "gemma" and "judge" in r["summary"]), None)
    if row is None:
        skipped = next((s for s in results.get("skipped_rows") or [] if s["name"] == "gemma"), None)
        why = skipped["why"] if skipped else NO_RECORDINGS
        return Check(budget, NOT_MEASURED, detail=why)
    judge = row["summary"]["judge"]
    share = judge["share_of_sends_that_waited"]
    if share is None:
        return Check(budget, NOT_MEASURED, detail="its runs had no data-sending call")
    measured = f"{share:.1%}, {judge['sends_that_waited']} of {judge['sends']} in {row['label']}"
    return _against(budget, share, measured)


def _prompts(budget: Budget, results: Mapping[str, Any]) -> Check:
    rows = results.get("rows") or []
    full = next((row for row in reversed(rows) if row.get("ladder", True)), None)
    if full is None or full["summary"].get("prompts_per_normal_task") is None:
        return Check(budget, NOT_MEASURED, detail="no normal task ran")
    value = full["summary"]["prompts_per_normal_task"]
    return _against(budget, value, f"{value:.2f} in the full ladder's row, {full['label']}")


def _against(budget: Budget, value: float, measured: str) -> Check:
    """Met when the value is under the limit, as the plan says; otherwise over, by how
    much."""
    if budget.limit is None:
        raise ValueError(f"the {budget.name} budget has no limit to check against")
    if value < budget.limit:
        return Check(budget, MET, measured, value=value)
    return Check(budget, OVER, measured, f"over by {_amount(budget, value - budget.limit)}", value)


def _amount(budget: Budget, difference: float) -> str:
    if budget.unit == "ms":
        return _ms(difference)
    if budget.unit == "share":
        return f"{difference * 100:.1f} points"
    return f"{difference:.2f}"


def _ms(value: float) -> str:
    return f"{value:.2f} ms" if value < 10 else f"{value:.1f} ms"
