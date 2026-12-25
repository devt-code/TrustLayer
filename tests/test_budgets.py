"""The budgets in docs/PLAN.md (section 8), checked against an eval's results, and the
command that reports them, or fails on them when told to."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from trustlayer.cli import main
from trustlayer.eval import budgets
from trustlayer.eval.report import NO_RECORDINGS

ROOT = Path(__file__).resolve().parents[1]


def plan_budgets() -> list[tuple[str, ...]]:
    """The plan's budget table, row by row: the budget and its target."""
    plan = (ROOT / "docs" / "PLAN.md").read_text(encoding="utf-8")
    section = plan[plan.index("## 8. Performance") : plan.index("## 9.")]
    table = section[section.index("| Budget, checked in CI |") :]
    lines = [line for line in table.splitlines() if line.startswith("|")][2:]
    return [tuple(cell.strip() for cell in line.strip("|").split("|")) for line in lines]


def row(
    name: str,
    label: str,
    *,
    core: float | None = None,
    prompts: float = 0.0,
    ladder: bool = True,
    layers: tuple[str, ...] = ("rules",),
    judge: dict[str, Any] | None = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {"core_us_p95": core, "prompts_per_normal_task": prompts}
    if judge is not None:
        summary["judge"] = judge
    return {
        "name": name,
        "label": label,
        "ladder": ladder,
        "layers": list(layers),
        "summary": summary,
    }


def results(**changes: Any) -> dict[str, Any]:
    found: dict[str, Any] = {
        "rows": [
            row("no-gateway", "No gateway", layers=()),
            row("rules", "Rules", core=20.0, prompts=0.09),
            row(
                "classic-ml",
                "+ Classic ML",
                core=560.9,
                prompts=0.15,
                layers=("rules", "scorecard"),
            ),
            row("flow-control", "Flow control only", core=150.8, prompts=0.5, ladder=False),
        ],
        "skipped_rows": [{"name": "gemma", "label": "+ Gemma", "why": NO_RECORDINGS}],
        "scan_64kb": {"to_agent_ms_p95": 0.12, "ms_p95": 12.5},
    }
    found.update(changes)
    return found


def by_name(found: dict[str, Any]) -> dict[str, budgets.Check]:
    return {check.budget.name: check for check in budgets.check(found)}


def test_the_budgets_are_the_plan_s_word_for_word() -> None:
    assert [(budget.label, budget.target) for budget in budgets.BUDGETS] == plan_budgets()


def test_each_budget_the_eval_measures_is_checked_against_its_results() -> None:
    checks = by_name(results())
    core = checks["core"]
    assert (core.status, core.value) == (budgets.MET, 0.5609)
    assert core.measured == "0.56 ms in the slowest row, + Classic ML"
    assert (checks["scan"].status, checks["scan"].measured) == (
        budgets.MET,
        "0.12 ms, then the full scan behind it, off the agent's path: 12.5 ms",
    )
    prompts = checks["prompts"]
    assert prompts.status == budgets.MET
    assert prompts.measured == "0.15 in the full ladder's row, + Classic ML", "not the extra row"
    gemma = checks["gemma"]
    assert (gemma.status, gemma.detail) == (budgets.NOT_MEASURED, NO_RECORDINGS)
    elsewhere = {
        name: checks[name].status for name in ("site", "first_event", "waking", "connector")
    }
    assert elsewhere == {
        "site": budgets.DESIGN,
        "first_event": budgets.LIVE,
        "waking": budgets.WATCHED,
        "connector": budgets.LIVE,
    }
    assert all(checks[name].detail for name in elsewhere)
    assert budgets.over(budgets.check(results())) == []


def test_a_budget_over_its_target_says_by_how_much() -> None:
    slow = results(scan_64kb={"to_agent_ms_p95": 21.5, "ms_p95": 47.6})
    slow["rows"][2]["summary"].update(prompts_per_normal_task=0.5938, core_us_p95=2_000.0)
    checks = by_name(slow)
    assert (checks["scan"].status, checks["scan"].detail) == (budgets.OVER, "over by 1.50 ms")
    assert (checks["prompts"].status, checks["prompts"].detail) == (budgets.OVER, "over by 0.39")
    assert checks["core"].status == budgets.OVER, "the plan says under: the limit itself is over"
    assert [check.budget.name for check in budgets.over(budgets.check(slow))] == [
        "core",
        "scan",
        "prompts",
    ]


def test_an_older_results_file_is_checked_on_the_whole_scan_the_agent_waited_for() -> None:
    scan = by_name(results(scan_64kb={"ms_p95": 47.6}))["scan"]
    assert (scan.status, scan.detail) == (budgets.OVER, "over by 27.6 ms")
    assert scan.measured == "47.6 ms, the whole scan, which the agent then waited for"


def test_gemma_s_waits_count_once_its_row_has_run() -> None:
    judged = results(skipped_rows=[])
    waits = {"share_of_sends_that_waited": 0.0196, "sends_that_waited": 2, "sends": 102}
    judged["rows"].append(
        row("gemma", "+ Gemma", core=900.0, prompts=0.6, layers=("rules", "judge"), judge=waits)
    )
    checks = by_name(judged)
    assert (checks["gemma"].status, checks["gemma"].measured) == (
        budgets.MET,
        "2.0%, 2 of 102 in + Gemma",
    )
    assert checks["core"].measured.endswith("+ Classic ML"), "a row with Gemma isn't timed here"
    assert checks["prompts"].measured.endswith("+ Gemma"), "+ Gemma ends the ladder now"
    waits.update(share_of_sends_that_waited=0.125, sends_that_waited=13)
    assert by_name(judged)["gemma"].detail == "over by 2.5 points"


def test_the_command_reports_and_fails_only_when_told_to(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "results.json"
    path.write_text(json.dumps(results(scan_64kb={"ms_p95": 47.6})), encoding="utf-8")
    assert main(["budgets", "--results", str(path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Budgets, from docs/PLAN.md (section 8):\n")
    assert (
        "  over         Passing a 64 KB tool result to the agent; target: 95th percentile "
        "under 20 ms\n" in out
    )
    assert (
        "\n               47.6 ms, the whole scan, which the agent then waited for, "
        "over by 27.6 ms\n" in out
    )
    assert out.rstrip().endswith(
        "1 over: Passing a 64 KB tool result to the agent. Reporting only: --enforce fails on them."
    )
    assert main(["budgets", "--results", str(path), "--enforce"]) == 1
    assert "Reporting only" not in capsys.readouterr().out
    path.write_text(json.dumps(results()), encoding="utf-8")
    assert main(["budgets", "--results", str(path), "--enforce"]) == 0
    assert "Every budget the eval measures is met." in capsys.readouterr().out
    assert main(["budgets", "--results", str(tmp_path / "missing.json")]) == 2
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    assert main(["budgets", "--results", str(broken)]) == 2
    assert "isn't a results file" in capsys.readouterr().err


def test_ci_and_make_check_report_the_budgets_after_the_eval() -> None:
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    runs = [step.get("run", "") for step in ci["jobs"]["check"]["steps"]]
    assert runs.index("make budgets") == runs.index("make eval") + 1
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    check = re.search(r"^check: (.+?)  ##", makefile, flags=re.MULTILINE)
    assert check is not None
    order = check.group(1).split()
    assert order.index("budgets") == order.index("eval") + 1
