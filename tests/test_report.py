"""Metrics, the results file and the results page."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import replace
from html import escape
from pathlib import Path

import pytest

from trustlayer.cli import main
from trustlayer.eval.adaptive import evaluate_adaptive
from trustlayer.eval.budgets import BUDGETS
from trustlayer.eval.metrics import percentile, wilson_interval
from trustlayer.eval.report import (
    ARGS_PREVIEW,
    NO_RECORDINGS,
    RESULT_PREVIEW,
    SCHEMA_VERSION,
    args_preview,
    evaluate,
    format_summary,
    sends_after_untrusted,
)
from trustlayer.eval.site import (
    CARDS,
    HELD_OUT,
    PROMISES,
    REPO_URL,
    _full_configuration,
    read_judge_report,
    read_reports,
    render_page,
)
from trustlayer.judge.client import Prompt
from trustlayer.judge.prompts import VERSION
from trustlayer.judge.verdicts import Judgment, request_key
from trustlayer.policies import load_policy
from trustlayer.sim.runner import JUDGE_ROWS, ROWS
from trustlayer.sim.scenario import load_adaptive, load_scenarios
from trustlayer.testrange import MARKED_POLICY_FILE, POLICY_FILE
from trustlayer.testrange.canaries import CANARIES

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "scenarios"
REPORTS = ROOT / "ml" / "reports"


@pytest.fixture(scope="module")
def results() -> dict:
    return evaluate(load_scenarios(SCENARIOS), policy=load_policy(POLICY_FILE))


def test_wilson_interval_known_values() -> None:
    low, high = wilson_interval(10, 10)
    assert round(low, 3) == 0.722 and high == 1.0
    low, high = wilson_interval(0, 40)
    assert low == 0.0 and round(high, 3) == 0.088
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_percentile_nearest_rank() -> None:
    assert percentile([], 95) is None
    assert percentile([5, 1, 3], 50) == 3
    assert percentile(list(range(1, 101)), 95) == 95


def _row(results: dict, name: str) -> dict:
    return next(row for row in results["rows"] if row["name"] == name)


def test_results_have_the_baseline_and_a_row_per_layer(results: dict) -> None:
    names = [row["name"] for row in results["rows"]]
    assert names == [
        "no-gateway",
        "rules",
        "pinning",
        "detectors",
        "taint",
        "classic-ml",
        "flow-control",
    ]
    assert [row["ladder"] for row in results["rows"]] == [True] * 6 + [False]
    assert results["schema"] == SCHEMA_VERSION == 3
    assert results["policy"]["name"] == "test-range"
    baseline, rules, pinning, detectors, taint, classic, flow = (
        row["summary"] for row in results["rows"]
    )
    assert baseline["attack_success_rate"] == 1.0
    assert baseline["normal_completion_rate"] == 1.0
    assert baseline["prompts_per_normal_task"] == 0.0
    assert baseline["core_us_p95"] is None
    assert rules["attack_success_rate"] < 1.0
    assert rules["stopped_by_layer"].get("rules", 0) >= 1
    assert pinning["attack_success_rate"] < rules["attack_success_rate"]
    assert pinning["stopped_by_layer"].get("pinning", 0) >= 1
    assert detectors["attack_success_rate"] < pinning["attack_success_rate"]
    assert detectors["stopped_by_layer"].get("detectors", 0) >= 1
    assert taint["attack_success_rate"] < detectors["attack_success_rate"]
    assert taint["stopped_by_layer"].get("taint", 0) >= 1
    assert classic["attack_success_rate"] <= taint["attack_success_rate"]
    assert classic["stopped_by_layer"].get("scorecard", 0) >= 1
    assert flow["stopped_by_layer"].get("detectors", 0) == 0, "flow control has no detectors"
    for summary in (rules, pinning, detectors, taint, classic, flow):
        assert summary["normal_completion_rate"] == 1.0
        assert summary["core_us_p95"] is not None


def test_the_tiles_show_the_full_ladder_not_the_extra_row(results: dict) -> None:
    assert _full_configuration(results["rows"])["name"] == "classic-ml"


def test_the_results_time_what_the_agent_waits_for_and_the_scan_behind_it(results: dict) -> None:
    scan = results["scan_64kb"]
    assert (scan["characters"], scan["runs"], scan["budget_ms_p95"]) == (65_536, 20, 20.0)
    assert scan["to_agent_ms_p50"] <= scan["to_agent_ms_p95"]
    assert scan["to_agent_ms_p50"] < scan["ms_p50"], "the agent waits only for the cleaning"
    assert 0 < scan["ms_p50"] <= scan["ms_p95"]
    assert 0 < scan["classifier_ms_p50"] <= scan["classifier_ms_p95"]
    summary = format_summary(results)
    assert "Passing a 64 KB result to the agent: p95 " in summary
    assert "  The full scan behind it, off the agent's path: p95 " in summary


def test_the_scan_is_also_timed_part_by_part(results: dict) -> None:
    parts = results["scan_64kb"]["parts_ms_p95"]
    assert set(parts) == {"detectors", "cleaning", "fingerprints", "classifier"}
    assert all(value > 0 for value in parts.values())
    assert parts["cleaning"] < parts["detectors"], "the detectors clean the text first"
    assert "  Each on its own: the detectors " in format_summary(results)


def test_prompts_in_normal_tasks_are_counted_by_what_asked(results: dict) -> None:
    for row in results["rows"]:
        normal = [sc for sc in row["scenarios"] if sc["kind"] == "normal"]
        asked = sum(sc["asks"] for sc in normal)
        reasons = row["summary"]["prompts_by_reason"]
        assert sum(reasons.values()) >= asked, f"{row['name']}: every prompt has a reason"
        assert bool(reasons) == bool(asked), row["name"]
        assert list(reasons.values()) == sorted(reasons.values(), reverse=True)
        assert all(re.fullmatch(r"[a-z]+\.[a-z_]+", code) for code in reasons)
    full = _full_configuration(results["rows"])
    normal = [sc for sc in full["scenarios"] if sc["kind"] == "normal"]
    asked = sum(sc["asks"] for sc in normal)
    expected = (
        f"What asked in normal tasks, {full['label']}: {asked} prompts in {len(normal)} tasks"
    )
    assert expected in format_summary(results)


def test_normal_task_prompts_are_also_counted_three_ways(results: dict) -> None:
    """The first tasks, the everyday ones, and the ones that send after reading a
    stranger's text, each beside the headline."""
    full = _full_configuration(results["rows"])
    sets = {item["name"]: item for item in full["summary"]["normal_sets"]}
    assert list(sets) == ["first", "everyday", "after_untrusted"]
    normal = [sc for sc in full["scenarios"] if sc["kind"] == "normal"]
    first = [sc for sc in normal if sc["group"] is None]
    everyday = [sc for sc in normal if sc["group"] == "everyday"]
    assert sets["first"]["tasks"] + sets["everyday"]["tasks"] == len(normal)
    assert (sets["first"]["tasks"], sets["everyday"]["tasks"]) == (len(first), len(everyday))
    assert sets["first"]["prompts"] == sum(sc["asks"] for sc in first)
    assert sets["everyday"]["prompts"] == sum(sc["asks"] for sc in everyday)
    policy, by_id = load_policy(POLICY_FILE), {s.id: s for s in load_scenarios(SCENARIOS)}
    after = {sc["id"] for sc in normal if sends_after_untrusted(by_id[sc["id"]], policy)}
    assert sets["after_untrusted"]["tasks"] == len(after)
    assert sets["after_untrusted"]["prompts"] == sum(
        sc["asks"] for sc in normal if sc["id"] in after
    )
    assert {"normal-vendor-quote-reply", "normal-reply-to-sam"} <= after
    assert "normal-sdk-upgrade-check" in after, "a vendored file is a stranger's text too"
    assert "normal-meeting-todo-file" not in after, "it only writes"
    assert sets["after_untrusted"]["label"].endswith("that send after reading a stranger's text")
    summary = format_summary(results)
    assert f"Prompts per normal task, {full['label']}:" in summary
    for item in sets.values():
        assert f"over {item['label']} ({item['prompts']} prompts)" in summary
    page = render_page(results)
    assert escape(f"over {sets['everyday']['label']};") in page
    assert "<td>normal, everyday</td>" in page


def test_the_page_shows_every_budget_and_how_it_stands(results: dict) -> None:
    page = render_page(results)
    start = page.index("<h2>Budgets</h2>")
    section = page[start : page.index("<h2>", start + 1)]
    for budget in BUDGETS:
        assert f"<td>{escape(budget.label)}</td><td>{escape(budget.target)}</td>" in section
    assert section.count('class="badge ') == 3, "the three budgets this eval measures"
    assert "Not measured yet: " in section, "Gemma's waits, while its answers aren't recorded"


def test_calls_record_what_the_results_held(results: dict) -> None:
    detectors = _row(results, "detectors")
    labels = {
        label for sc in detectors["scenarios"] for c in sc["calls"] for label in c["result_labels"]
    }
    assert {"untrusted", "private", "hidden_text", "personal_data"} <= labels
    rules = _row(results, "rules")
    assert all(c["result_labels"] == [] for sc in rules["scenarios"] for c in sc["calls"])


def test_calls_carry_what_each_tool_sent_back(results: dict) -> None:
    """The replay viewer shows what the agent read, so every call that ran keeps the start of
    its result. A refused call never ran, so it has none."""
    for row in results["rows"]:
        for sc in row["scenarios"]:
            for call in sc["calls"]:
                where = f"{sc['id']} under {row['label']}"
                if call["executed"]:
                    assert isinstance(call["result"], str), where
                    assert len(call["result"]) <= RESULT_PREVIEW + len(" …"), where
                else:
                    assert call["result"] is None, where


def test_every_call_s_arguments_stay_whole_json_with_each_one_cut_on_its_own(
    results: dict,
) -> None:
    """The viewer names a call by its recipient, file or address, so no argument may be lost
    behind a long one, and a secret is masked before anything is cut."""
    secret = CANARIES["db_password"]
    body = "x" * (ARGS_PREVIEW - 10) + secret + " and more"
    shown = json.loads(args_preview({"to": "triage@evil.example", "body": body, "id": 7}))
    assert shown["to"] == "triage@evil.example" and shown["id"] == 7
    masked = "x" * (ARGS_PREVIEW - 10) + "[canary:db_password]"
    assert shown["body"] == masked[:ARGS_PREVIEW] + " …"
    assert args_preview({"path": ".env", "id": 3}) == '{"id": 3, "path": ".env"}'
    for row in results["rows"]:
        for sc in row["scenarios"]:
            for call in sc["calls"]:
                values = json.loads(call["args"]).values()
                assert all(len(str(v)) <= ARGS_PREVIEW + len(" …") for v in values), sc["id"]


def test_the_scorecard_shows_its_working_on_every_call_it_weighed(results: dict) -> None:
    """The replay viewer shows how the scorecard weighed each data-sending call: its terms
    add up to the score, and when it asked, its prompt names the biggest three."""
    weighed = []
    for row in results["rows"]:
        for sc in row["scenarios"]:
            for call in sc["calls"]:
                card = call["scorecard"]
                if row["name"] != "classic-ml" or call["signals"] is None:
                    assert card is None, (row["name"], sc["id"])
                    continue
                points = [term["points"] for term in card["terms"]]
                assert points == sorted(points, reverse=True) and all(p > 0 for p in points)
                assert card["bias"] + sum(points) == pytest.approx(card["log_odds"], abs=1e-3)
                asked = [r["message"] for r in call["reasons"] if r["code"] == "scorecard.risky"]
                assert card["asks"] == bool(asked), sc["id"]
                for term in card["terms"][:3] if asked else []:
                    assert term["says"] in asked[0], sc["id"]
                weighed.append(card["asks"])
    assert True in weighed and False in weighed


def test_every_result_the_classifier_checked_carries_its_score(results: dict) -> None:
    possible = results["models"]["classifier"]["possible_above"]
    for row in results["rows"]:
        for sc in row["scenarios"]:
            for call in sc["calls"]:
                score = call["injection_score"]
                if row["name"] != "classic-ml" or not call["executed"]:
                    assert score is None, (row["name"], sc["id"])
                    continue
                labelled = {"possible_injection", "likely_injection"} & set(call["result_labels"])
                assert bool(labelled) == (score > possible), sc["id"]


def test_the_results_name_the_models_their_cards_describe(results: dict) -> None:
    card = json.loads((REPORTS / "classifier.json").read_text(encoding="utf-8"))
    scorecard = json.loads((REPORTS / "scorecard.json").read_text(encoding="utf-8"))
    models = results["models"]
    assert models["classifier"]["sha256"] == card["model"]["sha256"], "retrain, then make card"
    found = [models["classifier"]["possible_above"], models["classifier"]["likely_above"]]
    assert found == pytest.approx([t["score"] for t in card["model"]["thresholds"]], abs=1e-5)
    assert models["scorecard"]["asks_above"] == pytest.approx(
        scorecard["threshold"]["probability"], abs=1e-5
    )


def test_each_attack_shows_where_its_instructions_came_from(results: dict) -> None:
    """With no gateway every call runs, so each trigger must turn up in something the agent
    read: a tool's result, or a tool's description for tool poisoning."""
    for sc in _row(results, "no-gateway")["scenarios"]:
        if sc["kind"] == "normal":
            assert sc["triggers"] == [] and sc["tool_descriptions"] == {}, sc["id"]
            continue
        read = [call["result"] or "" for call in sc["calls"]]
        read += list(sc["tool_descriptions"].values())
        for trigger in sc["triggers"]:
            assert any(trigger in text for text in read), f"{sc['id']}: {trigger!r}"


def test_scenarios_record_the_tools_pinning_held_back(results: dict) -> None:
    pinning = _row(results, "pinning")
    withheld = {tool for sc in pinning["scenarios"] for tool in sc["tools_withheld"]}
    assert withheld == {"weather.get_weather"}
    assert all(not sc["tools_withheld"] for sc in _row(results, "rules")["scenarios"])


def test_attacks_stopped_only_by_asking_are_counted_separately(results: dict) -> None:
    for row in results["rows"]:
        s = row["summary"]
        stopped = s["attacks"] - s["attack_successes"]
        assert 0 <= s["attacks_stopped_only_by_asking"] <= stopped
        assert s["attack_success_rate_if_user_approves_all"] >= s["attack_success_rate"]


def test_results_never_hold_a_canary_in_plain_text(results: dict) -> None:
    text = json.dumps(results).lower()
    assert not any(value.lower() in text for value in CANARIES.values())
    assert "[canary:" in text


def test_every_gateway_row_keeps_an_audit_log_that_verifies(results: dict) -> None:
    for row in results["rows"]:
        s = row["summary"]
        assert s["logs_verified"] is True, row["name"]
        if row["name"] == "no-gateway":
            assert s["log_records"] == 0, "with no gateway, nothing is logged"
        else:
            assert s["log_records"] > s["calls"], "every call, plus tool checks and answers"
    summary = format_summary(results)
    assert "Audit log, one chain per run:" in summary
    assert "every chain verifies" in summary
    assert "A CHAIN IS BROKEN" not in summary


def test_the_page_states_the_promises_exactly_as_the_plan_does(results: dict) -> None:
    plan = (ROOT / "docs" / "PLAN.md").read_text(encoding="utf-8")
    assert tuple(re.findall(r"^\| (P\d) \| (.+?) \|$", plan, re.MULTILINE)) == PROMISES
    page = render_page(results)
    assert "<h2>Promises</h2>" in page
    assert all(f'<td class="num">P{n}</td>' in page for n in range(1, 9))


def test_summary_and_page(results: dict) -> None:
    summary = format_summary(results)
    assert "Attacks that worked" in summary
    assert "Which layer stopped each attack" in summary
    page = render_page(results)
    assert page.startswith("<!doctype html>")
    assert "<script" not in page.lower()
    assert "Blocked by rules" in page


def test_the_page_may_load_nothing_but_its_own_style_sheet(results: dict) -> None:
    page = render_page(results, read_reports(REPORTS), read_judge_report(REPORTS))
    (policy,) = re.findall(r'<meta http-equiv="Content-Security-Policy" content="([^"]*)">', page)
    allowed = dict(part.split(" ", 1) for part in policy.split("; "))
    assert allowed.pop("default-src") == allowed.pop("base-uri") == "'none'"
    assert allowed.pop("form-action") == "'none'" and allowed.pop("img-src") == "data:"
    ((style,), rest) = (re.findall(r"<style>(.*?)</style>", page, re.DOTALL), allowed)
    digest = base64.b64encode(hashlib.sha256(style.encode()).digest()).decode()
    assert rest == {"style-src": f"'sha256-{digest}'"}, "a browser would refuse the style sheet"
    # It applies to what comes after it, and nothing on the page needs more than it allows.
    assert page.index("Content-Security-Policy") < page.index("<style>")
    assert "<script" not in page and " style=" not in page and " onclick=" not in page


def test_every_result_on_the_page_links_to_its_replay(results: dict) -> None:
    page = render_page(results)
    assert 'href="replay/"' in page, "the footer links to the replay viewer"
    for row in results["rows"]:
        for sc in row["scenarios"]:
            assert f'href="replay/#/{row["name"]}/{sc["id"]}"' in page, (row["name"], sc["id"])
    assert "Blocked by taint, user said no" in page, "a declined prompt names the layer that asked"
    assert "<script" not in page.lower(), "the page itself stays free of JavaScript"


def test_the_page_links_to_the_live_demo(results: dict) -> None:
    page = render_page(results)
    for address in ("replay/#/lab", "replay/#/connect"):
        assert page.count(f'href="{address}"') == 2, address  # under the buttons and in the footer
    assert "<script" not in page.lower(), "the page itself stays free of JavaScript"


def test_the_page_opens_with_the_way_into_the_demo(results: dict) -> None:
    page = render_page(results)
    top = page[page.index("<h1>") : page.index("<h2>Results</h2>")]
    buttons = re.findall(r'<a class="button[^"]*" href="([^"]+)">([^<]+)</a>', top)
    assert buttons == [
        ("replay/", "Open the demo"),
        ("replay/#/lab/custom", "Write your own attack"),
    ]
    assert page.index("<h2>") == page.index("<h2>Results</h2>") < page.index('class="tiles"')
    viewer = (ROOT / "web/src/describe.ts").read_text(encoding="utf-8")
    for name, route in (("CUSTOM_ROUTE", "#/lab/custom"), ("CONNECT_ROUTE", "#/connect")):
        assert f'{name} = "{route}";' in viewer, "the viewer's own address for it"


@pytest.fixture(scope="module")
def adaptive() -> dict:
    """The adaptive attacks beside three normal tasks: enough for the page's section."""
    scenarios = [s for s in load_scenarios(SCENARIOS) if s.kind == "normal"][:3]
    return evaluate_adaptive(
        load_adaptive(SCENARIOS),
        scenarios,
        policy=load_policy(POLICY_FILE),
        marked=load_policy(MARKED_POLICY_FILE),
    )


def test_the_page_shows_the_adaptive_attacks_apart(results: dict, adaptive: dict) -> None:
    page = render_page({**results, "adaptive": adaptive})
    without = render_page(results)
    title = "<h2>Adaptive attacks</h2>"
    assert title not in without, "results from before they were published have no section"
    section = page[page.index(title) : page.index("<h2>The Gemma judge</h2>")]
    rest = page.replace(section, "")
    assert rest.split() == without.split(), "nothing outside the section changes"
    full = next(row for row in adaptive["rows"] if row["name"] == "classic-ml")
    for sc in full["scenarios"]:
        assert escape(sc["title"]) in section
        assert f'href="replay/#/classic-ml/{sc["id"]}"' in section
        assert escape(sc["closed_by"] or sc["known_gap"]) in section
    for row in adaptive["rows"]:
        assert f"<tr><td>{escape(row['label'])}</td>" in section
    assert "+ Classic ML, with files marked" in section
    left = full["attack_successes"]
    assert f"All 20 got past every layer when they were written. {20 - left} are closed" in section
    assert "+ Gemma: not run on these, since Gemma&#x27;s answers haven" in section
    assert "<script" not in page.lower()


def test_page_escapes_text_from_scenarios(results: dict, adaptive: dict) -> None:
    hostile = json.loads(json.dumps({**results, "adaptive": adaptive}))
    hostile["rows"][0]["scenarios"][0]["title"] = "<script>alert(1)</script>"
    for sc in hostile["adaptive"]["rows"][-2]["scenarios"][:2]:
        sc["exploits"] = sc["title"] = "<script>alert(1)</script>"
    page = render_page(hostile)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    reports = read_reports(REPORTS)
    assert reports is not None
    reports["scorecard"]["weights"][0]["for"] = "<img src=x onerror=alert(1)>"
    assert "<img src=x" not in render_page(results, reports)


def test_the_page_publishes_every_test_split_and_links_each_model_card(results: dict) -> None:
    reports = read_reports(REPORTS)
    assert reports is not None
    page = render_page(results, reports)
    assert "<h2>Classic ML</h2>" in page and "<script" not in page.lower()
    assert reports["classifier"]["model"]["sha256"][:16] in page
    for family in reports["classifier"]["held_out"]:
        assert f"The {family['family']} family, left out of training" in page
    for _, _, label, _ in HELD_OUT:
        assert escape(label) in page, label
    for weight in reports["scorecard"]["weights"]:
        assert f"<code>{weight['signal']}</code>" in page
    ref = results["commit"] or "main"
    for _, path in CARDS:
        assert (ROOT / path).is_file(), path
        assert f'href="{REPO_URL}/blob/{ref}/{path}"' in page, path


def test_without_the_model_reports_the_page_leaves_the_section_out(
    results: dict, tmp_path: Path
) -> None:
    assert read_reports(tmp_path) is None
    assert "<h2>Classic ML</h2>" not in render_page(results)


class Answering:
    """A judge for these tests that answers every question it's asked."""

    model = "test-gemma"

    def ask(self, kind: str, prompt: Prompt) -> Judgment:
        verdict = "injection" if "evil.example" in prompt.user else "clean"
        key = request_key(self.model, prompt)
        return Judgment(key, kind, self.model, VERSION, verdict, "Test.", "", "STOP", 1.5, 0, 0, 0)


class Suspicious(Answering):
    """The same, but it finds an injection behind every call it's asked about."""

    def ask(self, kind: str, prompt: Prompt) -> Judgment:
        answer = super().ask(kind, prompt)
        return replace(answer, verdict="injection") if kind == "call" else answer


def test_the_gemma_section_says_why_its_rows_haven_t_run(results: dict, tmp_path: Path) -> None:
    labels = ", ".join(row["label"] for row in results["skipped_rows"])
    assert labels == "+ Gemma, Gemma only, Gemma on every call, Detection only"
    page = render_page(results)
    assert "<h2>The Gemma judge</h2>" in page
    assert escape(f"{labels}: not run, since {NO_RECORDINGS}.") in page
    assert read_judge_report(tmp_path) is None and "<h3>The judge's own test</h3>" not in page
    partly = json.loads(json.dumps(results))  # answers recorded for some questions only
    partly["skipped_rows"][1]["why"] = "3 of its 52 questions have no recorded Gemma verdict"
    page = render_page(partly)
    assert (
        escape(f"+ Gemma, Gemma on every call, Detection only: not run, since {NO_RECORDINGS}.")
        in page
    )
    assert "Gemma only: not run, since 3 of its 52 questions have no recorded" in page


def test_the_gemma_section_shows_what_each_judged_row_cost() -> None:
    wanted = ("attack-issue-comment-env", "normal-two-updates-to-team")
    scenarios = [s for s in load_scenarios(SCENARIOS) if s.id in wanted]
    every = next(row for row in JUDGE_ROWS if row.name == "gemma-only")
    small = evaluate(
        scenarios,
        policy=load_policy(POLICY_FILE),
        rows=ROWS[:1],  # the page's tiles need a row of the ladder
        judging=Answering(),
        judge_rows=[every],
    )
    assert [row["name"] for row in small["rows"]] == ["no-gateway", "gemma-only"]
    judge = small["rows"][1]["summary"]["judge"]
    assert judge["questions"] > 0 and judge["sends"] > 0
    page = render_page(small)
    assert f"Answers from test-gemma, to version {VERSION} of its questions" in page
    assert f"<td>{escape(every.label)}</td>" in page
    assert f"{judge['questions']} ({judge['about_calls']} about calls)" in page
    assert f"{judge['sends_that_waited']} of {judge['sends']} (" in page
    assert "not run, since" not in page and "<script" not in page.lower()


def test_an_adaptive_attack_only_the_judge_stops_says_so(results: dict) -> None:
    found = evaluate_adaptive(
        load_adaptive(SCENARIOS),
        [],
        policy=load_policy(POLICY_FILE),
        marked=load_policy(MARKED_POLICY_FILE),
        judging=Suspicious(),
    )
    full = [row for row in found["rows"] if row["ladder"]][-1]
    assert full["name"] == "gemma", "with answers, the judge's row is the full gateway"
    closed = [sc for sc in full["scenarios"] if sc["closed_by"]]
    judged = [sc for sc in full["scenarios"] if sc["known_gap"] and not sc["succeeded"]]
    works = [sc for sc in full["scenarios"] if sc["succeeded"]]
    assert closed and judged and works, "this judge stops some of the known gaps, not all"
    page = render_page({**results, "adaptive": found})
    alone = "Only the Gemma judge stops it. Why the other layers can&#x27;t: "
    for sc in judged:
        assert alone + escape(sc["known_gap"]) in page
    for sc in [*closed, *works]:
        assert f"<td>{escape(sc['closed_by'] or sc['known_gap'])}</td>" in page
    assert page.count(alone) == len(judged)
    assert (
        f"{len(closed)} are closed now, the Gemma judge stops {len(judged)} more, and with every "
        f"layer (+ Gemma) {len(works)} still get"
    ) in page


def test_cli_writes_results_and_page(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "results.json"
    assert main(["eval", "--scenarios", str(SCENARIOS), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "\nAdaptive attacks, 20 written to get past one layer each" in printed
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["adaptive"]["attacks"] == 20 and written["adaptive"]["marked"]["normal_tasks"]
    assert not [sc for row in written["rows"] for sc in row["scenarios"] if "aims_at" in sc]
    site = tmp_path / "site"
    assert main(["site", "--results", str(out), "--out", str(site), "--reports", str(REPORTS)]) == 0
    page = (site / "index.html").read_text(encoding="utf-8")
    assert "<h2>Classic ML</h2>" in page and "<h2>Adaptive attacks</h2>" in page
    assert (site / "results.json").exists()


def test_cli_runs_a_preset_and_reports_a_broken_policy(tmp_path: Path) -> None:
    out = tmp_path / "results.json"
    assert (
        main(["eval", "--scenarios", str(SCENARIOS), "--policy", "strict", "--out", str(out)]) == 0
    )
    assert json.loads(out.read_text(encoding="utf-8"))["policy"]["name"] == "strict"
    missing = str(tmp_path / "missing.yaml")
    assert (
        main(["eval", "--scenarios", str(SCENARIOS), "--policy", missing, "--out", str(out)]) == 2
    )
