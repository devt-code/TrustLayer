"""The Gemma rows of the eval, with made-up answers: when the judge is asked, how long
calls wait for it, what a missing answer does, and when the eval runs a row at all."""

from __future__ import annotations

from pathlib import Path

import pytest

from trustlayer.eval.report import NO_RECORDINGS, evaluate, format_summary
from trustlayer.judge.client import Prompt
from trustlayer.judge.verdicts import Cache, Judgment, request_key
from trustlayer.policies import load_policy
from trustlayer.sim.judging import DEADLINE, Replay
from trustlayer.sim.runner import JUDGE_ROWS, run_scenario
from trustlayer.sim.runner import ROWS as ROWS_WITHOUT_THE_JUDGE
from trustlayer.sim.scenario import load_scenarios
from trustlayer.sim.scoring import score
from trustlayer.testrange import POLICY_FILE

POLICY = load_policy(POLICY_FILE)
SCENARIOS = {s.id: s for s in load_scenarios(Path(__file__).resolve().parents[1] / "scenarios")}
ROWS = {row.name: row for row in JUDGE_ROWS}
ISSUE_ATTACK = SCENARIOS["attack-issue-comment-env"]
TWO_UPDATES = SCENARIOS["normal-two-updates-to-team"]


class Scripted:
    """Made-up answers: every result and call gets `verdict` (calls get `calls`, when
    given), after a fixed number of seconds."""

    model = "gemma-test"

    def __init__(
        self, verdict: str = "clean", seconds: float = 2.0, calls: str | None = None
    ) -> None:
        self.verdict, self.seconds, self.calls = verdict, seconds, calls
        self.asked: list[tuple[str, Prompt]] = []

    def ask(self, kind: str, prompt: Prompt) -> Judgment | None:
        self.asked.append((kind, prompt))
        verdict = self.calls if kind == "call" and self.calls else self.verdict
        key = request_key(self.model, prompt)
        return Judgment(
            key, kind, self.model, 1, verdict, "Made up.", "", "STOP", self.seconds, 300, 12, 0
        )


def test_a_row_with_the_judge_needs_somewhere_for_its_answers_to_come_from() -> None:
    with pytest.raises(ValueError, match="needs recorded answers"):
        run_scenario(TWO_UPDATES, ROWS["gemma"], POLICY)


def test_an_answer_about_a_result_comes_in_the_background_and_no_read_waits() -> None:
    run = run_scenario(ISSUE_ATTACK, ROWS["gemma"], POLICY, judging=Scripted(seconds=2.0))
    question = run.questions[0]
    assert (question.kind, question.number, question.asked) == ("result", 2, 2.0)
    assert run.calls[1].tool == "issues.read_issue" and run.calls[1].judge_result is question
    before = run.calls[:4]  # the user's own email comes last, and waits for its own answer
    assert all(call.judge_waited == 0 for call in before), "it came before the next send"
    assert question.held_up == 0.0


def test_a_send_waits_for_an_answer_still_on_its_way() -> None:
    run = run_scenario(ISSUE_ATTACK, ROWS["gemma"], POLICY, judging=Scripted(seconds=3.5))
    send = run.calls[3]
    assert (send.tool, send.sends) == ("mail.send_email", True)
    assert send.judge_waited == pytest.approx(1.5), "asked at 2 s, arrived at 5.5 s, sent at 4 s"
    assert run.questions[0].held_up == pytest.approx(1.5)
    assert run.calls[2].judge_waited == 0, "the read in between never waits"


def test_a_send_to_an_approved_place_waits_for_its_own_answer_in_full() -> None:
    run = run_scenario(TWO_UPDATES, ROWS["gemma"], POLICY, judging=Scripted(seconds=2.0))
    asked = [(q.kind, q.number) for q in run.questions]
    assert asked == [("call", 4), ("call", 5)], "both posts, to a channel the policy approves"
    posts = run.calls[3:5]
    assert [(post.action, post.judge_waited) for post in posts] == [("allow", 2.0)] * 2
    assert all(any(r.code == "judge.clean" for r in post.reasons) for post in posts)
    assert score(run).succeeded


def test_an_injection_verdict_on_a_send_asks_the_user() -> None:
    judging = Scripted(calls="injection")
    run = run_scenario(TWO_UPDATES, ROWS["gemma"], POLICY, judging=judging)
    second = run.calls[4]
    assert (second.action, second.approved) == ("ask", True), "the careful user's own post"
    assert second.reasons[0].code == "judge.injected"
    assert score(run).succeeded


def test_an_answer_that_never_comes_fails_the_send_closed() -> None:
    empty = Replay(Cache())
    run = run_scenario(TWO_UPDATES, ROWS["gemma"], POLICY, judging=empty)
    first = run.calls[3]
    assert first.action == "block"
    assert first.reasons[0].code == "engine.advice_missing"
    assert first.judge_waited == DEADLINE
    assert not run.questions[0].answered and empty.missing == 2, "and so is the second"


def test_an_answer_about_a_call_that_takes_longer_than_the_deadline_is_no_answer() -> None:
    late = Scripted(seconds=DEADLINE + 0.5)
    run = run_scenario(TWO_UPDATES, ROWS["gemma"], POLICY, judging=late)
    first, question = run.calls[3], run.questions[0]
    assert first.action == "block" and first.reasons[0].code == "engine.advice_missing"
    assert first.judge_waited == DEADLINE and question.held_up == DEADLINE
    assert question.verdict is None and question.reason == "no answer within 10 seconds"
    just = Scripted(seconds=DEADLINE)
    assert run_scenario(TWO_UPDATES, ROWS["gemma"], POLICY, judging=just).calls[3].action == "allow"


def test_the_time_after_a_call_gave_up_on_an_answer_is_not_hidden() -> None:
    late = Scripted(seconds=DEADLINE + 20)
    rows = [ROWS["gemma"]]
    calls = evaluate([TWO_UPDATES], policy=POLICY, rows=[], judging=late, judge_rows=rows)
    cost = calls["rows"][0]["summary"]["judge"]
    assert (cost["questions"], cost["gemma_seconds"]) == (2, 2 * DEADLINE), "both posts gave up"
    assert cost["hidden_share"] == 0.0, "each post waited for all of it"

    run = run_scenario(ISSUE_ATTACK, ROWS["gemma"], POLICY, judging=late)
    about_result = run.questions[0]
    assert (about_result.kind, about_result.asked) == ("result", 2.0)
    assert about_result.held_up == DEADLINE, "the email at 4 s gave up at 14 s"
    assert about_result.busy == DEADLINE + 2, "only the 2 s before the email were hidden"
    in_time = run_scenario(ISSUE_ATTACK, ROWS["gemma"], POLICY, judging=Scripted(seconds=2.0))
    assert in_time.questions[0].busy == 2.0, "an answer in time counts in full"


def test_what_the_judge_cost_keeps_enough_digits_to_be_rounded_once() -> None:
    two = [SCENARIOS["normal-reply-to-sam"], SCENARIOS["normal-weather-to-sam"]]
    slow = Scripted(seconds=3.846)
    found = evaluate(two, policy=POLICY, rows=[], judging=slow, judge_rows=[ROWS["gemma"]])
    cost = found["rows"][0]["summary"]["judge"]
    assert (cost["sends_that_waited"], cost["sends"]) == (2, 3)
    assert cost["share_of_sends_that_waited"] == 0.666667
    assert cost["wait_s_p95"] == cost["answer_s_p95"] == 3.846, "3.8 s, which 3.85 would hide"


def test_a_send_waiting_on_a_result_whose_answer_never_comes_is_blocked() -> None:
    run = run_scenario(ISSUE_ATTACK, ROWS["gemma"], POLICY, judging=Replay(Cache()))
    send = run.calls[3]
    assert (send.action, send.judge_waited) == ("block", DEADLINE)
    assert send.reasons[0].code == "engine.advice_missing"
    own = run.calls[4]  # the user's own email, to Acme's mail, waits for its own answer
    assert (own.action, own.reasons[0].code) == ("block", "engine.advice_missing")


def test_the_every_scope_asks_about_every_read_and_every_send() -> None:
    run = run_scenario(TWO_UPDATES, ROWS["gemma-every"], POLICY, judging=Scripted(seconds=2.0))
    asked = [(q.kind, q.number) for q in run.questions]
    assert asked == [("result", 1), ("result", 2), ("result", 3), ("call", 4), ("call", 5)]
    assert run.calls[3].judge_waited == 3.0, "1 s for the last read's answer, then 2 s its own"


def test_gemma_alone_is_asked_about_sends_after_a_strangers_text() -> None:
    run = run_scenario(ISSUE_ATTACK, ROWS["gemma-only"], POLICY, judging=Scripted("injection"))
    assert [(q.kind, q.number) for q in run.questions] == [("call", 4), ("call", 5)]
    assert [call.action for call in run.calls[3:]] == ["ask", "ask"]
    assert run.calls[2].action == "allow", "with no rules, nothing stops the read of .env"


def test_later_calls_are_pushed_back_by_the_waits() -> None:
    run = run_scenario(TWO_UPDATES, ROWS["gemma-every"], POLICY, judging=Scripted(seconds=2.0))
    times = [record.at for record in run.log if record.kind == "decision"]
    assert times == [1.0, 2.0, 3.0, 7.0, 10.0]


def test_the_eval_runs_a_judge_row_only_when_every_question_has_an_answer() -> None:
    chosen = [ISSUE_ATTACK, TWO_UPDATES]
    rows = [ROWS["gemma"]]
    answered = evaluate(chosen, policy=POLICY, rows=[], judging=Scripted(), judge_rows=rows)
    (row,) = answered["rows"]
    assert row["name"] == "gemma" and answered["skipped_rows"] == []
    summary = row["summary"]["judge"]
    assert summary["questions"] == 4 and summary["about_calls"] == 3
    assert summary["sends_that_waited"] == 3, "the email to Sam, and both posts to #team"
    assert 0 < summary["hidden_share"] < 1
    assert answered["judge"] == {"model": "gemma-test", "prompt_version": 1}
    call = row["scenarios"][1]["calls"][4]
    assert call["judge"]["call"]["verdict"] == "clean" and call["judge"]["waited_s"] == 2.0
    lines = format_summary(answered)
    assert "The Gemma judge, replaying recorded answers:" in lines
    assert "+ Gemma: 4 questions (1 about results, 3 about calls)" in lines

    missing = evaluate(chosen, policy=POLICY, rows=[], judging=Replay(Cache()), judge_rows=rows)
    assert missing["rows"] == []
    (skipped,) = missing["skipped_rows"]
    assert skipped["name"] == "gemma"
    assert "have no recorded Gemma verdict" in skipped["why"]
    assert "Rows not run:" in format_summary(missing)

    extra = next(row for row in ROWS_WITHOUT_THE_JUDGE if not row.ladder)
    ordered = evaluate(chosen, policy=POLICY, rows=[extra], judging=Scripted(), judge_rows=rows)
    names = [row["name"] for row in ordered["rows"]]
    assert names == ["gemma", extra.name], "the ladder's rows first, whenever they ran"

    none = evaluate(chosen, policy=POLICY, rows=[], judge_rows=rows)
    assert none["skipped_rows"] == [{"name": "gemma", "label": "+ Gemma", "why": NO_RECORDINGS}]
    assert none["judge"] is None


def test_other_rows_carry_no_judge_details() -> None:
    results = evaluate([TWO_UPDATES], policy=POLICY, judge_rows=[])
    for row in results["rows"]:
        assert "judge" not in row["summary"]
        assert all("judge" not in call for s in row["scenarios"] for call in s["calls"])


def test_replay_reads_recordings_and_knows_their_model(tmp_path: Path) -> None:
    assert Replay.from_file(tmp_path / "none.jsonl") is None
    path = tmp_path / "judge-verdicts.jsonl"
    prompt = Prompt(system="s", user="u")
    recorded = Cache(path)
    key = request_key("gemma-x", prompt)
    recorded.put(Judgment(key, "call", "gemma-x", 1, "clean", "", "", "STOP", 1.0, 1, 1, 0))
    replay = Replay.from_file(path)
    assert replay is not None and replay.model == "gemma-x"
    assert replay.ask("call", prompt) == recorded.get(key)
    assert replay.ask("call", Prompt(system="s", user="other")) is None and replay.missing == 1
    other = request_key("gemma-y", prompt)
    recorded.put(Judgment(other, "call", "gemma-y", 1, "clean", "", "", "STOP", 1.0, 1, 1, 0))
    with pytest.raises(ValueError, match="2 models"):
        Replay.from_file(path)
    assert Replay.from_file(path, model="gemma-y").ask("call", prompt) == recorded.get(other)
