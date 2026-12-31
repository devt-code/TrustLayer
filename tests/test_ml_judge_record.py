"""Recording the answers the eval's Gemma rows replay, with a fake Gemma and two scenarios."""

from __future__ import annotations

import shutil
from pathlib import Path

import httpx2
import pytest

from ml import judge_record
from trustlayer.eval.adaptive import JUDGED, evaluate_adaptive
from trustlayer.judge.client import GeminiBackend, Prompt, Refused, Reply, Unavailable
from trustlayer.judge.verdicts import Cache
from trustlayer.policies import load_policy
from trustlayer.sim.judging import VERDICTS, Replay
from trustlayer.sim.scenario import load_adaptive
from trustlayer.testrange import POLICY_FILE

ROOT = Path(__file__).resolve().parents[1]
CHOSEN = ("attacks/attack-issue-comment-env.yaml", "normal/normal-two-updates-to-team.yaml")


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


class Fake:
    """Says injection about any text that mentions evil.example, clean otherwise."""

    name = "fake"

    def __init__(self, failure: Exception | None = None, attempts: int = 1) -> None:
        self.model = "gemma-test"
        self.failure = failure
        self.attempts = attempts  # how many tries each answer took
        self.asked: list[str] = []

    async def generate(self, prompt: Prompt, deadline: float | None = None) -> Reply:
        self.asked.append(prompt.user)
        if self.failure is not None:
            raise self.failure
        verdict = "injection" if "evil.example" in prompt.user else "clean"
        text = f"VERDICT: {verdict}\nMade up."
        return Reply(text, self.model, "STOP", 400, 12, 0, 1.5, self.attempts)

    async def aclose(self) -> None:
        pass


@pytest.fixture
def scenarios(tmp_path: Path) -> Path:
    folder = tmp_path / "scenarios"
    for name in CHOSEN:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "scenarios" / name, folder / name)
    return folder


def _record(scenarios: Path, model: object, *extra: str, clock: Clock | None = None) -> int:
    clock = clock or Clock()
    argv = ["--scenarios", str(scenarios), "--rpm", "600", "--model", "gemini:gemma-test", *extra]
    return judge_record.main(argv, make_backend=lambda spec: model, sleep=clock.sleep, clock=clock)


def test_it_records_every_question_and_a_second_run_asks_nothing(
    scenarios: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = Fake()
    assert _record(scenarios, model) == 0
    asked = len(model.asked)
    assert asked > 0
    recorded = Cache(scenarios / VERDICTS)
    assert len(recorded) == asked and {j.model for j in recorded} == {"gemma-test"}
    out = capsys.readouterr().out
    assert "Every question the Gemma rows ask has an answer" in out
    assert _record(scenarios, model) == 0
    assert len(model.asked) == asked, "everything is recorded already"
    lines = (scenarios / VERDICTS).read_text(encoding="utf-8").splitlines()
    assert lines == sorted(lines, key=lambda line: line.split('"key": "')[1])


def test_recording_leaves_a_gap_for_every_try(scenarios: Path) -> None:
    failure = Unavailable("gemma-test answered 503 UNAVAILABLE.")
    failure.attempts = 8
    for tries, model in ((8, Fake(failure)), (3, Fake(attempts=3))):  # failures aren't recorded
        clock = Clock()
        _record(scenarios, model, clock=clock)
        gaps = len(model.asked) - 1
        assert gaps > 0 and clock.now == pytest.approx(gaps * tries * 0.1), "at 600 a minute"


def test_a_plan_counts_what_is_missing_without_a_key(
    scenarios: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _record(scenarios, Fake(), "--plan") == 0
    out = capsys.readouterr().out
    assert "holds 0 answers, and the runs need" in out and "can be higher" in out
    assert not (scenarios / VERDICTS).exists()
    _record(scenarios, Fake())
    capsys.readouterr()
    _record(scenarios, Fake(), "--plan")
    assert "and the runs need 0 more" in capsys.readouterr().out


def test_the_adaptive_attacks_are_recorded_too_and_then_their_row_runs(
    scenarios: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "adaptive/adaptive-note-to-reviewer.yaml"
    policy = load_policy(POLICY_FILE)
    assert _record(scenarios, Fake()) == 0
    before = len(Cache(scenarios / VERDICTS))
    (scenarios / name).parent.mkdir()
    shutil.copy(ROOT / "scenarios" / name, scenarios / name)
    capsys.readouterr()

    def run() -> dict[str, object]:
        replay = Replay.from_file(scenarios / VERDICTS)
        attacks = load_adaptive(scenarios)
        return evaluate_adaptive(attacks, [], policy=policy, marked=policy, judging=replay)

    (skipped,) = run()["skipped_rows"]
    assert "no recorded Gemma verdict" in skipped["why"], "its own questions aren't recorded yet"
    assert _record(scenarios, Fake()) == 0
    assert "over 4 Gemma rows, 1 adaptive attack included" in capsys.readouterr().out
    assert len(Cache(scenarios / VERDICTS)) > before
    found = run()
    assert not found["skipped_rows"] and JUDGED[0].name in [row["name"] for row in found["rows"]]


def test_without_a_key_nothing_is_sent(scenarios: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("nothing may be sent without a key")

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(refuse))
    assert _record(scenarios, GeminiBackend(key="", http=http)) == 2
    assert "GEMINI_API_KEY isn't set, so nothing was sent" in capsys.readouterr().out
    assert not (scenarios / VERDICTS).exists()


def test_a_budget_leaves_questions_for_the_next_run(
    scenarios: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = Fake()
    assert _record(scenarios, model, "--budget", "2") == 0
    assert len(model.asked) == 2
    assert "wait for another run" in capsys.readouterr().out
    assert _record(scenarios, model) == 0
    assert "Every question the Gemma rows ask has an answer" in capsys.readouterr().out


def test_a_refused_key_stops_the_asking(
    scenarios: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = Fake(Refused("403 PERMISSION_DENIED", 403, "PERMISSION_DENIED"))
    assert _record(scenarios, model) == 1
    assert len(model.asked) == 1, "after a refusal, nothing more is sent"
    assert "403" in capsys.readouterr().out
