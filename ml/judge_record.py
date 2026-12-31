"""Record Gemma's answer to every question the eval's Gemma rows ask.

    make judge-record                 # reads GEMINI_API_KEY from .env
    make judge-record ARGS=--plan     # what's missing, with no key needed

The eval never calls Gemma: it replays scenarios/judge-verdicts.jsonl (sim/judging.py).
This runs each Gemma row over every scenario, with both simulated users, exactly as the
eval does, then the adaptive attacks under the full gateway with the judge. It asks Gemma
each question the file has no answer for, and keeps the answer and how long it took. A
question can depend on an earlier answer, since a verdict that taints the session changes
what the agent's next call meets, so every run asks as it goes. Answers are written the
moment they arrive, so a run stopped by a rate limit picks up where it left off, and once
every question has an answer, running it again asks nothing.

Everything sent comes from the project's own scenarios. Google may use what its free tier
receives to improve its products.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from ml.judge import BUDGET, RPM, TPM, Pacer, estimate
from trustlayer.eval.adaptive import JUDGED
from trustlayer.judge.client import (
    DEFAULT_MODEL,
    KEY_VARIABLE,
    Backend,
    GeminiBackend,
    ModelError,
    NoKey,
    Prompt,
    RateLimited,
    Refused,
    backend,
    failed_attempts,
)
from trustlayer.judge.verdicts import Cache, Judge, Judgment
from trustlayer.models import load_scorecard
from trustlayer.policies import load_policy
from trustlayer.sim.judging import VERDICTS, Judging, Replay
from trustlayer.sim.runner import JUDGE_ROWS, USERS, run_scenario
from trustlayer.sim.scenario import Scenario, load_adaptive, load_scenarios
from trustlayer.testrange import POLICY_FILE

Sleep = Callable[[float], Awaitable[None]]
Clock = Callable[[], float]


class Live:
    """Answers from the recordings, and from Gemma for whatever they lack, within a budget
    of requests. A refused request or a spent daily quota stops the asking; the run goes
    on with no answer, which only means another recording run is needed."""

    def __init__(
        self, judge: Judge, pacer: Pacer, loop: asyncio.AbstractEventLoop, budget: int
    ) -> None:
        self.judge = judge
        self.pacer = pacer
        self.loop = loop
        self.budget = budget
        self.model = judge.backend.model
        self.stopped = ""  # why asking stopped, if it did
        self.refused = False
        self.failed = 0  # requests that got no answer through every retry
        self.waiting = 0  # questions left for another run: the budget, or a stop

    def ask(self, kind: str, prompt: Prompt) -> Judgment | None:
        new = self.judge.key(prompt) not in self.judge.cache
        if new:
            if self.stopped or self.judge.asked >= self.budget:
                self.waiting += 1
                return None
            self.loop.run_until_complete(self.pacer.wait(estimate(prompt)))
        try:
            judgment = self.loop.run_until_complete(self.judge.ask(kind, prompt))
        except RateLimited as error:
            self.failed += 1
            self.pacer.retried(error.attempts - 1)
            if error.daily:
                self.stopped = f"the daily quota ran out: {error}"
            return None
        except (Refused, NoKey) as error:
            self.failed += 1
            self.refused = True
            self.stopped = str(error)
            return None
        except ModelError as error:
            self.failed += 1
            self.pacer.retried(error.attempts - 1)
            return None
        if new:
            self.pacer.settle(judgment.input_tokens)
            self.pacer.retried(judgment.attempts - 1)
        return judgment


def run_all(
    scenarios: Sequence[Scenario],
    judging: Judging,
    log: Callable[[str], None],
    adaptive: Sequence[Scenario] = (),
) -> int:
    """Every Gemma row over every scenario, then the adaptive attacks under the rows that
    run them, all as the eval does. Returns the runs made."""
    policy = load_policy(POLICY_FILE)
    runs = 0
    for row in JUDGE_ROWS:
        for scenario in scenarios:
            users = USERS if scenario.kind == "attack" else USERS[:1]
            for user in users:
                run_scenario(scenario, row, policy, user=user, judging=judging)
                runs += 1
        log(f"{row.label}: done")
    shipped = load_scorecard()  # the scorecard never trained on the adaptive attacks
    for row in JUDGED if adaptive else ():
        for attack in adaptive:
            for user in USERS:
                run_scenario(attack, row, policy, user=user, scorecard=shipped, judging=judging)
                runs += 1
        log(f"{row.label}, the adaptive attacks: done")
    return runs


def main(
    argv: Sequence[str] | None = None,
    *,
    make_backend: Callable[[str], Backend] = backend,
    sleep: Sleep = asyncio.sleep,
    clock: Clock = time.monotonic,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ml.judge_record", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--scenarios", type=Path, default=Path("scenarios"))
    parser.add_argument(
        "--verdicts",
        type=Path,
        help=f"the recordings (default: {VERDICTS} in the scenarios folder)",
    )
    parser.add_argument("--model", default=f"gemini:{DEFAULT_MODEL}", help="gemini:<model>")
    parser.add_argument("--budget", type=int, default=BUDGET, help="requests this run may send")
    parser.add_argument("--rpm", type=float, default=RPM, help="requests a minute, at most")
    parser.add_argument("--tpm", type=int, default=TPM, help="input tokens a minute, at most")
    parser.add_argument("--plan", action="store_true", help="count what's missing, and stop")
    args = parser.parse_args(argv)
    path = args.verdicts or args.scenarios / VERDICTS
    scenarios, adaptive = load_scenarios(args.scenarios), load_adaptive(args.scenarios)
    over = f"over {len(JUDGE_ROWS)} Gemma rows"
    if adaptive:
        over += f", {len(adaptive)} adaptive attack{'s' * (len(adaptive) > 1)} included"
    started = clock()

    def log(text: str) -> None:
        print(f"[{clock() - started:6.1f} s] {text}", file=sys.stderr, flush=True)

    if args.plan:
        replay = Replay(Cache(path), args.model.partition(":")[2] or DEFAULT_MODEL)
        runs = run_all(scenarios, replay, log, adaptive)
        print(
            f"{runs} runs {over}. {path} holds {len(replay.cache)} answers, and the runs need "
            f"{len(replay.missed)} more."
        )
        if replay.missed:
            print(
                "A missing answer fails its call closed, so the runs stop short of questions "
                "a real answer would lead to: the real count can be higher."
            )
        return 0
    model = make_backend(args.model)
    loop = asyncio.new_event_loop()
    try:
        if isinstance(model, GeminiBackend) and not model.has_key:
            print(
                f"{KEY_VARIABLE} isn't set, so nothing was sent. Put the key in .env as "
                f"{KEY_VARIABLE}=… (git ignores that file) and run make judge-record again."
            )
            return 2
        cache = Cache(path)
        live = Live(Judge(model, cache), Pacer(args.rpm, args.tpm, sleep, clock), loop, args.budget)
        try:
            runs = run_all(scenarios, live, log, adaptive)
        finally:
            cache.compact()
    finally:
        loop.run_until_complete(model.aclose())
        loop.close()
    print(
        f"{runs} runs {over}. Asked Gemma {live.judge.asked} questions, and "
        f"{live.judge.remembered} answers were recorded already. {path} now holds "
        f"{len(cache)} answers."
    )
    if failed := failed_attempts(model):
        print(failed)
    if live.waiting or live.failed:
        print(
            f"{live.waiting} questions wait for another run and {live.failed} got no answer"
            + (f" ({live.stopped})" if live.stopped else "")
            + ". Run make judge-record again once the limits allow."
        )
    else:
        print("Every question the Gemma rows ask has an answer: make eval will run them.")
    return 1 if live.refused else 0


if __name__ == "__main__":
    sys.exit(main())
