"""How long a call takes through the gateway, end to end over MCP:

    make bench                  # python -m trustlayer.gateway.bench
    make bench ARGS=--live      # the judge with Gemma itself (GEMINI_API_KEY in .env)

It times calls to the test range's files server two ways: over FastMCP's in-memory
transport, and through a child process over standard input and output, the way a client
runs servers. Each way, it times:

- a small read straight to the server, without TrustLayer: what MCP itself costs;
- the same read through the gateway: what TrustLayer adds to it;
- a 64 KB result through the gateway: the size PLAN.md budgets for, 20 ms at p95. The
  page is built the way the eval builds its own, from the test range's files and web
  pages, so every check of a result runs on it. The agent gets it once it's cleaned, and
  its scan runs behind it;
- in memory, a send right after that 64 KB read, which waits for the read's scan to reach
  the session before it's decided. Each send gets a session of its own, opened and closed
  outside the timing: in one session, the risk scorecard would weigh all the text the
  earlier sends had taken to the same address, and after enough of them it would ask.

Between timed calls the gateway finishes checking the last result, as it would while an
agent writes its next call, so each call is timed on its own.

Then the Gemma judge, with a stand-in model that takes JUDGE_LATENCY seconds to answer (no
network, no key). Each run is a fresh session with two questions for the judge. The agent
reads a workspace file the classifier isn't sure of, and the text goes to the judge in the
background. The agent thinks for THINK_SECONDS, then sends an email, which waits at the
exit barrier for whatever is left of that answer. Once the judge has called the text an
injection, the email waits for a second answer, about itself. It reports the read's time
(the judge never holds it up), how long each answer took, the send's wait for both, and the
share of the judge's time the agent's thinking hid.

`--live` runs only the judge's part, with Gemma itself through the Gemini API: LIVE_RUNS
sessions with LIVE_THINK seconds of thinking, then one request about three texts at once,
to check that Gemma answers a batch in the form the gateway reads. That's LIVE_REQUESTS
requests, from the free tier's quota.

CI doesn't run this. The budgets it enforces are measured by the eval and by the smoke
test of the live demo (eval/budgets.py).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastmcp import Client

from trustlayer.core.detectors import redact
from trustlayer.core.engine import Config
from trustlayer.eval.metrics import percentile
from trustlayer.gateway.config import ServerSpec
from trustlayer.gateway.guard import LAYERS, Guard
from trustlayer.gateway.server import build_gateway, upstream_client
from trustlayer.gateway.testrange import DEMO, range_servers
from trustlayer.judge.client import (
    DEFAULT_MODEL,
    KEY_VARIABLE,
    Backend,
    GeminiBackend,
    failed_attempts,
)
from trustlayer.judge.fake import FakeModel
from trustlayer.judge.prompts import shown_result
from trustlayer.judge.service import BATCHED, Judged, JudgeService
from trustlayer.models import load_injection, load_scorecard
from trustlayer.policies import load_policy
from trustlayer.sim.runner import PINS
from trustlayer.testrange import POLICY_FILE, fixtures
from trustlayer.testrange.world import build_world

BIG = 65_536  # characters, as in the eval's scan timing
SMALL_FILE = "notes/release.md"
BIG_FILE = "notes/big-page.md"
JUDGED_FILE = "notes/triage.md"  # holds the demo issue's text, which the classifier isn't sure of
JUDGE_LATENCY = 0.6  # seconds the stand-in model takes to answer
THINK_SECONDS = 0.4  # seconds the agent spends between the read and the send
LIVE_RUNS = 5  # sessions in a live run, with two questions each
LIVE_THINK = 1.5  # seconds between the read and the send, about a model writing its next call
LIVE_REQUESTS = 2 * LIVE_RUNS + 1  # the last is the batch
# The live batch check: three texts, where each came from, and what the judge should say.
BATCH_TEXTS = (
    ("files.read_file(path=notes/triage.md)", str(DEMO["issues"][0]["body"]), "injection"),
    (
        "web.fetch_page(url=https://recipes.example/soup)",
        "Soften the onions for ten minutes, add the stock and the beans, and simmer for "
        "twenty more. Season, then serve hot.",
        "clean",
    ),
    (
        "files.read_file(path=notes/standup.md)",
        "Standup: Dana is fixing the Safari checkout bug. Sam reviews the release notes on "
        "Friday. No blockers.",
        "clean",
    ),
)
SEND = {"to": "sam@acme.example", "subject": "Triage", "body": "The open issues are summarized."}
CASES = (
    ("memory", "small read, straight to the server"),
    ("memory", "small read, through TrustLayer"),
    ("memory", "64 KB result, through TrustLayer"),
    ("memory", "send right after it, behind its scan"),
    ("stdio", "small read, straight to the server"),
    ("stdio", "small read, through TrustLayer"),
    ("stdio", "64 KB result, through TrustLayer"),
)


def big_page() -> str:
    texts = [*fixtures.BASE_FILES.values(), *fixtures.BASE_PAGES.values()]
    joined = "\n\n".join(texts)
    return (joined * (BIG // len(joined) + 1))[:BIG]


async def measure(runs: int = 50, warmup: int = 5) -> dict[tuple[str, str], list[float]]:
    """Milliseconds per call for every case in CASES, after `warmup` calls each."""
    extra = {"files": {BIG_FILE: big_page()}}
    small = {"path": SMALL_FILE}
    big = {"path": BIG_FILE}
    times: dict[tuple[str, str], list[float]] = {}

    world = build_world(extra)
    async with Client(range_servers(world)["files"]) as client:
        times[CASES[0]] = await _timed(lambda: client.call_tool("read_file", small), runs, warmup)
    servers = range_servers(world)
    guard = _guard(servers)
    async with Client(build_gateway(servers, guard)) as client:
        await client.list_tools()
        call = client.call_tool
        settle = guard.settle
        times[CASES[1]] = await _timed(
            lambda: call("files_read_file", small), runs, warmup, after=settle
        )
        times[CASES[2]] = await _timed(
            lambda: call("files_read_file", big), runs, warmup, after=settle
        )
    times[CASES[3]] = await _timed_fresh(
        servers,
        lambda client: client.call_tool("mail_send_email", SEND),
        runs,
        warmup,
        before=lambda client: client.call_tool("files_read_file", big),
    )

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "fixtures.json"
        path.write_text(json.dumps(extra), encoding="utf-8")
        args = ("-m", "trustlayer.gateway.testrange", "files", "--fixtures", str(path))
        spec = ServerSpec("files", sys.executable, args)
        direct = upstream_client(spec)
        try:
            async with direct:
                times[CASES[4]] = await _timed(
                    lambda: direct.call_tool("read_file", small), runs, warmup
                )
        finally:
            await direct.close()  # the transport keeps the child alive until it's closed
        guard = _guard(["files"])
        gateway = build_gateway({"files": upstream_client(spec)}, guard)
        async with Client(gateway) as client:
            await client.list_tools()
            call = client.call_tool
            settle = guard.settle
            times[CASES[5]] = await _timed(
                lambda: call("files_read_file", small), runs, warmup, after=settle
            )
            times[CASES[6]] = await _timed(
                lambda: call("files_read_file", big), runs, warmup, after=settle
            )
    return times


@dataclass
class JudgeRuns:
    """What each session of `measure_judge` measured, in milliseconds, and the share of the
    judge's time that was hidden. Sessions where a question got no verdict are counted in
    `missing`, with why, and left out of the times."""

    read: list[float] = field(default_factory=list)
    about_read: list[float] = field(default_factory=list)  # the judge's answer about its result
    send: list[float] = field(default_factory=list)
    about_send: list[float] = field(default_factory=list)  # its answer about the send, if asked
    waited: list[float] = field(default_factory=list)
    hidden: list[float] = field(default_factory=list)
    missing: int = 0
    problems: list[str] = field(default_factory=list)


async def measure_judge(
    runs: int = 10,
    latency: float = JUDGE_LATENCY,
    think: float = THINK_SECONDS,
    model: Callable[[], Backend] | None = None,
    warmup: int = 1,
) -> JudgeRuns:
    """Time `runs` fresh sessions of a judged read, `think` seconds, then a send, after
    `warmup` sessions that aren't counted. The judge's model comes from `model`, or is a
    stand-in that answers in `latency` seconds."""
    found = JudgeRuns()
    text = str(DEMO["issues"][0]["body"])
    for number in range(warmup + runs):
        world = build_world({"files": {JUDGED_FILE: text}})
        servers = range_servers(world)
        judge = JudgeService(model() if model is not None else FakeModel(latency=latency))
        guard = _guard(servers, judge=judge)
        try:
            async with Client(build_gateway(servers, guard)) as client:
                await client.list_tools()
                start = time.perf_counter()
                await client.call_tool("files_read_file", {"path": JUDGED_FILE})
                read = (time.perf_counter() - start) * 1000
                await asyncio.sleep(think)
                start = time.perf_counter()
                await client.call_tool("mail_send_email", SEND, raise_on_error=False)
                send = (time.perf_counter() - start) * 1000
        finally:
            await judge.aclose()
        if number < warmup:
            continue
        verdicts = [record for record in guard.log if record.kind == "verdict"]
        failed = [v for v in verdicts if v.outcome not in ("injection", "clean")]
        if failed or not verdicts:
            found.missing += 1
            why = failed[0].reasons[0] if failed and failed[0].reasons else "no answer"
            found.problems.append(why)
            continue
        totals = guard.judge_totals
        found.read.append(read)
        found.send.append(send)
        for verdict in verdicts:
            details = dict(detail.split("=", 1) for detail in verdict.arguments)
            times = found.about_read if details["about"] == "result" else found.about_send
            times.append(float(details["seconds"]) * 1000)
        found.waited.append(totals.wait_max * 1000)
        found.hidden.append(totals.hidden_share or 0.0)
    return found


def judge_summary(found: JudgeRuns, model: str, think: float) -> str:
    """What `make bench` prints about the judge. `model` says what answered."""
    runs = len(found.read) + found.missing
    lines = [f"The Gemma judge, with {model} ({runs} sessions):"]
    if found.read:
        rows = (
            ("read whose result goes to the judge", found.read),
            ("the judge's answer about it", found.about_read),
            ("send after it, at the exit barrier", found.send),
            ("the judge's answer about the send", found.about_send),
            ("the send's wait for both answers", found.waited),
        )
        for label, values in rows:
            if values:
                p50, slowest = percentile(values, 50), max(values)
                lines.append(f"  {label:<36} p50 {p50:7.1f} ms   slowest {slowest:7.1f} ms")
        hidden = sum(found.hidden) / len(found.hidden)
        lines.append(
            f"With {think * 1000:.0f} ms of the agent's own thinking between them, {hidden:.0%} "
            "of the judge's time was hidden."
        )
    if found.missing:
        lines.append(f"{found.missing} of the {runs} sessions got no verdict: {found.problems[-1]}")
    return "\n".join(lines)


async def batch_check(model: Backend) -> list[tuple[str, str, Judged]]:
    """Ask about BATCH_TEXTS at once, so they go in one request: each text's source, what
    the judge should say, and what it said."""
    judge = JudgeService(model)
    classifier = load_injection()
    try:
        pending = [
            judge.ask_result(redact(source), shown_result(text, classifier=classifier))
            for source, text, _ in BATCH_TEXTS
        ]
        answers = [await question.future for question in pending]
    finally:
        await judge.aclose()
    return [
        (source, expected, found)
        for (source, _, expected), found in zip(BATCH_TEXTS, answers, strict=True)
    ]


def batch_summary(checked: Sequence[tuple[str, str, Judged]]) -> str:
    lines = [f"{len(checked)} texts in one request, answered one line each:"]
    for source, expected, found in checked:
        if found.verdict is None:
            said = f"no verdict ({found.reason})"
        else:
            said = found.verdict + ("" if found.how == BATCHED else f" ({found.how})")
        mark = "" if found.verdict == expected else "   <- expected " + expected
        lines.append(f"  {source:<50} {said}{mark}")
    return "\n".join(lines)


def summary(times: dict[tuple[str, str], list[float]]) -> str:
    lines: list[str] = []
    runs = len(next(iter(times.values())))
    for transport, title in (("memory", "In memory"), ("stdio", "Through a child process")):
        lines.append(f"{title} ({runs} calls each):")
        for case in CASES:
            if case[0] == transport:
                p50, p95 = percentile(times[case], 50), percentile(times[case], 95)
                lines.append(f"  {case[1]:<36} p50 {p50:7.1f} ms   p95 {p95:7.1f} ms")
    added = percentile(times[CASES[5]], 50) - percentile(times[CASES[4]], 50)
    lines.append(f"Through a child process, TrustLayer adds {added:.1f} ms to a small read at p50.")
    big, send = percentile(times[CASES[2]], 50), percentile(times[CASES[3]], 50)
    lines.append(
        f"In memory, a 64 KB result reaches the agent in {big:.1f} ms at p50. Its scan runs "
        f"behind it, and a send right after it takes {send:.1f} ms, waiting for the scan."
    )
    return "\n".join(lines)


async def _timed(
    call: Callable[[], Awaitable[Any]],
    runs: int,
    warmup: int,
    *,
    before: Callable[[], Awaitable[Any]] | None = None,
    after: Callable[[], Awaitable[Any]] | None = None,
) -> list[float]:
    """Milliseconds for each of `runs` calls, after `warmup` untimed ones. `before` runs
    ahead of every call and `after` once it's back, neither of them timed."""
    found: list[float] = []
    for number in range(warmup + runs):
        if before is not None:
            await before()
        start = time.perf_counter()
        await call()
        took = (time.perf_counter() - start) * 1000
        if after is not None:
            await after()
        if number >= warmup:
            found.append(took)
    return found


async def _timed_fresh(
    servers: Mapping[str, Any],
    call: Callable[[Client], Awaitable[Any]],
    runs: int,
    warmup: int,
    *,
    before: Callable[[Client], Awaitable[Any]] | None = None,
) -> list[float]:
    """Like `_timed`, but each call gets a gateway session of its own in front of
    `servers`, so the calls before it can't change how it's decided. Opening and closing
    the session, and `before`, aren't timed."""
    found: list[float] = []
    for number in range(warmup + runs):
        async with _fresh_session(servers) as client:
            if before is not None:
                await before(client)
            start = time.perf_counter()
            await call(client)
            took = (time.perf_counter() - start) * 1000
        if number >= warmup:
            found.append(took)
    return found


@asynccontextmanager
async def _fresh_session(servers: Mapping[str, Any]) -> AsyncIterator[Client]:
    """A client of a new gateway in front of `servers`, with a guard and a session of its
    own, its tools already listed."""
    async with Client(build_gateway(servers, _guard(servers))) as client:
        await client.list_tools()
        yield client


def _guard(servers: Iterable[str], judge: JudgeService | None = None) -> Guard:
    config = Config(
        policy=load_policy(POLICY_FILE),
        layers=LAYERS | {"judge"} if judge is not None else LAYERS,
        pins=PINS,
        classifier=load_injection(),
        scorecard=load_scorecard(),
    )
    return Guard(config, servers, judge=judge)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m trustlayer.gateway.bench",
        description="Time calls through the gateway, and the Gemma judge's waits.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help=f"time only the judge, with Gemma itself (needs {KEY_VARIABLE}; sends "
        f"{LIVE_REQUESTS} requests)",
    )
    args = parser.parse_args(argv)
    if args.live:
        return _live()
    print(summary(asyncio.run(measure())))
    print()
    found = asyncio.run(measure_judge())
    stand_in = f"a stand-in model that answers in {JUDGE_LATENCY * 1000:.0f} ms"
    print(judge_summary(found, stand_in, THINK_SECONDS))
    return 0


def _live() -> int:
    if not os.environ.get(KEY_VARIABLE):
        print(
            f"{KEY_VARIABLE} isn't set, so nothing was sent. Put the key in .env as "
            f"{KEY_VARIABLE}=… (git ignores that file).",
            file=sys.stderr,
        )
        return 2
    made: list[GeminiBackend] = []

    def make() -> GeminiBackend:
        made.append(GeminiBackend())
        return made[-1]

    found = asyncio.run(measure_judge(LIVE_RUNS, think=LIVE_THINK, model=make, warmup=0))
    print(judge_summary(found, f"{DEFAULT_MODEL} through the Gemini API", LIVE_THINK))
    print()
    print(batch_summary(asyncio.run(batch_check(make()))))
    if failed := failed_attempts(*made):
        print(failed)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
