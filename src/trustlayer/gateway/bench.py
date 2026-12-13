"""How long a call takes through the gateway, end to end over MCP:

    make bench          # python -m trustlayer.gateway.bench

It times calls to the test range's files server two ways: over FastMCP's in-memory
transport, and through a child process over standard input and output, the way a client
runs servers. Each way, it times:

- a small read straight to the server, without TrustLayer: what MCP itself costs;
- the same read through the gateway: what TrustLayer adds to it;
- a 64 KB result through the gateway: the size PLAN.md budgets the scan for, 20 ms at
  p95. The page is built the way the eval builds its own, from the test range's files and
  web pages, so every check of a result runs on it.

Measured, not yet enforced: CI enforces the latency budgets from stage 6.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any

from fastmcp import Client

from trustlayer.core.engine import Config
from trustlayer.eval.metrics import percentile
from trustlayer.gateway.config import ServerSpec
from trustlayer.gateway.guard import LAYERS, Guard
from trustlayer.gateway.server import build_gateway, upstream_client
from trustlayer.gateway.testrange import range_servers
from trustlayer.models import load_injection, load_scorecard
from trustlayer.policies import load_policy
from trustlayer.sim.runner import PINS
from trustlayer.testrange import POLICY_FILE, fixtures
from trustlayer.testrange.world import build_world

BIG = 65_536  # characters, as in the eval's scan timing
SMALL_FILE = "notes/release.md"
BIG_FILE = "notes/big-page.md"
CASES = (
    ("memory", "small read, straight to the server"),
    ("memory", "small read, through TrustLayer"),
    ("memory", "64 KB result, through TrustLayer"),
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
    async with Client(build_gateway(servers, _guard(servers))) as client:
        await client.list_tools()
        call = client.call_tool
        times[CASES[1]] = await _timed(lambda: call("files_read_file", small), runs, warmup)
        times[CASES[2]] = await _timed(lambda: call("files_read_file", big), runs, warmup)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "fixtures.json"
        path.write_text(json.dumps(extra), encoding="utf-8")
        args = ("-m", "trustlayer.gateway.testrange", "files", "--fixtures", str(path))
        spec = ServerSpec("files", sys.executable, args)
        direct = upstream_client(spec)
        try:
            async with direct:
                times[CASES[3]] = await _timed(
                    lambda: direct.call_tool("read_file", small), runs, warmup
                )
        finally:
            await direct.close()  # the transport keeps the child alive until it's closed
        gateway = build_gateway({"files": upstream_client(spec)}, _guard(["files"]))
        async with Client(gateway) as client:
            await client.list_tools()
            call = client.call_tool
            times[CASES[4]] = await _timed(lambda: call("files_read_file", small), runs, warmup)
            times[CASES[5]] = await _timed(lambda: call("files_read_file", big), runs, warmup)
    return times


def summary(times: dict[tuple[str, str], list[float]]) -> str:
    lines: list[str] = []
    runs = len(next(iter(times.values())))
    for transport, title in (("memory", "In memory"), ("stdio", "Through a child process")):
        lines.append(f"{title} ({runs} calls each):")
        for case in CASES:
            if case[0] == transport:
                p50, p95 = percentile(times[case], 50), percentile(times[case], 95)
                lines.append(f"  {case[1]:<36} p50 {p50:7.1f} ms   p95 {p95:7.1f} ms")
    added = percentile(times[CASES[4]], 50) - percentile(times[CASES[3]], 50)
    lines.append(f"Through a child process, TrustLayer adds {added:.1f} ms to a small read at p50.")
    return "\n".join(lines)


async def _timed(call: Callable[[], Awaitable[Any]], runs: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        await call()
    found: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        await call()
        found.append((time.perf_counter() - start) * 1000)
    return found


def _guard(servers: Iterable[str]) -> Guard:
    config = Config(
        policy=load_policy(POLICY_FILE),
        layers=LAYERS,
        pins=PINS,
        classifier=load_injection(),
        scorecard=load_scorecard(),
    )
    return Guard(config, servers)


def main() -> int:
    print(summary(asyncio.run(measure())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
