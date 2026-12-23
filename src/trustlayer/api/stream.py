"""Streaming answers from the demo service, and the check that they arrive as they're sent.

A stream is worth sending only if each event reaches the page when it's written, and
Render's load balancer and Cloudflare sit between the service and the page: either could
hold a response back, to compress it whole or to buffer it. `GET /api/stream/check` sends
a few small events a moment apart, as server-sent events or as newline-delimited JSON, so
the post-deploy smoke test can see whether they arrive apart or all at the end. It asks no
model, and costs a few hundred bytes.

Every stream goes out with `Cache-Control: no-cache, no-transform`, which asks the proxies
on the way not to change it (compressing it is a change), and `X-Accel-Buffering: no`,
which asks those built on nginx not to buffer it. The service's own gzip leaves both
formats alone.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any

SSE = "text/event-stream"
NDJSON = "application/x-ndjson"
FORMATS = {"sse": SSE, "ndjson": NDJSON}
RETRY_MS = 3_000  # how soon a browser reconnects a stream that dropped
HEADERS = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}
MAX_TICKS = 10
MIN_GAP, MAX_GAP = 0.1, 1.0  # seconds between the check's events


def sse(event: str, data: Mapping[str, Any], *, number: int | None = None) -> bytes:
    """One server-sent event: its kind, and its data as one line of JSON. With `number`,
    the event's id, which a browser sends back to resume a stream that dropped."""
    head = f"id: {number}\n" if number is not None else ""
    return f"{head}event: {event}\ndata: {_json(data)}\n\n".encode()


def ndjson(event: str, data: Mapping[str, Any]) -> bytes:
    """One event as a line of JSON, with its kind under "event"."""
    return f"{_json({'event': event, **data})}\n".encode()


async def check(
    kind: str,
    ticks: int,
    gap: float,
    *,
    timer: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> AsyncIterator[bytes]:
    """The stream check: `ticks` events `gap` seconds apart, then one that says it's done.
    Each says when the service sent it, in milliseconds after the first."""
    write = sse if kind == "sse" else ndjson
    start = timer()
    for number in range(1, ticks + 1):
        if number > 1:
            await sleep(gap)
        yield write("tick", {"tick": number, "of": ticks, "sent_ms": _ms(timer() - start)})
    yield write("done", {"ticks": ticks, "sent_ms": _ms(timer() - start)})


def _json(data: Mapping[str, Any]) -> str:
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False)


def _ms(seconds: float) -> int:
    return round(seconds * 1000)
