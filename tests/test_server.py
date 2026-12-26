"""How the demo service runs (`trustlayer.api.server`): what it does with a connection that
says nothing, or takes its time."""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest
import uvicorn

from trustlayer.api import server
from trustlayer.api.app import Settings, create_app
from trustlayer.api.limits import DailyBudget, Limiter
from trustlayer.api.middleware import Allowances
from trustlayer.api.server import OPTIONS

HEALTH = b"GET /healthz HTTP/1.1\r\nHost: demo\r\n\r\n"


@contextlib.contextmanager
def running(
    monkeypatch: pytest.MonkeyPatch,
    headers: float = 0.4,
    allow: Allowances | None = None,
    **changes: Any,
) -> Iterator[int]:
    """The demo on a real socket, with limits short enough for a test; it yields the port."""
    monkeypatch.setattr(server, "HEADER_SECONDS", headers)
    if allow is None:
        allow = Allowances(DailyBudget(1_000_000), body_seconds=0.4)
    app = create_app(Settings(scenarios="no such folder"), allowances=allow)
    options = {**OPTIONS, "log_config": None, "log_level": "error", "timeout_keep_alive": 0.8}
    config = uvicorn.Config(app, host="127.0.0.1", port=0, **{**options, **changes})
    demo = uvicorn.Server(config)
    thread = threading.Thread(target=demo.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not demo.started and time.monotonic() < deadline:
            time.sleep(0.01)
        assert demo.started, "the server never started"
        yield demo.servers[0].sockets[0].getsockname()[1]
    finally:
        demo.should_exit = True
        thread.join(timeout=10)


def connect(port: int) -> socket.socket:
    return socket.create_connection(("127.0.0.1", port), timeout=5)


def next_answer(connection: socket.socket) -> tuple[int, bytes]:
    """One whole answer. The server sends its headers and its body apart, so a single read can
    return the headers alone."""
    answer = http.client.HTTPResponse(connection)
    answer.begin()
    return answer.status, answer.read()


def until_closed(connection: socket.socket) -> bytes:
    """Everything the server sends before it closes the connection."""
    received = b""
    with contextlib.suppress(ConnectionResetError):
        while part := connection.recv(65_536):
            received += part
    return received


def test_a_connection_that_says_nothing_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    with running(monkeypatch) as port:
        start = time.monotonic()
        with connect(port) as silent:
            assert until_closed(silent) == b""
        assert 0.5 < time.monotonic() - start < 3


def test_a_request_that_never_finishes_its_headers_is_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with running(monkeypatch) as port:
        start = time.monotonic()
        with connect(port) as half:
            half.sendall(b"GET /healthz HTTP/1.1\r\nHost: demo\r\n")
            assert until_closed(half) == b""
        assert 0.2 < time.monotonic() - start < 3

        with connect(port) as slow:  # one letter at a time doesn't buy it more time
            start = time.monotonic()
            with contextlib.suppress(OSError):
                while time.monotonic() - start < 4:
                    slow.sendall(b"G")
                    time.sleep(0.05)
            assert time.monotonic() - start < 3


def test_a_connection_can_ask_again_and_again(monkeypatch: pytest.MonkeyPatch) -> None:
    limits = {"headers": 1.0, "timeout_keep_alive": 1.0}
    with running(monkeypatch, **limits) as port, connect(port) as patient:
        for _ in range(4):  # 1.2 seconds in all, past both limits, but never idle for long
            patient.sendall(HEALTH[:20])
            time.sleep(0.15)
            patient.sendall(HEALTH[20:])
            status, body = next_answer(patient)
            assert status == 200 and json.loads(body)["ok"]
            time.sleep(0.15)
        assert until_closed(patient) == b"", "and once it's idle, it closes"


def test_a_body_that_stops_halfway_gets_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    with running(monkeypatch) as port, connect(port) as half:
        half.sendall(b"POST /api/links HTTP/1.1\r\nHost: demo\r\nContent-Length: 100\r\n\r\n{")
        received = until_closed(half)
    assert received.startswith(b"HTTP/1.1 408") and b"x-content-type-options" in received


def test_past_the_day_s_refusals_the_service_hangs_up_and_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allow = Allowances(DailyBudget(1_000_000), requests=Limiter(2, 5.0, everyone=(100, 50.0)))
    allow.refusals = DailyBudget(0)
    asks = b"GET / HTTP/1.1\r\nHost: demo\r\n\r\n"
    with running(monkeypatch, allow=allow) as port:
        with connect(port) as flood:
            for _ in range(2):
                flood.sendall(asks)
                assert next_answer(flood)[0] == 200
            flood.sendall(asks * 3)  # the first is over the limit, and the others never count
            assert until_closed(flood) == b"", "no answer, not even an error's"
        assert allow.hung_up == 1 and allow.refused == {"rate": 1}
        time.sleep(0.5)  # until the visitor may ask again
        with connect(port) as later:
            later.sendall(asks)
            assert next_answer(later)[0] == 200
    assert allow.bodies.total == allow.at_once.total == 0


def test_a_request_with_two_lengths_gets_an_answer_and_nothing_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # What one side takes for the end of a body, another could take for its middle: the rest
    # of the connection isn't read, so nothing can be hidden in it.
    hidden = b"0\r\n\r\nGET /healthz HTTP/1.1\r\nHost: demo\r\n\r\n"
    head = b"POST /api/links HTTP/1.1\r\nHost: demo\r\nTransfer-Encoding: chunked\r\n"
    with running(monkeypatch) as port, connect(port) as both:
        both.sendall(head + b"Content-Length: %d\r\n\r\n" % len(hidden) + hidden)
        received = until_closed(both)
    assert received.startswith(b"HTTP/1.1 400") and received.count(b"HTTP/1.1") == 1


def test_past_its_connections_the_service_says_it_s_busy_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with running(monkeypatch, limit_concurrency=4) as port:
        idle = [connect(port) for _ in range(5)]
        time.sleep(0.05)
        with connect(port) as late:
            late.sendall(HEALTH)
            assert next_answer(late)[0] == 503
        for connection in idle:  # the silent ones are closed, and there's room again
            until_closed(connection)
            connection.close()
        with connect(port) as next_one:
            next_one.sendall(HEALTH)
            assert next_answer(next_one)[0] == 200
