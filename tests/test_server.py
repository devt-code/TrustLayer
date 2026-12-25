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
from trustlayer.api.limits import DailyBudget
from trustlayer.api.middleware import Allowances
from trustlayer.api.server import OPTIONS

HEALTH = b"GET /healthz HTTP/1.1\r\nHost: demo\r\n\r\n"


@contextlib.contextmanager
def running(monkeypatch: pytest.MonkeyPatch, headers: float = 0.4, **changes: Any) -> Iterator[int]:
    """The demo on a real socket, with limits short enough for a test; it yields the port."""
    monkeypatch.setattr(server, "HEADER_SECONDS", headers)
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
