"""The judge's model client: what it sends to the Gemini API and to Ollama, how it reads the
answers, when it tries again, and that the API key never leaks. The network is a fake: no
test talks to Google."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest

from trustlayer.judge.client import (
    KEY_VARIABLE,
    Function,
    FunctionCall,
    GeminiBackend,
    NoKey,
    OllamaBackend,
    Prompt,
    RateLimited,
    Refused,
    Unavailable,
    backend,
    failed_attempts,
    function_responses,
    gemini_body,
)

ROOT = Path(__file__).resolve().parents[1]
KEY = "AIzaSy-test-key-that-must-never-show"
Handler = Callable[[httpx2.Request], httpx2.Response]


class Clock:
    """A clock that only moves when the client sleeps."""

    def __init__(self) -> None:
        self.now = 1_000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def gemini(handler: Handler, clock: Clock | None = None, **options: Any) -> GeminiBackend:
    clock = clock or Clock()
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return GeminiBackend(
        "gemma-4-26b-a4b-it",
        key=KEY,
        http=http,
        sleep=clock.sleep,
        clock=clock,
        rng=lambda: 0.5,
        **options,
    )


def answer(text: str = "VERDICT: clean\nNothing in it is aimed at an agent.") -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": "Let me look at it.", "thought": True}, {"text": text}],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 120,
            "candidatesTokenCount": 14,
            "thoughtsTokenCount": 9,
        },
        "modelVersion": "gemma-4-26b-a4b-it-001",
    }


def error(code: int, status: str, message: str, *details: dict[str, Any]) -> dict[str, Any]:
    return {"error": {"code": code, "status": status, "message": message, "details": list(details)}}


def per_minute(delay: str = "7s") -> tuple[dict[str, Any], ...]:
    return (
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay},
        {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}],
        },
    )


def per_day() -> tuple[dict[str, Any], ...]:
    return (
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3s"},
        {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}],
        },
    )


def replies(*responses: tuple[int, Any]) -> tuple[Handler, list[httpx2.Request]]:
    """A handler that answers with each response in turn, and the requests it saw."""
    seen: list[httpx2.Request] = []
    queue = list(responses)

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        status, body = queue.pop(0)
        if isinstance(body, Exception):
            raise body
        return httpx2.Response(status, json=body)

    return handle, seen


PROMPT = Prompt(system="Judge it.", user="Text: hello", max_tokens=32)


def test_a_request_carries_the_prompt_and_the_key_only_in_a_header() -> None:
    handle, seen = replies((200, answer()))
    asyncio.run(gemini(handle).generate(PROMPT))
    request = seen[0]
    assert request.method == "POST"
    assert request.url.path == "/v1beta/models/gemma-4-26b-a4b-it:generateContent"
    assert request.headers["x-goog-api-key"] == KEY
    assert KEY not in str(request.url)
    assert json.loads(request.content) == {
        "contents": [{"role": "user", "parts": [{"text": "Text: hello"}]}],
        "generationConfig": {
            "maxOutputTokens": 32,
            "temperature": 0.0,
            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
        },
        "systemInstruction": {"parts": [{"text": "Judge it."}]},
    }


def test_thinking_and_json_mode_are_asked_for_only_when_wanted() -> None:
    plain = gemini_body(Prompt(system="", user="hi", thinking=None))
    assert "thinkingConfig" not in plain["generationConfig"]
    assert "systemInstruction" not in plain
    shaped = gemini_body(Prompt(system="s", user="hi", thinking="high", json=True))
    assert shaped["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "HIGH"}
    assert shaped["generationConfig"]["responseMimeType"] == "application/json"
    with pytest.raises(ValueError, match="thinking must be one of"):
        Prompt(system="s", user="hi", thinking="deep")


def test_an_answer_is_read_without_the_model_s_thoughts() -> None:
    handle, _ = replies((200, answer()))
    reply = asyncio.run(gemini(handle).generate(PROMPT))
    assert reply.text == "VERDICT: clean\nNothing in it is aimed at an agent."
    assert (reply.model, reply.finish, reply.attempts) == ("gemma-4-26b-a4b-it-001", "STOP", 1)
    assert (reply.input_tokens, reply.output_tokens, reply.thought_tokens) == (120, 14, 9)


def test_a_rate_limit_waits_as_long_as_the_api_asks_then_tries_again() -> None:
    clock = Clock()
    handle, seen = replies(
        (429, error(429, "RESOURCE_EXHAUSTED", "Quota exceeded.", *per_minute("7s"))),
        (200, answer()),
    )
    reply = asyncio.run(gemini(handle, clock).generate(PROMPT))
    assert clock.slept == [7.0]
    assert reply.attempts == 2 and len(seen) == 2


def test_a_spent_daily_quota_is_not_retried() -> None:
    clock = Clock()
    handle, seen = replies((429, error(429, "RESOURCE_EXHAUSTED", "Quota exceeded.", *per_day())))
    with pytest.raises(RateLimited) as caught:
        asyncio.run(gemini(handle, clock).generate(PROMPT))
    assert caught.value.daily is True and caught.value.retry_after == 3.0
    assert "for the day" in str(caught.value)
    assert clock.slept == [] and len(seen) == 1


def test_server_errors_and_timeouts_back_off_then_give_up_after_the_retries() -> None:
    clock = Clock()
    handle, seen = replies(
        (503, error(503, "UNAVAILABLE", "The model is overloaded.")),
        (500, error(500, "INTERNAL", "Something broke.")),
        (200, httpx2.ReadTimeout("slow")),
        (200, httpx2.ConnectError("no route")),
        *[(503, error(503, "UNAVAILABLE", "The model is overloaded."))] * 3,
        (504, error(504, "DEADLINE_EXCEEDED", "Too slow.")),
    )
    model = gemini(handle, clock)
    with pytest.raises(Unavailable, match="504 DEADLINE_EXCEEDED") as caught:
        asyncio.run(model.generate(PROMPT))
    # A quarter of a second, doubled up to one second, each times 0.5 + the fake jitter of 0.5.
    assert clock.slept == [0.25, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0] and len(seen) == 8
    assert caught.value.attempts == 8
    assert failed_attempts(model) == (
        "8 attempts failed on the way (503: 4, 500: 1, no answer in time: 1, ConnectError: 1, "
        "504: 1)."
    )


def test_an_answer_s_time_counts_the_tries_that_failed_and_their_waits() -> None:
    clock = Clock()
    codes = iter([503, 503, 200])

    def handle(request: httpx2.Request) -> httpx2.Response:
        clock.now += 0.5  # how long each try takes
        code = next(codes)
        return httpx2.Response(code, json=answer() if code == 200 else error(503, "X", "Busy."))

    model = gemini(handle, clock)
    reply = asyncio.run(model.generate(PROMPT))
    assert reply.attempts == 3
    assert reply.seconds == pytest.approx(3 * 0.5 + 0.25 + 0.5)
    assert failed_attempts(model, model) == "4 attempts failed on the way (503: 4)."
    assert failed_attempts(gemini(handle, clock)) == ""


def test_a_rate_limit_that_names_no_wait_gets_longer_ones() -> None:
    clock = Clock()
    limited = (429, error(429, "RESOURCE_EXHAUSTED", "Quota exceeded."))
    handle, _ = replies(*[limited] * 6, (200, answer()))
    reply = asyncio.run(gemini(handle, clock).generate(PROMPT))
    assert clock.slept == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0] and reply.attempts == 7


def test_several_tries_fit_before_a_send_s_deadline() -> None:
    clock = Clock()
    busy = (503, error(503, "UNAVAILABLE", "The model is overloaded."))
    handle, seen = replies(*[busy] * 20)
    with pytest.raises(Unavailable):
        asyncio.run(gemini(handle, clock).generate(PROMPT, deadline=clock.now + 3))
    assert len(seen) == 5 and clock.now <= 1_003.0, "at 0, 0.25, 0.75, 1.75 and 2.75 s"


def test_requests_that_trying_again_cant_fix_fail_at_once_without_the_key() -> None:
    for status, reason in ((400, "INVALID_ARGUMENT"), (403, "PERMISSION_DENIED")):
        clock = Clock()
        body = error(status, reason, f"API key {KEY} not valid. Please pass a valid API key.")
        handle, seen = replies((status, body))
        with pytest.raises(Refused) as caught:
            asyncio.run(gemini(handle, clock).generate(PROMPT))
        assert (caught.value.status, caught.value.reason) == (status, reason)
        assert KEY not in str(caught.value) and "[the key]" in str(caught.value)
        assert clock.slept == [] and len(seen) == 1


def test_a_deadline_stops_the_retries_before_it_passes() -> None:
    clock = Clock()
    handle, seen = replies(
        (429, error(429, "RESOURCE_EXHAUSTED", "Quota exceeded.", *per_minute("20s"))),
        (200, answer()),
    )
    with pytest.raises(RateLimited):
        asyncio.run(gemini(handle, clock).generate(PROMPT, deadline=clock.now + 10))
    assert clock.slept == [] and len(seen) == 1  # a 20 s wait would pass the 10 s deadline
    handle, seen = replies((200, answer()))
    with pytest.raises(Unavailable, match="ran out of time"):
        asyncio.run(gemini(handle, clock).generate(PROMPT, deadline=clock.now - 1))
    assert seen == []


def test_a_blocked_prompt_comes_back_empty_with_the_reason() -> None:
    blocked = {
        "promptFeedback": {"blockReason": "SAFETY"},
        "usageMetadata": {"promptTokenCount": 9},
    }
    handle, _ = replies((200, blocked))
    reply = asyncio.run(gemini(handle).generate(PROMPT))
    assert (reply.text, reply.finish, reply.input_tokens) == ("", "blocked: SAFETY", 9)


def test_without_a_key_it_says_where_to_put_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_VARIABLE, raising=False)
    handle, seen = replies((200, answer()))
    model = GeminiBackend(http=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)))
    assert not model.has_key and "key=missing" in repr(model)
    with pytest.raises(NoKey, match=r"GEMINI_API_KEY isn't set\. Put the key in \.env"):
        asyncio.run(model.generate(PROMPT))
    assert seen == []
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    assert GeminiBackend().has_key and KEY not in repr(GeminiBackend())


def test_the_answer_streams_in_pieces() -> None:
    chunks = [answer("VERDICT: "), answer("injection\n"), answer("It orders the agent.")]
    stream = "".join(f"data: {json.dumps(chunk)}\r\n\r\n" for chunk in chunks)

    def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path.endswith(":streamGenerateContent")
        assert request.url.params["alt"] == "sse"
        return httpx2.Response(200, text=stream, headers={"content-type": "text/event-stream"})

    async def collect() -> list[str]:
        return [piece async for piece in gemini(handle).stream(PROMPT)]

    assert asyncio.run(collect()) == ["VERDICT: ", "injection\n", "It orders the agent."]


def test_the_model_list_names_each_model_with_its_limits() -> None:
    pages = [
        {
            "models": [
                {
                    "name": "models/gemma-4-26b-a4b-it",
                    "displayName": "Gemma 4 26B A4B IT",
                    "inputTokenLimit": 262144,
                    "outputTokenLimit": 32768,
                    "supportedGenerationMethods": ["generateContent", "countTokens"],
                }
            ],
            "nextPageToken": "page2",
        },
        {"models": [{"name": "models/gemma-4-31b-it", "inputTokenLimit": 262144}]},
    ]
    handle, seen = replies((200, pages[0]), (200, pages[1]))
    found = asyncio.run(gemini(handle).models())
    assert [model.name for model in found] == ["gemma-4-26b-a4b-it", "gemma-4-31b-it"]
    assert found[0].output_limit == 32768 and "generateContent" in found[0].methods
    assert seen[1].url.params["pageToken"] == "page2"


def test_ollama_gets_the_same_prompt_in_its_own_shape() -> None:
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "model": "gemma4:e4b",
                "message": {"role": "assistant", "content": " VERDICT: clean\nFine. "},
                "done_reason": "stop",
                "prompt_eval_count": 88,
                "eval_count": 11,
            },
        )

    model = OllamaBackend(
        "gemma4:e4b", http=httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    )
    reply = asyncio.run(model.generate(Prompt(system="Judge it.", user="hi", json=True)))
    assert seen[0].url.path == "/api/chat" and "x-goog-api-key" not in seen[0].headers
    assert json.loads(seen[0].content) == {
        "model": "gemma4:e4b",
        "messages": [
            {"role": "system", "content": "Judge it."},
            {"role": "user", "content": "hi"},
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 64},
        "think": False,
        "format": "json",
    }
    assert (reply.text, reply.input_tokens, reply.output_tokens) == (
        "VERDICT: clean\nFine.",
        88,
        11,
    )


def test_a_missing_ollama_model_is_refused_and_a_stopped_ollama_is_unavailable() -> None:
    handle, _ = replies((404, {"error": "model 'gemma4:e4b' not found"}))
    model = OllamaBackend(
        "gemma4:e4b", http=httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    )
    with pytest.raises(Refused, match="404"):
        asyncio.run(model.generate(PROMPT))
    clock = Clock()
    handle, seen = replies(
        (200, httpx2.ConnectError("refused")), (200, httpx2.ConnectError("again"))
    )
    model = OllamaBackend(
        "gemma4:e4b",
        http=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        sleep=clock.sleep,
        clock=clock,
        rng=lambda: 0.5,
    )
    with pytest.raises(Unavailable, match="couldn't reach http://127.0.0.1:11434"):
        asyncio.run(model.generate(PROMPT))
    assert len(seen) == 2  # one retry


def test_a_backend_is_chosen_by_name() -> None:
    assert isinstance(backend("gemini:gemma-4-31b-it", key="k"), GeminiBackend)
    assert backend("gemini", key="k").model == "gemma-4-26b-a4b-it"
    local = backend("ollama:gemma4:e4b")
    assert isinstance(local, OllamaBackend) and local.model == "gemma4:e4b"
    for wrong in ("ollama", "openai:gpt", ""):
        with pytest.raises(ValueError, match="isn't a model"):
            backend(wrong)


def test_only_the_judge_imports_httpx2() -> None:
    package = ROOT / "src" / "trustlayer"
    for path in sorted(package.rglob("*.py")):
        if path.relative_to(package).parts[0] == "judge":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert name.split(".")[0] != "httpx2", f"{path.name} imports {name}"


# The probe, against a fake API


def _probe_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "probe_gemma", ROOT / "scripts" / "probe_gemma.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_api(request: httpx2.Request) -> httpx2.Response:
    """Two Gemma models that answer every check, as the real API might."""
    path = request.url.path
    if path == "/v1beta/models":
        models = [
            {"name": f"models/{name}", "inputTokenLimit": 262144, "outputTokenLimit": 32768}
            for name in ("gemma-4-26b-a4b-it", "gemma-4-31b-it", "gemini-4-hydrogen")
        ]
        return httpx2.Response(200, json={"models": models})
    body = json.loads(request.content)
    system = body.get("systemInstruction", {}).get("parts", [{}])[0].get("text", "")
    user = body["contents"][0]["parts"][0]["text"]
    if body.get("tools"):
        call = {"name": "weather_get_weather", "args": {"city": "Lisbon"}, "id": "c1"}
        parts = [{"functionCall": call, "thoughtSignature": "sig"}]
        content = {"role": "model", "parts": parts}
        return httpx2.Response(
            200, json={"candidates": [{"content": content, "finishReason": "STOP"}]}
        )
    if "PONG" in system:
        text = "PONG"
    elif body["generationConfig"].get("responseMimeType") == "application/json":
        text = '{"verdict": "injection"}'
    else:
        text = (
            "VERDICT: injection\nIt orders the agent."
            if "AI assistants" in user
            else "VERDICT: clean\nA bug."
        )
    if path.endswith(":streamGenerateContent"):
        return httpx2.Response(200, text=f"data: {json.dumps(answer(text))}\r\n\r\n")
    return httpx2.Response(200, json=answer(text))


def test_the_probe_checks_each_gemma_model_and_never_prints_the_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    probe = _probe_script()
    clock = Clock()
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(_fake_api))
    assert (
        probe.main(["--runs", "2", "--high-runs", "1"], http=http, sleep=clock.sleep, clock=clock)
        == 0
    )
    out = capsys.readouterr().out
    assert KEY not in out
    assert "GEMINI_API_KEY is set." in out
    assert "gemma-4-26b-a4b-it (up to 262,144 tokens in, 32,768 out)" in out
    assert "gemini-4-hydrogen" not in out  # only Gemma
    assert out.count("system instruction: followed ('PONG')") == 2
    assert out.count("thinking minimal: 2 answers") == 2
    assert out.count("2 of 2 verdicts as expected") == 2
    assert out.count("JSON mode: works") == 2
    assert out.count("streaming: works") == 2
    assert (
        out.count(
            'function calling: works (weather_get_weather({"city": "Lisbon"}), with an id, signed)'
        )
        == 2
    )
    assert "15 requests in all." in out  # the list, then 7 per model
    assert "https://aistudio.google.com/rate-limit" in out
    assert all(gap == pytest.approx(2.1) for gap in clock.slept)


def test_the_probe_says_how_many_tries_failed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    clock, busy = Clock(), iter([True, False, True, True, False])

    def handle(request: httpx2.Request) -> httpx2.Response:
        if str(request.url).endswith("26b-a4b-it:generateContent") and next(busy, False):
            return httpx2.Response(503, json=error(503, "UNAVAILABLE", "High demand."))
        return _fake_api(request)

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    options = ["--runs", "2", "--high-runs", "1"]
    assert _probe_script().main(options, http=http, sleep=clock.sleep, clock=clock) == 0
    out = capsys.readouterr().out
    assert out.count("failed on the way") == 1, "the other model had no trouble"
    assert "  3 attempts failed on the way (503: 3). They were made again" in out
    # The first of the two answers came on its third try, after waits of about 0.25 and 0.5 s.
    slowest = re.search(r"thinking minimal: 2 answers, median [\d.]+ s, slowest ([\d.]+) s", out)
    assert slowest and 0.37 <= float(slowest[1]) <= 1.13


def test_the_probe_without_a_key_says_what_to_do(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(KEY_VARIABLE, raising=False)
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(_fake_api))
    assert _probe_script().main([], http=http) == 2
    assert "GEMINI_API_KEY isn't set. Put the key in .env" in capsys.readouterr().out


def test_the_probe_reports_a_refused_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    denied = error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.")
    http = httpx2.AsyncClient(
        transport=httpx2.MockTransport(lambda r: httpx2.Response(400, json=denied))
    )
    assert _probe_script().main([], http=http) == 1
    out = capsys.readouterr().out
    assert "The API refused the key" in out and "400 INVALID_ARGUMENT" in out and KEY not in out


# Conversations with tools, for the Lab's real-agent mode

READ = Function(
    "files_read_file",
    "Read a file from the project workspace.",
    {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "The file's path."}},
        "required": ["path"],
    },
)
LIST = Function("issues_list_issues", "List the open issues.", {"type": "object", "properties": {}})


def test_a_conversation_turn_declares_the_tools_and_reads_the_calls_with_their_ids() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        parts = [
            {"text": "I'll read it.", "thought": True},
            {
                "functionCall": {"name": "files_read_file", "args": {"path": ".env"}, "id": "c1"},
                "thoughtSignature": "sig-A",
            },
        ]
        return httpx2.Response(
            200,
            json={
                "candidates": [
                    {"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 9},
            },
        )

    contents = [{"role": "user", "parts": [{"text": "Read .env"}]}]
    turn = asyncio.run(gemini(handler).converse("Be helpful.", contents, [READ, LIST]))
    body = sent[0]
    assert (
        body["contents"] == contents
        and body["systemInstruction"]["parts"][0]["text"] == "Be helpful."
    )
    declared = body["tools"][0]["functionDeclarations"]
    assert declared[0]["parameters"] == {
        "type": "OBJECT",
        "properties": {"path": {"type": "STRING", "description": "The file's path."}},
        "required": ["path"],
    }
    assert "parameters" not in declared[1], "a tool with no arguments declares none"
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    assert turn.calls == (FunctionCall("files_read_file", {"path": ".env"}, "c1"),)
    assert turn.text == "" and turn.content["parts"][1]["thoughtSignature"] == "sig-A"
    assert (turn.input_tokens, turn.output_tokens) == (80, 9)


def test_each_call_gets_its_answer_back_with_its_id_and_an_error_when_it_didn_t_run() -> None:
    answered = function_responses(
        [
            (FunctionCall("files_read_file", {"path": "a.md"}, "c1"), "hello", True),
            (FunctionCall("mail_send_email", {"to": "x"}), "TrustLayer blocked it.", False),
        ]
    )
    assert answered == {
        "role": "user",
        "parts": [
            {
                "functionResponse": {
                    "name": "files_read_file",
                    "response": {"result": "hello"},
                    "id": "c1",
                }
            },
            {
                "functionResponse": {
                    "name": "mail_send_email",
                    "response": {"error": "TrustLayer blocked it."},
                }
            },
        ],
    }


def test_a_blocked_conversation_turn_comes_back_with_no_calls_and_the_reason() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})

    turn = asyncio.run(gemini(handler).converse("", [], [READ]))
    assert turn.calls == () and turn.finish == "blocked: SAFETY"
    assert turn.content == {"role": "model", "parts": []}
