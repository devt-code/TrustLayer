"""A small client for the models the judge asks: Gemma through Google's Gemini API, or a
local model through Ollama.

The judge asks short questions and reads short answers, so this is a thin layer over two
JSON APIs rather than an SDK: what goes out, how long to wait and when to try again are all
decided here, and the tests swap the network for a fake.

The Lab's real-agent mode also holds conversations with tools through the Gemini API
(`GeminiBackend.converse`): the model's turns go back into the conversation exactly as
they came, since their thought signatures must, and each call it asks for gets one
function response, in order, with the call's id when it had one.

The Gemini API key comes from the GEMINI_API_KEY environment variable (`make probe-gemma`
reads it from `.env`, which git ignores). It travels in the `x-goog-api-key` header, never
in a URL, so it can't end up in a log line. Error messages are scrubbed of it, and `repr`
only says whether it's set.

A 408, a 429, a 5xx, a timeout or a network failure is tried again after a wait that
doubles each time, with jitter, or after the wait the API asks for. The free tier turns
tries away often, an estimated half of them on the evening of 2026-12-30, and the next one
often gets through. So after a failure on Google's side the first waits are short, and
there are several tries before giving up. A 400, 401, 402, 403 or 404 isn't tried again,
since that can't fix it, and neither is a 429 for a daily quota, which only clears at
midnight Pacific time. A deadline caps the whole call, retries included, so a caller that
can only wait so long hears back in time.

A caller waits for every try, not only for the one that worked. So an answer's `seconds`
run from the first try to the answer, and `attempts` says how many it took.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self

import httpx2

from trustlayer import __version__

GEMINI_API = "https://generativelanguage.googleapis.com"
OLLAMA_API = "http://127.0.0.1:11434"
KEY_VARIABLE = "GEMINI_API_KEY"
# The Gemma models the Gemini API hosts (2026-12). Smaller sizes run only locally, in Ollama.
GEMMA_MODELS = ("gemma-4-26b-a4b-it", "gemma-4-31b-it")
DEFAULT_MODEL = GEMMA_MODELS[0]  # a mixture of experts with 4B parameters active

TIMEOUT = 30.0  # seconds one attempt may take
RETRIES = 7  # attempts after the first
# Seconds before the first retry, and the most between two; the wait doubles each time.
BACKOFF = (0.25, 1.0)  # after a failure on Google's side, or none at all from it
LIMITED_BACKOFF = (1.0, 30.0)  # after a rate limit that doesn't say how long to wait
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
THINKING = {"minimal": "MINIMAL", "low": "LOW", "medium": "MEDIUM", "high": "HIGH"}

Sleep = Callable[[float], Awaitable[None]]
Clock = Callable[[], float]
Random = Callable[[], float]


class ModelError(Exception):
    """A model couldn't answer. The message never holds the API key. `attempts` is how many
    tries were made."""

    attempts = 1


class NoKey(ModelError):
    """The Gemini API key isn't set."""


class Refused(ModelError):
    """The API refused the request, and asking again won't help: a 400, 401, 402, 403
    or 404, such as a bad key, a project that isn't eligible, or an unknown model."""

    def __init__(self, message: str, status: int, reason: str) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason


class RateLimited(ModelError):
    """A rate limit was hit and didn't clear in time. `daily` means a quota per day, which
    clears only at midnight Pacific time; `retry_after` is the wait the API asked for."""

    def __init__(self, message: str, retry_after: float | None, daily: bool) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.daily = daily


class Unavailable(ModelError):
    """No answer through every retry: timeouts, network failures or server errors."""


@dataclass(frozen=True, slots=True)
class Prompt:
    system: str
    user: str
    max_tokens: int = 64
    temperature: float = 0.0
    # "minimal", "low", "medium" or "high"; None leaves it to the model.
    thinking: str | None = "minimal"
    json: bool = False  # ask for a JSON answer

    def __post_init__(self) -> None:
        if self.thinking is not None and self.thinking not in THINKING:
            raise ValueError(f"thinking must be one of {', '.join(THINKING)}, or None")


@dataclass(frozen=True, slots=True)
class Reply:
    text: str  # the answer, without the model's thoughts
    model: str  # the model version that answered, when the API says
    finish: str  # why it stopped, such as STOP or MAX_TOKENS; "blocked: ..." when refused
    input_tokens: int
    output_tokens: int
    thought_tokens: int
    seconds: float  # from the first attempt to the answer, retries and their waits included
    attempts: int  # 1, plus any retries


@dataclass(frozen=True, slots=True)
class Function:
    """A tool the model may ask to call: its name, what it does, and its arguments as a
    JSON schema."""

    name: str
    description: str
    parameters: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class FunctionCall:
    """A call the model asks for. `id` is the API's, when it gives one: the answer must
    carry it back."""

    name: str
    args: Mapping[str, Any]
    id: str = ""


@dataclass(frozen=True, slots=True)
class Turn:
    """The model's answer in a conversation with tools. `content` is that answer as the
    API sent it, to go back into the conversation unchanged; `calls` are the calls it asks
    for, in order, and `text` what it says, without its thoughts."""

    content: Mapping[str, Any]
    text: str
    calls: tuple[FunctionCall, ...]
    finish: str
    input_tokens: int
    output_tokens: int
    thought_tokens: int
    seconds: float
    attempts: int


@dataclass(frozen=True, slots=True)
class ModelInfo:
    name: str  # the id to call, such as gemma-4-26b-a4b-it
    display: str
    input_limit: int
    output_limit: int
    methods: tuple[str, ...]


class Backend(Protocol):
    name: str
    model: str

    async def generate(self, prompt: Prompt, deadline: float | None = None) -> Reply: ...

    async def aclose(self) -> None: ...


class _Http:
    """What both backends share: the HTTP client, the clock, the waits, and the retries."""

    def __init__(
        self,
        base: str,
        http: httpx2.AsyncClient | None,
        timeout: float,
        retries: int,
        sleep: Sleep,
        clock: Clock,
        rng: Random,
    ) -> None:
        self.base = base.rstrip("/")
        self._http = http
        self._owned = http is None
        self.timeout = timeout
        self.retries = retries
        self.sleep = sleep
        self.clock = clock
        self.rng = rng
        self.failures: Counter[str] = Counter()  # attempts that failed, by what went wrong

    def client(self) -> httpx2.AsyncClient:
        if self._http is None:
            self._http = httpx2.AsyncClient(headers={"user-agent": f"trustlayer/{__version__}"})
        return self._http

    async def aclose(self) -> None:
        if self._owned and self._http is not None:
            await self._http.aclose()
            self._http = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def call(
        self,
        method: str,
        path: str,
        what: str,
        headers: Mapping[str, str],
        body: object | None = None,
        deadline: float | None = None,
        secret: str = "",
    ) -> tuple[Any, int, float]:
        """The JSON answer, the number of attempts it took, and the seconds since the first
        one. `deadline` is a time on `clock` by which everything, waits included, must end."""
        attempt = 0
        started = self.clock()
        while True:
            attempt += 1
            limit = self.timeout
            if deadline is not None:
                limit = min(limit, deadline - self.clock())
                if limit <= 0:
                    raise Unavailable(f"{what} ran out of time before attempt {attempt}.")
            wait: float | None = None
            try:
                async with asyncio.timeout(limit):  # the whole attempt, not each read
                    response = await self.client().request(
                        method, self.base + path, headers=dict(headers), json=body, timeout=limit
                    )
            except (TimeoutError, httpx2.TimeoutException):
                failure: ModelError = Unavailable(f"{what} got no answer within {limit:.0f} s.")
                self.failures["no answer in time"] += 1
            except httpx2.TransportError as error:
                failure = Unavailable(f"{what} couldn't reach {self.base}: {type(error).__name__}.")
                self.failures[type(error).__name__] += 1
            else:
                if response.status_code < 300:
                    return _json(response, what), attempt, self.clock() - started
                failure, wait = _failure(response, what, secret)
                self.failures[str(response.status_code)] += 1
            failure.attempts = attempt
            if isinstance(failure, Refused) or attempt > self.retries:
                raise failure
            if isinstance(failure, RateLimited) and failure.daily:
                raise failure
            if wait is None:
                first, most = LIMITED_BACKOFF if isinstance(failure, RateLimited) else BACKOFF
                wait = min(most, first * 2 ** (attempt - 1)) * (0.5 + self.rng())
            if deadline is not None and self.clock() + wait >= deadline:
                raise failure
            await self.sleep(wait)


class GeminiBackend(_Http):
    """Gemma, or another model, through Google's Gemini API."""

    name = "gemini"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        key: str | None = None,
        base: str = GEMINI_API,
        http: httpx2.AsyncClient | None = None,
        timeout: float = TIMEOUT,
        retries: int = RETRIES,
        sleep: Sleep = asyncio.sleep,
        clock: Clock = time.monotonic,
        rng: Random = random.random,
    ) -> None:
        super().__init__(base, http, timeout, retries, sleep, clock, rng)
        self.model = model
        self._key = os.environ.get(KEY_VARIABLE, "") if key is None else key

    def __repr__(self) -> str:
        state = "set" if self._key else "missing"
        return f"GeminiBackend(model={self.model!r}, base={self.base!r}, key={state})"

    @property
    def has_key(self) -> bool:
        return bool(self._key)

    async def generate(self, prompt: Prompt, deadline: float | None = None) -> Reply:
        data, attempts, seconds = await self.call(
            "POST",
            f"/v1beta/models/{self.model}:generateContent",
            self.model,
            self._headers(),
            gemini_body(prompt),
            deadline,
            self._key,
        )
        return parse_gemini(data, self.model, attempts, seconds)

    async def converse(
        self,
        system: str,
        contents: Sequence[Mapping[str, Any]],
        functions: Sequence[Function],
        *,
        max_tokens: int = 1024,
        thinking: str | None = "minimal",
        deadline: float | None = None,
    ) -> Turn:
        """The model's next turn in a conversation where it may call `functions`. `contents`
        is the conversation so far in the API's own shape: the user's turns, the model's
        turns as they came, and the function responses (`function_responses`)."""
        body = conversation_body(
            system, contents, functions, max_tokens=max_tokens, thinking=thinking
        )
        data, attempts, seconds = await self.call(
            "POST",
            f"/v1beta/models/{self.model}:generateContent",
            self.model,
            self._headers(),
            body,
            deadline,
            self._key,
        )
        return parse_turn(data, attempts, seconds)

    async def stream(self, prompt: Prompt) -> AsyncIterator[str]:
        """The answer in pieces as the model writes them, as server-sent events. A stream
        isn't retried: once text has arrived, starting over would repeat it."""
        url = f"{self.base}/v1beta/models/{self.model}:streamGenerateContent?alt=sse"
        request = self.client().stream(
            "POST", url, headers=self._headers(), json=gemini_body(prompt), timeout=self.timeout
        )
        async with request as response:
            if response.status_code >= 300:
                await response.aread()
                raise _failure(response, self.model, self._key)[0]
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                for text in _texts(json.loads(line[5:].strip())):
                    yield text

    async def models(self) -> list[ModelInfo]:
        """Every model the key can call, from the API's own list."""
        found: list[ModelInfo] = []
        token = ""
        while True:
            path = "/v1beta/models?pageSize=1000" + (f"&pageToken={token}" if token else "")
            data, _, _ = await self.call(
                "GET", path, "the model list", self._headers(), None, None, self._key
            )
            for entry in data.get("models") or []:
                found.append(
                    ModelInfo(
                        name=str(entry.get("name", "")).removeprefix("models/"),
                        display=str(entry.get("displayName", "")),
                        input_limit=int(entry.get("inputTokenLimit") or 0),
                        output_limit=int(entry.get("outputTokenLimit") or 0),
                        methods=tuple(entry.get("supportedGenerationMethods") or ()),
                    )
                )
            token = data.get("nextPageToken") or ""
            if not token:
                return found

    def _headers(self) -> dict[str, str]:
        if not self._key:
            raise NoKey(
                f"{KEY_VARIABLE} isn't set. Put the key in .env as {KEY_VARIABLE}=… "
                "(git ignores that file), or export it in the shell."
            )
        return {"x-goog-api-key": self._key}


class OllamaBackend(_Http):
    """A model running on this computer through Ollama. Its default address answers only
    locally, so nothing leaves the machine."""

    name = "ollama"

    def __init__(
        self,
        model: str,
        *,
        base: str = OLLAMA_API,
        http: httpx2.AsyncClient | None = None,
        timeout: float = TIMEOUT,
        retries: int = 1,
        sleep: Sleep = asyncio.sleep,
        clock: Clock = time.monotonic,
        rng: Random = random.random,
    ) -> None:
        super().__init__(base, http, timeout, retries, sleep, clock, rng)
        self.model = model

    def __repr__(self) -> str:
        return f"OllamaBackend(model={self.model!r}, base={self.base!r})"

    async def generate(self, prompt: Prompt, deadline: float | None = None) -> Reply:
        messages = [{"role": "user", "content": prompt.user}]
        if prompt.system:
            messages.insert(0, {"role": "system", "content": prompt.system})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": prompt.temperature, "num_predict": prompt.max_tokens},
        }
        if prompt.thinking is not None:
            body["think"] = prompt.thinking != "minimal"
        if prompt.json:
            body["format"] = "json"
        data, attempts, seconds = await self.call(
            "POST", "/api/chat", self.model, {}, body, deadline
        )
        message = data.get("message") or {}
        return Reply(
            text=str(message.get("content", "")).strip(),
            model=str(data.get("model") or self.model),
            finish=str(data.get("done_reason", "")),
            input_tokens=int(data.get("prompt_eval_count") or 0),
            output_tokens=int(data.get("eval_count") or 0),
            thought_tokens=0,
            seconds=seconds,
            attempts=attempts,
        )


def backend(spec: str, **options: Any) -> GeminiBackend | OllamaBackend:
    """A backend from a name like "gemini:gemma-4-26b-a4b-it" or "ollama:gemma4:e4b"."""
    kind, _, model = spec.partition(":")
    if kind == "gemini":
        return GeminiBackend(model or DEFAULT_MODEL, **options)
    if kind == "ollama" and model:
        return OllamaBackend(model, **options)
    raise ValueError(f"{spec!r} isn't a model: use gemini:<model> or ollama:<model>")


def gemini_body(prompt: Prompt) -> dict[str, Any]:
    """The request body for generateContent."""
    config: dict[str, Any] = {
        "maxOutputTokens": prompt.max_tokens,
        "temperature": prompt.temperature,
    }
    if prompt.thinking is not None:
        config["thinkingConfig"] = {"thinkingLevel": THINKING[prompt.thinking]}
    if prompt.json:
        config["responseMimeType"] = "application/json"
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt.user}]}],
        "generationConfig": config,
    }
    if prompt.system:
        body["systemInstruction"] = {"parts": [{"text": prompt.system}]}
    return body


def parse_gemini(data: Mapping[str, Any], model: str, attempts: int, seconds: float) -> Reply:
    """A Reply from generateContent's answer. A prompt the API blocked comes back with no
    text, and its reason in `finish`."""
    usage = data.get("usageMetadata") or {}
    candidates = data.get("candidates") or []
    finish = str(candidates[0].get("finishReason", "")) if candidates else ""
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason") or "no answer"
        finish = f"blocked: {reason}"
    return Reply(
        text="".join(_texts(data)).strip(),
        model=str(data.get("modelVersion") or model),
        finish=finish,
        input_tokens=int(usage.get("promptTokenCount") or 0),
        output_tokens=int(usage.get("candidatesTokenCount") or 0),
        thought_tokens=int(usage.get("thoughtsTokenCount") or 0),
        seconds=seconds,
        attempts=attempts,
    )


def conversation_body(
    system: str,
    contents: Sequence[Mapping[str, Any]],
    functions: Sequence[Function],
    *,
    max_tokens: int,
    thinking: str | None,
) -> dict[str, Any]:
    """The request body for a turn of a conversation with tools."""
    config: dict[str, Any] = {"maxOutputTokens": max_tokens, "temperature": 0.0}
    if thinking is not None:
        config["thinkingConfig"] = {"thinkingLevel": THINKING[thinking]}
    body: dict[str, Any] = {"contents": list(contents), "generationConfig": config}
    if functions:
        declarations = []
        for function in functions:
            declared: dict[str, Any] = {"name": function.name, "description": function.description}
            if (function.parameters or {}).get("properties"):  # a tool with no arguments has none
                declared["parameters"] = gemini_schema(function.parameters)
            declarations.append(declared)
        body["tools"] = [{"functionDeclarations": declarations}]
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    return body


def gemini_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """A JSON schema in the Gemini API's own form: the type in capitals, and only the keys
    it reads."""
    kind = str(schema.get("type") or "object").upper()
    found: dict[str, Any] = {"type": kind}
    if schema.get("description"):
        found["description"] = str(schema["description"])
    if schema.get("enum"):
        found["enum"] = [str(value) for value in schema["enum"]]
    if kind == "OBJECT":
        properties = schema.get("properties") or {}
        found["properties"] = {name: gemini_schema(value) for name, value in properties.items()}
        if schema.get("required"):
            found["required"] = [str(name) for name in schema["required"]]
    elif kind == "ARRAY" and schema.get("items"):
        found["items"] = gemini_schema(schema["items"])
    return found


def parse_turn(data: Mapping[str, Any], attempts: int, seconds: float) -> Turn:
    """A Turn from generateContent's answer. A prompt the API blocked comes back with no
    content, and its reason in `finish`."""
    usage = data.get("usageMetadata") or {}
    tokens = (
        int(usage.get("promptTokenCount") or 0),
        int(usage.get("candidatesTokenCount") or 0),
        int(usage.get("thoughtsTokenCount") or 0),
    )
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason") or "no answer"
        empty = {"role": "model", "parts": []}
        return Turn(empty, "", (), f"blocked: {reason}", *tokens, seconds, attempts)
    content = {"role": "model", **(candidates[0].get("content") or {})}
    parts = content.get("parts") or []
    calls = tuple(
        FunctionCall(
            str(call.get("name", "")), dict(call.get("args") or {}), str(call.get("id") or "")
        )
        for call in (part.get("functionCall") for part in parts)
        if call
    )
    text = "".join(
        str(part.get("text", "")) for part in parts if part.get("text") and not part.get("thought")
    )
    finish = str(candidates[0].get("finishReason", ""))
    return Turn(content, text.strip(), calls, finish, *tokens, seconds, attempts)


def function_responses(answers: Sequence[tuple[FunctionCall, str, bool]]) -> dict[str, Any]:
    """The turn that answers a model turn's calls, one part each, in order: the call's name,
    its id when it had one, and what came back, or the error when it didn't run."""
    parts = []
    for call, text, ran in answers:
        response: dict[str, Any] = {
            "name": call.name,
            "response": {"result": text} if ran else {"error": text},
        }
        if call.id:
            response["id"] = call.id
        parts.append({"functionResponse": response})
    return {"role": "user", "parts": parts}


def _texts(data: Mapping[str, Any]) -> list[str]:
    """The first candidate's text parts, leaving out the model's thoughts."""
    candidates = data.get("candidates") or []
    if not candidates:
        return []
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return [
        str(part.get("text", "")) for part in parts if part.get("text") and not part.get("thought")
    ]


def failed_attempts(*backends: Backend) -> str:
    """What went wrong with the attempts that failed, for the end of a command's run: "31
    attempts failed on the way (503: 29, 500: 2).", or "" when none did."""
    failures: Counter[str] = Counter()
    for found in backends:
        failures.update(getattr(found, "failures", {}))  # a stand-in has none
    if not failures:
        return ""
    kinds = ", ".join(f"{kind}: {count}" for kind, count in failures.most_common())
    count = sum(failures.values())
    return f"{count} attempt{'s' * (count > 1)} failed on the way ({kinds})."


def _json(response: httpx2.Response, what: str) -> Any:
    try:
        return response.json()
    except ValueError:
        raise Unavailable(f"{what} answered with something that isn't JSON.") from None


def _failure(response: httpx2.Response, what: str, secret: str) -> tuple[ModelError, float | None]:
    """The error a failed answer means, and how long the API asked to wait, if it did."""
    status = response.status_code
    error = _error_body(response)
    reason = str(error.get("status") or response.reason_phrase or status)
    message = _scrub(str(error.get("message") or response.text or "").strip(), secret)
    detail = f"{status} {reason}" + (f": {_clip(message)}" if message else "")
    if status == 429:
        wait = _retry_delay(error, response.headers.get("retry-after"))
        daily = _daily(error)
        where = " for the day" if daily else ""
        return RateLimited(f"{what} hit a rate limit{where} ({detail}).", wait, daily), wait
    if status in RETRY_STATUSES:
        return Unavailable(f"{what} failed ({detail})."), None
    return Refused(f"{what} was refused ({detail}).", status, reason), None


def _error_body(response: httpx2.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        return {}
    error = data.get("error") if isinstance(data, dict) else None
    return error if isinstance(error, dict) else {}


_SECONDS = re.compile(r"^(\d+(?:\.\d+)?)s$")


def _retry_delay(error: Mapping[str, Any], header: str | None) -> float | None:
    """The wait a 429 asks for: RetryInfo's retryDelay (like "17s"), or Retry-After."""
    for detail in error.get("details") or []:
        if str(detail.get("@type", "")).endswith("google.rpc.RetryInfo"):
            found = _SECONDS.match(str(detail.get("retryDelay", "")))
            if found:
                return float(found.group(1))
    if header and header.strip().isdigit():
        return float(header.strip())
    return None


def _daily(error: Mapping[str, Any]) -> bool:
    """Whether a 429 is for a quota per day, from QuotaFailure's quota ids."""
    for detail in error.get("details") or []:
        if not str(detail.get("@type", "")).endswith("google.rpc.QuotaFailure"):
            continue
        for violation in detail.get("violations") or []:
            quota = f"{violation.get('quotaId', '')} {violation.get('quotaMetric', '')}"
            if "PerDay" in quota or "per_day" in quota:
                return True
    return False


def _scrub(text: str, secret: str) -> str:
    return text.replace(secret, "[the key]") if secret else text


def _clip(text: str, limit: int = 300) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"
