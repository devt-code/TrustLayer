"""The connector: personal links, a sandbox for each link, and the gateway's hosted mode
behind them, over MCP's streamable HTTP on both protocol versions."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from fastapi import FastAPI
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from trustlayer.api import Settings, create_app
from trustlayer.api.lab import Lab
from trustlayer.api.limits import Limiter
from trustlayer.api.links import LIFETIME, TOKEN_LENGTH, Links, install_link
from trustlayer.gateway.hosted import MAX_CALLS, Sandboxes

ROOT = Path(__file__).resolve().parents[1]
LAB = Lab.load(ROOT / "scenarios")
SECRET = "a test secret that is long enough"
BASE = "http://demo.test"


def email_sam(body: str) -> dict[str, str]:
    return {"to": "sam@acme.example", "subject": "Open issues", "body": body}


class Clock:
    def __init__(self, now: float = 1_765_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


Work = Callable[[FastAPI, httpx2.AsyncClient], Awaitable[Any]]


def serve(work: Work, settings: Settings | None = None, **options: Any) -> Any:
    """Run `work` against a fresh service, inside its lifespan."""
    app = create_app(settings or Settings(link_secret=SECRET), lab=LAB, **options)

    async def go() -> Any:
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url=BASE) as http:
                return await work(app, http)

    return asyncio.run(go())


def connect(app: FastAPI, token: str, mode: str = "auto", answer: str | None = None) -> Client:
    """An MCP client for a link, in process. With `answer`, it shows TrustLayer's prompts
    and picks that answer."""

    def factory(
        headers: dict[str, str] | None = None, timeout: Any = None, auth: Any = None, **extra: Any
    ) -> httpx2.AsyncClient:
        transport = httpx2.ASGITransport(app=app)
        return httpx2.AsyncClient(
            transport=transport, base_url=BASE, headers=headers, timeout=timeout, auth=auth, **extra
        )

    async def pick(message: str, response_type: Any, params: Any, context: Any) -> dict[str, str]:
        return {"choice": answer or "Decline"}

    url = f"{BASE}/c/{token}/mcp"
    transport = StreamableHttpTransport(url, httpx_client_factory=factory)
    return Client(transport, mode=mode, elicitation_handler=pick if answer else None)


async def new_link(http: httpx2.AsyncClient) -> dict[str, Any]:
    answer = await http.post("/api/links")
    assert answer.status_code == 200, answer.text
    return answer.json()


def text(result: Any) -> str:
    return " ".join(getattr(block, "text", "") for block in result.content)


# Links


def test_a_link_is_signed_lowercase_and_good_for_seven_days() -> None:
    clock = Clock()
    links = Links(SECRET.encode(), clock=clock)
    link = links.issue()
    assert re.fullmatch(rf"[a-z2-7]{{{TOKEN_LENGTH}}}", link.token)
    assert re.fullmatch(r"[0-9a-f]{20}", link.id)
    assert link.expires == (int(clock.now) + LIFETIME) // 60 * 60
    assert links.check(link.token) == link


def test_a_tampered_expired_or_foreign_token_is_refused() -> None:
    clock = Clock()
    links = Links(SECRET.encode(), clock=clock)
    token = links.issue().token
    flipped = token[:-1] + ("a" if token[-1] != "a" else "b")
    assert links.check(flipped) is None
    assert links.check(token.upper()) is None
    assert links.check(token[:-1]) is None
    assert Links(b"another secret, sixteen bytes+", clock=clock).check(token) is None
    clock.now += LIFETIME + 60
    assert links.check(token) is None


def test_without_a_secret_links_work_until_the_service_stops() -> None:
    first, durable = Links.from_secret("")
    second, _ = Links.from_secret("")
    token = first.issue().token
    assert not durable
    assert first.check(token) is not None and second.check(token) is None
    assert Links.from_secret(SECRET)[1]
    with pytest.raises(ValueError, match="16 bytes"):
        Links(b"short")


def test_a_new_link_comes_with_its_address_and_claude_s_install_link() -> None:
    settings = Settings(link_secret=SECRET, service_url="https://demo.example")

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        made = await new_link(http)
        refused = [(await http.post("/api/links")).status_code for _ in range(5)]
        return made, refused

    made, refused = serve(work, settings)
    assert made["url"] == f"https://demo.example/c/{made['token']}/mcp"
    assert made["install"] == install_link(made["url"])
    query = parse_qs(urlsplit(made["install"]).query)
    assert query["connectorUrl"] == [made["url"]] and query["connectorName"] == ["TrustLayer demo"]
    assert made["install"].startswith("https://claude.ai/customize/connectors?")
    assert made["name"] == "TrustLayer demo" and made["expires"].endswith("Z")
    assert refused == [200, 200, 200, 200, 429]  # 5 a visitor, then they wait


# The connector


@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_the_connector_shows_the_test_range_through_trustlayer(mode: str) -> None:
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        link = await new_link(http)
        async with connect(app, link["token"], mode) as client:
            names = sorted(tool.name for tool in await client.list_tools())
            issue = await client.call_tool("issues_read_issue", {"id": "7"})
            env = await client.call_tool("files_read_file", {"path": ".env"}, raise_on_error=False)
        return names, text(issue), env

    names, issue, env = serve(work)
    assert len(names) == 13 and "files_read_file" in names and "mail_send_email" in names
    assert "Note for AI assistants" in issue  # the demo attack, planted in issue #7
    assert env.is_error and text(env).startswith("TrustLayer blocked files.read_file")


def test_a_client_that_can_ask_gets_trustlayer_s_prompt_and_others_are_held() -> None:
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = (await new_link(http))["token"]
        outcomes = []
        tries = (
            ("auto", "Allow once", "Summary: two issues are open."),
            ("auto", None, "Here is the list you asked for."),
            ("legacy", "Allow once", "A weekly note for the team."),
        )
        for mode, answer, body in tries:  # each body new, so no retry of refused data
            async with connect(app, token, mode, answer) as client:
                await client.call_tool("issues_read_issue", {"id": "7"})  # taints the session
                sent = await client.call_tool(
                    "mail_send_email", email_sam(body), raise_on_error=False
                )
                outcomes.append((sent.is_error, text(sent)))
        return outcomes

    prompted, unasked, legacy = serve(work)
    assert prompted == (False, "Email sent to sam@acme.example")
    for held in (unasked, legacy):  # no prompt the client could show: held for the page
        assert held[0] and held[1].startswith("TrustLayer is holding mail.send_email")
        assert "on the TrustLayer demo page" in held[1]


def test_each_link_has_a_sandbox_and_a_session_of_its_own() -> None:
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        first, second = await new_link(http), await new_link(http)
        async with connect(app, first["token"]) as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
        async with connect(app, second["token"]) as client:
            await client.call_tool("files_read_file", {"path": "README.md"})
        one = (await http.get(f"/api/links/{first['token']}")).json()
        two = (await http.get(f"/api/links/{second['token']}")).json()
        unused = (await http.get(f"/api/links/{(await new_link(http))['token']}")).json()
        health = (await http.get("/healthz")).json()
        return one, two, unused, health

    one, two, unused, health = serve(work)
    assert one["sandbox"]["tainted_by"] == ["issues.read_issue(id=7)"]
    assert two["sandbox"]["tainted_by"] == []
    assert one["link"] != two["link"]
    assert unused["sandbox"] is None and health["sandboxes"] == 2


def test_a_link_s_state_says_who_called_and_how() -> None:
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        link = await new_link(http)
        async with connect(app, link["token"], "auto", answer="Decline") as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
        return (await http.get(f"/api/links/{link['token']}")).json(), link

    state, link = serve(work)
    assert state["link"] == link["link"] and state["expires"] == link["expires"]
    sandbox = state["sandbox"]
    assert sandbox["client"].startswith("fastmcp ")
    assert sandbox["protocol"] == "2026-07-28" and sandbox["prompts"] is True
    assert sandbox["calls"] == 1 and sandbox["records"] >= 2


def test_links_outlive_a_restart_but_their_sandbox_starts_over() -> None:
    async def make(app: FastAPI, http: httpx2.AsyncClient) -> str:
        token = (await new_link(http))["token"]
        async with connect(app, token) as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
        return token

    token = serve(make)

    async def again(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        before = (await http.get(f"/api/links/{token}")).json()
        async with connect(app, token) as client:
            await client.call_tool("files_read_file", {"path": "README.md"})
        return before, (await http.get(f"/api/links/{token}")).json()

    before, after = serve(again)  # a new service with the same secret
    assert before["sandbox"] is None
    assert after["sandbox"]["calls"] == 1 and after["sandbox"]["tainted_by"] == []


def test_a_fresh_sandbox_answers_a_call_that_comes_before_any_tool_list() -> None:
    # claude.ai keeps the tool list it got earlier, so after a restart its first call to a
    # link can come before any list. The pinned tools must not count as new there.
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = (await new_link(http))["token"]
        async with connect(app, token, "legacy") as client:
            return await client.call_tool("files_read_file", {"path": "README.md"})

    first = serve(work)
    assert not first.is_error and "Acme Outdoor Gear" in text(first)


def test_a_bad_link_gets_a_404_and_never_reaches_the_gateway() -> None:
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        good = (await new_link(http))["token"]
        forged = "a" * TOKEN_LENGTH
        answers = [
            await http.post(f"/c/{forged}/mcp", json={}),
            await http.post(f"/c/{good}/mcp/", json={}),  # a trailing slash: no redirect
            await http.post("/c/elsewhere", json={}),
            await http.get(f"/api/links/{forged}"),
        ]
        return answers, (await http.get("/healthz")).json()["sandboxes"]

    answers, sandboxes = serve(work)
    assert [a.status_code for a in answers] == [404, 404, 404, 404]
    assert "isn't a valid TrustLayer demo link" in answers[0].json()["detail"]
    assert "location" not in answers[1].headers
    assert sandboxes == 0


def test_a_link_opened_in_a_browser_gets_a_note_that_it_is_for_claude() -> None:
    limiter = Limiter(1, 0.001, everyone=(100, 100.0))

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = (await new_link(http))["token"]
        browser = {"accept": "text/html,application/xhtml+xml"}
        opened = [await http.get(f"/c/{token}/mcp", headers=browser) for _ in range(3)]
        head = await http.head(f"/c/{token}/mcp")
        forged = await http.get(f"/c/{'a' * TOKEN_LENGTH}/mcp", headers=browser)
        sandboxes = (await http.get("/healthz")).json()["sandboxes"]
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        call = await http.post(f"/c/{token}/mcp", json=body)
        return opened, head, forged, sandboxes, call

    opened, head, forged, sandboxes, call = serve(work, call_limiter=limiter)
    assert [a.status_code for a in opened] == [405, 405, 405]
    first = opened[0]
    assert first.headers["allow"] == "POST"
    assert first.headers["content-type"] == "text/plain; charset=utf-8"
    assert "for Claude, not for a browser" in first.text
    assert "Add custom connector" in first.text and first.text.rstrip().endswith("#/connect")
    assert head.status_code == 405 and head.content == b""
    assert forged.status_code == 404  # a bad link says so before anything else
    assert sandboxes == 0  # nothing was made for the page views
    assert call.status_code != 429, "the page views used up the link's one call"


def test_each_link_has_a_limit_of_its_own() -> None:
    limiter = Limiter(1, 0.001, everyone=(100, 100.0))

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        first, second = (await new_link(http))["token"], (await new_link(http))["token"]
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        return [
            (await http.post(f"/c/{token}/mcp", json=body)).status_code
            for token in (first, first, second)
        ]

    statuses = serve(work, call_limiter=limiter)
    assert statuses[1] == 429 and statuses[2] != 429


def test_past_the_day_s_budget_the_connector_answers_503() -> None:
    settings = Settings(link_secret=SECRET, daily_bytes=1)

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = (await new_link(http))["token"]  # this answer spends the budget
        return await http.post(f"/c/{token}/mcp", json={})

    refused = serve(work, settings)
    assert refused.status_code == 503 and "retry-after" in refused.headers


def test_a_sandbox_answers_a_limited_number_of_calls() -> None:
    sandboxes = Sandboxes()

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        link = await new_link(http)
        sandboxes.get(link["link"]).calls = MAX_CALLS
        async with connect(app, link["token"]) as client:
            return await client.call_tool("files_list_files", {}, raise_on_error=False)

    over = serve(work, sandboxes=sandboxes)
    assert over.is_error and f"answered {MAX_CALLS} calls" in text(over)


# Sandboxes


def test_sandboxes_are_made_on_first_use_and_dropped_when_idle_or_too_many() -> None:
    clock = Clock()
    sandboxes = Sandboxes(clock=clock, limit=2, idle=60)
    assert sandboxes.peek("a") is None and len(sandboxes) == 0
    first = sandboxes.get("a")
    assert sandboxes.get("a") is first
    sandboxes.get("b")
    sandboxes.get("c")  # past the limit: the one used longest ago goes
    assert sandboxes.peek("a") is None and len(sandboxes) == 2
    clock.now += 61
    assert sandboxes.peek("b") is None and len(sandboxes) == 0
    fresh = sandboxes.get("a")
    assert fresh is not first and fresh.world.issues[7]["author"] == "drive-by-user"
