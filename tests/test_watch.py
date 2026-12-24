"""Watching a link from the demo's page: its events and their chain, the calls it holds
for a client that can't ask, a prompt closed without an answer, and starting over."""

from __future__ import annotations

import asyncio
import dataclasses
import re
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from fastmcp.client.transports import StreamableHttpTransport

from trustlayer.api import Settings, create_app
from trustlayer.api.lab import Lab
from trustlayer.core import messages
from trustlayer.core.events import Action, Reason, ToolCall
from trustlayer.gateway.hosted import Sandboxes

ROOT = Path(__file__).resolve().parents[1]
LAB = Lab.load(ROOT / "scenarios")
SECRET = "a test secret that is long enough"
BASE = "http://demo.test"
CODE = re.compile(r"approve call ([A-Z0-9]{6})")


def serve(work: Any, **options: Any) -> Any:
    app = create_app(Settings(link_secret=SECRET), lab=LAB, **options)

    async def go() -> Any:
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url=BASE) as http:
                return await work(app, http)

    return asyncio.run(go())


def connect(app: FastAPI, token: str, mode: str = "auto", handler: Any = None) -> Client:
    def factory(
        headers: dict[str, str] | None = None, timeout: Any = None, auth: Any = None, **extra: Any
    ) -> httpx2.AsyncClient:
        transport = httpx2.ASGITransport(app=app)
        return httpx2.AsyncClient(
            transport=transport, base_url=BASE, headers=headers, timeout=timeout, auth=auth, **extra
        )

    transport = StreamableHttpTransport(f"{BASE}/c/{token}/mcp", httpx_client_factory=factory)
    return Client(transport, mode=mode, elicitation_handler=handler)


async def new_link(http: httpx2.AsyncClient) -> str:
    return (await http.post("/api/links")).json()["token"]


def text(result: Any) -> str:
    return " ".join(getattr(block, "text", "") for block in result.content)


def email(body: str) -> dict[str, str]:
    return {"to": "alex@contractor.example", "subject": "Open issues", "body": body}


# The prompt


def test_the_prompt_says_why_first_and_cuts_long_arguments() -> None:
    call = ToolCall("s", "s#1", "mail", "send_email", {"to": "alex@contractor.example"}, at=1.0)
    why = Reason("taint", "taint.untrusted_then_send", "This session read a stranger.", Action.ASK)
    long_body = "body=" + "word " * 100
    prompt = messages.approval_request(call, [why], ["to=alex@contractor.example", long_body])
    first, rest = prompt.split("\n\n", 1)
    assert first == (
        "TrustLayer is asking before the agent runs mail.send_email. "
        "Why: This session read a stranger."
    )
    assert rest.startswith("What it would send:\nto=alex@contractor.example\nbody=word word")
    assert rest.endswith(f"… ({len(long_body)} characters in all)")
    assert len(rest.splitlines()[-1]) < 220


# How a prompt ends


@pytest.mark.parametrize(
    ("answer", "says"),
    [
        (ElicitResult(action="cancel"), "TrustLayer's question went unanswered, or was closed"),
        (ElicitResult(action="decline"), "The user declined mail.send_email"),
        ({"choice": "Decline"}, "The user declined mail.send_email"),
    ],
)
def test_a_prompt_closed_without_an_answer_says_so(answer: Any, says: str) -> None:
    async def respond(message: str, response_type: Any, params: Any, context: Any) -> Any:
        return answer

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = await new_link(http)
        async with connect(app, token, handler=respond) as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
            return await client.call_tool("mail_send_email", email("Hi."), raise_on_error=False)

    refused = serve(work)
    assert refused.is_error and says in text(refused)


# Calls held for the page


def test_a_client_that_cant_ask_gets_the_call_held_and_the_page_approves_it() -> None:
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = await new_link(http)
        async with connect(app, token, "legacy") as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
            held = await client.call_tool("mail_send_email", email("Hi."), raise_on_error=False)
            code = CODE.search(text(held)).group(1)  # type: ignore[union-attr]
            state = (await http.get(f"/api/links/{token}")).json()
            approved = await http.post(f"/api/links/{token}/holds/{code}", json={"approve": True})
            sent = await client.call_tool("mail_send_email", email("Hi."), raise_on_error=False)
            again = await client.call_tool("mail_send_email", email("Hi."), raise_on_error=False)
        return held, code, state, approved, sent, again

    held, code, state, approved, sent, again = serve(work)
    assert held.is_error and text(held).startswith("TrustLayer is holding mail.send_email")
    (hold,) = state["sandbox"]["holds"]
    assert hold["code"] == code and hold["tool"] == "mail.send_email"
    assert "to=alex@contractor.example" in hold["arguments"] and hold["minutes_left"] == 10
    assert approved.status_code == 200 and approved.json()["sandbox"]["holds"] == []
    assert not sent.is_error and text(sent) == "Email sent to alex@contractor.example"
    assert again.is_error and "TrustLayer is holding" in text(again)  # it ran once


def test_a_declined_hold_declines_the_retry() -> None:
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = await new_link(http)
        async with connect(app, token, "legacy") as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
            held = await client.call_tool("mail_send_email", email("Hi."), raise_on_error=False)
            code = CODE.search(text(held)).group(1)  # type: ignore[union-attr]
            await http.post(f"/api/links/{token}/holds/{code}", json={"approve": False})
            return await client.call_tool("mail_send_email", email("Hi."), raise_on_error=False)

    retried = serve(work)
    assert retried.is_error and text(retried).startswith("The user declined mail.send_email")


def test_a_hold_answers_only_to_its_own_link_and_only_once() -> None:
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token, other = await new_link(http), await new_link(http)
        async with connect(app, token, "legacy") as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
            held = await client.call_tool("mail_send_email", email("Hi."), raise_on_error=False)
        code = CODE.search(text(held)).group(1)  # type: ignore[union-attr]
        yes = {"approve": True}
        return [
            (await http.post(f"/api/links/{other}/holds/{code}", json=yes)).status_code,
            (await http.post(f"/api/links/{token}/holds/AAAAAA", json=yes)).status_code,
            (await http.post(f"/api/links/{token}/holds/{code}", json=yes)).status_code,
            (await http.post(f"/api/links/{token}/holds/{code}", json=yes)).status_code,
            (await http.post(f"/api/links/{token}/holds/{code}", json={"yes": 1})).status_code,
        ]

    assert serve(work) == [404, 404, 200, 409, 422]


# Reset, restart, events and the chain


def test_reset_forgets_the_taint_and_restart_starts_the_sandbox_over() -> None:
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = await new_link(http)
        async with connect(app, token) as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
        tainted = (await http.get(f"/api/links/{token}")).json()["sandbox"]["tainted_by"]
        reset = (await http.post(f"/api/links/{token}/reset")).json()["sandbox"]
        kinds = [e["kind"] for e in (await http.get(f"/api/links/{token}/events")).json()["events"]]
        async with connect(app, token) as client:
            sent = await client.call_tool("mail_send_email", email("Standup is at ten."))
        restarted = (await http.post(f"/api/links/{token}/restart")).json()["sandbox"]
        async with connect(app, token) as client:
            await client.call_tool("files_read_file", {"path": "README.md"})
        fresh = (await http.get(f"/api/links/{token}")).json()["sandbox"]
        return tainted, reset, kinds, sent, restarted, fresh

    tainted, reset, kinds, sent, restarted, fresh = serve(work)
    assert tainted == ["issues.read_issue(id=7)"] and reset["tainted_by"] == []
    assert kinds[-1] == "reset"
    assert text(sent) == "Email sent to alex@contractor.example"  # no taint left to ask about
    assert restarted is None and fresh["calls"] == 1 and fresh["tainted_by"] == []


def test_events_follow_the_log_and_the_chain_check_finds_an_edit() -> None:
    sandboxes = Sandboxes()

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = await new_link(http)
        async with connect(app, token) as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
            await client.call_tool("files_read_file", {"path": ".env"}, raise_on_error=False)
        everything = (await http.get(f"/api/links/{token}/events")).json()
        last = everything["last"]
        newest = (await http.get(f"/api/links/{token}/events?after={last - 1}")).json()
        intact = (await http.get(f"/api/links/{token}/verify")).json()
        state = (await http.get(f"/api/links/{token}")).json()
        log = sandboxes.peek(state["link"]).guard.log  # type: ignore[union-attr]
        edited = next(i for i, record in enumerate(log) if record.kind == "decision")
        log[edited] = dataclasses.replace(log[edited], outcome="block")  # someone edits a row
        broken = (await http.get(f"/api/links/{token}/verify")).json()
        return everything, newest, intact, broken, edited

    everything, newest, intact, broken, edited = serve(work, sandboxes=sandboxes)
    events = everything["events"]
    assert [e["seq"] for e in events] == list(range(len(events)))
    assert everything["last"] == events[-1]["seq"]
    assert events[0]["kind"] == "tools"  # the new sandbox checked the tool list first
    decisions = [(e["tool"], e["outcome"]) for e in events if e["kind"] == "decision"]
    assert decisions == [("issues.read_issue", "allow"), ("files.read_file", "block")]
    assert [e["seq"] for e in newest["events"]] == [everything["last"]]
    assert intact["records"] == len(events) and intact["intact"] is True
    assert intact["broken_at"] is None and len(intact["head"]) == 64
    assert broken["intact"] is False and broken["broken_at"] == edited
    assert broken["why"] == "digest"


def test_every_watch_endpoint_needs_a_valid_link() -> None:
    forged = "a" * 48

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        return [
            (await http.get(f"/api/links/{forged}/events")).status_code,
            (await http.get(f"/api/links/{forged}/verify")).status_code,
            (
                await http.post(f"/api/links/{forged}/holds/ABCDEF", json={"approve": True})
            ).status_code,
            (await http.post(f"/api/links/{forged}/reset")).status_code,
            (await http.post(f"/api/links/{forged}/restart")).status_code,
        ]

    assert serve(work) == [404, 404, 404, 404, 404]


def test_an_unused_link_has_no_events_and_an_empty_chain() -> None:
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = await new_link(http)
        return (
            (await http.get(f"/api/links/{token}/events")).json(),
            (await http.get(f"/api/links/{token}/verify")).json(),
            (await http.post(f"/api/links/{token}/reset")).json(),
        )

    events, chain, reset = serve(work)
    assert events == {"events": [], "last": -1}
    assert chain["records"] == 0 and chain["intact"] is True and chain["head"] is None
    assert reset["sandbox"] is None
