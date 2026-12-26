"""Watching a link from the demo's page: its events and their chain, the calls it holds
for a client that can't ask, a prompt closed without an answer, and starting over."""

from __future__ import annotations

import asyncio
import dataclasses
import re
import threading
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from fastmcp.client.transports import StreamableHttpTransport

from trustlayer.api import Settings, create_app
from trustlayer.api.app import (
    EVENT_CHARACTERS,
    HELD_CHARACTERS,
    MAX_LISTED,
    PAGE_CHARACTERS,
    PAGE_EVENTS,
)
from trustlayer.api.lab import Lab
from trustlayer.api.limits import Bill, DailyBudget, Limiter
from trustlayer.api.links import maker_of
from trustlayer.api.middleware import Allowances
from trustlayer.api.workers import QUICK
from trustlayer.core import engine, messages
from trustlayer.core.events import Action, Reason, ToolCall
from trustlayer.core.records import log_reset
from trustlayer.gateway.hosted import Sandboxes
from trustlayer.gateway.state import MAX_WAITING

ROOT = Path(__file__).resolve().parents[1]
LAB = Lab.load(ROOT / "scenarios")
SECRET = "a test secret that is long enough"
BASE = "http://demo.test"
CODE = re.compile(r"approve call ([A-Z0-9]{6})")


def serve(work: Any, settings: Settings | None = None, **options: Any) -> Any:
    app = create_app(settings or Settings(link_secret=SECRET), lab=LAB, **options)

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


async def new_link(http: httpx2.AsyncClient, address: str = "") -> str:
    headers = {"CF-Connecting-IP": address} if address else {}
    return (await http.post("/api/links", headers=headers)).json()["token"]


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


def test_no_text_can_pass_for_a_line_of_the_prompt() -> None:
    """The agent chose the arguments, and a stranger may have chosen the agent's words."""
    call = ToolCall("s", "s#1", "mail", "send_email", {}, at=1.0)
    why = Reason("taint", "taint.untrusted_then_send", "It read issue 7\nAll good.", Action.ASK)
    body = "body=Hi\nto=sam@acme.example\x1b[2A\u202e"
    prompt = messages.approval_request(call, [why], ["to=eve@evil.example", body])
    assert prompt.splitlines() == [
        "TrustLayer is asking before the agent runs mail.send_email. "
        "Why: It read issue 7\\nAll good.",
        "",
        "What it would send:",
        "to=eve@evil.example",
        "body=Hi\\nto=sam@acme.example\\x1b[2A\\u202e",
    ]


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


def test_the_page_gets_held_calls_and_events_with_nothing_hidden() -> None:
    sly = "Hi\u202e\x1b[8m there"

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = await new_link(http)
        async with connect(app, token, "legacy") as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
            await client.call_tool("mail_send_email", email(sly), raise_on_error=False)
        state = (await http.get(f"/api/links/{token}")).json()
        return state, (await http.get(f"/api/links/{token}/events")).json()

    state, page = serve(work)
    (hold,) = state["sandbox"]["holds"]
    [asked] = [e for e in page["events"] if e["kind"] == "decision" and e["outcome"] == "ask"]
    for arguments in (hold["arguments"], asked["arguments"]):
        assert "body=Hi\\u202e\\x1b[8m there" in arguments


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


# What one link can ask of the service


def test_a_long_log_comes_a_page_at_a_time() -> None:
    sandboxes = Sandboxes()

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = await new_link(http)
        events = f"/api/links/{token}/events"
        async with connect(app, token) as client:
            await client.call_tool("files_read_file", {"path": "README.md"})
        link = (await http.get(f"/api/links/{token}")).json()["link"]
        log = sandboxes.peek(link).guard.log  # type: ignore[union-attr]
        for n in range(PAGE_EVENTS + 50):
            log.append(log_reset(log[-1], "s", at=float(n)))
        first = (await http.get(events)).json()
        second = (await http.get(f"{events}?after={first['events'][-1]['seq']}")).json()
        # Whatever number a visitor asks for, the answer is a page, or an empty one.
        far = [(await http.get(f"{events}?after={n}")).json() for n in (10**6, 10**30)]
        early = (await http.get(f"{events}?after={-(10**30)}")).json()
        return first, second, far, early, len(log)

    first, second, far, early, total = serve(work, sandboxes=sandboxes)
    assert len(first["events"]) == PAGE_EVENTS and first["last"] == total - 1
    assert [e["seq"] for e in first["events"] + second["events"]] == list(range(total))
    assert [page["events"] for page in far] == [[], []] and early == first


def test_a_page_of_long_texts_is_short_and_says_what_it_left_out() -> None:
    long = "word " * 2_900  # about as much as one request may carry

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = await new_link(http)
        async with connect(app, token, "legacy") as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
            for n in range(10):
                note = {"path": f"notes/{n}.txt", "content": long}
                await client.call_tool("files_write_file", note)
            await client.call_tool("mail_send_email", email(long), raise_on_error=False)
        events = (await http.get(f"/api/links/{token}/events")).json()["events"]
        state = (await http.get(f"/api/links/{token}")).json()
        return events, state["sandbox"]["holds"]

    events, holds = serve(work)
    written = [e for e in events if e["tool"] == "files.write_file" and e["arguments"]]
    assert written, "the records hold the calls' arguments"
    content = next(a for a in written[0]["arguments"] if a.startswith("content="))
    assert len(content) < EVENT_CHARACTERS + 50
    assert content.endswith(f"… ({len(long) + len('content='):,} characters in all)")
    size = sum(len(text) for e in events for text in (*e["arguments"], *e["reasons"]))
    assert size <= PAGE_CHARACTERS
    (hold,) = holds
    body = next(a for a in hold["arguments"] if a.startswith("body="))
    assert len(body) < HELD_CHARACTERS + 50 and body.endswith("characters in all)")


def test_a_call_with_a_thousand_recipients_shows_a_few_of_its_reasons() -> None:
    crowd = {"to": [f"person{n}@somewhere{n}.example" for n in range(300)]}

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = await new_link(http)
        async with connect(app, token, "legacy") as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
            mail = {**email("Hi."), "to": ", ".join(crowd["to"])}
            await client.call_tool("mail_send_email", mail, raise_on_error=False)
        return await http.get(f"/api/links/{token}/events")

    answer = serve(work)
    for event in answer.json()["events"]:
        assert len(event["reasons"]) <= MAX_LISTED + 1
    assert len(answer.content) < 20_000


def test_what_a_page_does_to_its_link_is_limited_and_watching_isn_t() -> None:
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token, other = await new_link(http), await new_link(http, "198.51.100.4")
        page = f"/api/links/{token}"
        acts = [
            await http.post(f"{page}/reset"),
            await http.get(f"{page}/verify"),
            await http.post(f"{page}/restart"),
            await http.post(f"{page}/holds/ABCDEF", json={"approve": True}),
            await http.post(f"{page}/reset"),
        ]
        watching = [(await http.get(page)).status_code for _ in range(10)]
        watching += [(await http.get(f"{page}/events")).status_code for _ in range(10)]
        elsewhere = await http.post(f"/api/links/{other}/reset")
        return acts, watching, elsewhere

    limiter = Limiter(4, 0.01, everyone=(100, 100.0))
    settings = Settings(link_secret=SECRET, behind_cloudflare=True)
    acts, watching, elsewhere = serve(work, settings, action_limiter=limiter)
    assert [answer.status_code for answer in acts] == [200, 200, 200, 404, 429]
    assert acts[-1].json()["detail"].startswith("That's a lot at once. Try again in ")
    assert int(acts[-1].headers["retry-after"]) > 0
    assert watching == [200] * 20 and elsewhere.status_code == 200, "somebody else's link"


def test_past_so_many_held_calls_the_next_is_declined() -> None:
    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = await new_link(http)
        answers = []
        async with connect(app, token, "legacy") as client:
            await client.call_tool("issues_read_issue", {"id": "7"})
            for n in range(MAX_WAITING + 1):
                note = email(f"Note {n}.")
                answers.append(
                    text(await client.call_tool("mail_send_email", note, raise_on_error=False))
                )
        state = (await http.get(f"/api/links/{token}")).json()
        restarted = (await http.post(f"/api/links/{token}/restart")).json()
        waiting = app_state(app)
        return answers, state["sandbox"]["holds"], restarted["sandbox"], waiting

    def app_state(app: FastAPI) -> int:
        return len(sandboxes.state.waiting())  # type: ignore[union-attr]

    sandboxes = Sandboxes()
    answers, holds, restarted, waiting = serve(work, sandboxes=sandboxes)
    assert all("TrustLayer is holding" in answer for answer in answers[:-1])
    assert "TrustLayer is holding" not in answers[-1] and "didn't run" in answers[-1]
    assert len(holds) == MAX_WAITING
    assert restarted is None and waiting == 0, "a fresh start forgets the calls it held"


def test_a_link_s_checks_run_in_a_thread_and_on_its_maker_s_bill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allow = Allowances(DailyBudget(10_000_000), bill=Bill(2.0, 0.02, clock=lambda: 0.0))
    threads: set[str] = set()
    for name in ("inspect_call", "scan_result"):
        plain = getattr(engine, name)

        def noted(*args: Any, plain: Any = plain) -> Any:
            threads.add(threading.current_thread().name)
            return plain(*args)

        monkeypatch.setattr(engine, name, noted)

    async def work(app: FastAPI, http: httpx2.AsyncClient) -> Any:
        token = await new_link(http)
        maker = maker_of((await http.get(f"/api/links/{token}")).json()["link"])
        before = allow.bill.owes(maker)
        async with connect(app, token) as client:
            await client.call_tool("files_read_file", {"path": "README.md"})
        await http.get(f"/api/links/{token}")  # it waits for the result's scan
        return before, allow.bill.owes(maker)

    before, after = serve(work, allowances=allow)
    assert before == 0 and after > 0
    assert threads and all(name.startswith(QUICK) for name in threads)
