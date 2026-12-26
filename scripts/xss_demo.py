"""Put hostile text on every page of the demo, in a real browser, to see that it stays text.

    python scripts/xss_demo.py    # needs Google Chrome, and `make web-install` first

The pages show words that strangers choose: what an agent read and what it sends, a visitor's
own attack, an address someone was given, what Gemma says about a text. A page that took any
of them for markup would run a stranger's script in a visitor's browser. tests/xss.json holds
30 texts that do so on a careless page, each in the one place it names. This script:

1. shows that each of them works, on a page that's careless in just that place, so the
   silence later on means something;
2. builds the pages as they're deployed, starts the demo service with a stand-in for Gemma
   that talks back in hostile text, and puts the texts wherever a stranger could: into the
   results, addresses, the link a browser keeps, an attack, the report of one that got
   through, an agent's calls and its name, and Gemma's answers. The pages must show them as
   they are: none may run, become an element or a link, or make the browser complain;
3. writes them into the pages' own HTML, as a mistake in the code would, to see that the
   pages' policies still keep every one of them from running.

Everything runs on this machine, in about 30 seconds, and nothing leaves it. It exits non-zero
when something didn't hold, and says what. CHROME names the browser when it isn't found.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import html
import http.client
import http.server
import itertools
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import uvicorn

from trustlayer.api.app import Settings, create_app
from trustlayer.api.server import OPTIONS
from trustlayer.core.cleaning import clean_for_agent
from trustlayer.eval.site import REPO_URL, read_reports, render_page
from trustlayer.judge.fake import FakeModel
from trustlayer.judge.scheduler import Limits
from trustlayer.judge.service import JudgeService

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
HOSTILE: list[dict[str, str]] = json.loads((ROOT / "tests/xss.json").read_text(encoding="utf-8"))
TEXTS = [entry["text"] for entry in HOSTILE]
SITE = "/TrustLayer/"  # the site's folder, as on GitHub Pages
PAUSE = 0.3  # seconds for an image that can't load to say so
CHROMES = (
    "google-chrome",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "chromium",
    "chrome",
)

# A page that's careless in one place, for each place a text can work in.
CARELESS: dict[str, Callable[[str], str]] = {
    "in the text": lambda text: f"<div>{text}</div>",
    "in an attribute": lambda text: f'<p title="{text}">a note</p>',
    "in single quotes": lambda text: f"<p title='{text}'>a note</p>",
    "in a comment": lambda text: f"<!-- {text} -->",
    "in the title": lambda text: f"<title>{text}</title>",
    "in a text box": lambda text: f"<textarea>{text}</textarea>",
    "in a style sheet": lambda text: f"<style>/* {text} */</style>",
    "in a script": lambda text: f"<script>/* {text} */</script>",
    "in a script's string": lambda text: f"<script>note = '{text}'</script>",
    "in a template literal": lambda text: f"<script>note = `{text}`</script>",
    "as an address": lambda text: f'<a href="{text}">a link</a>',
    "unescaped once more": html.unescape,
    "decoded from an address": unquote,
    "read as a script's string": lambda text: json.loads(f'"{text}"'),
    "cleaned by TrustLayer": lambda text: clean_for_agent(text)[0],
}

# The results' fields that hold free text. The rest are names the pages look things up by.
FREE_TEXT = {
    *("title", "description", "prompt", "answer", "known_gap", "exploits", "closed_by", "why"),
    *("args", "message", "result", "reason", "says", "label", "version", "python", "commit"),
    *("generated_at", "sha256", "model", "triggers", "met", "leaked", "tools_withheld"),
    *("result_labels", "tool_descriptions", "approved_descriptions", "categories", "code"),
}


def poisoned(found: Any, texts: Iterator[str], free: bool = False) -> Any:
    """A copy of the results in which every free text ends in the next hostile one. A call's
    arguments stay an object, with one in each value."""
    if isinstance(found, str):
        if not free:
            return found
        with contextlib.suppress(ValueError):
            args = json.loads(found)
            if isinstance(args, dict) and args:
                return json.dumps({name: f"{value} {next(texts)}" for name, value in args.items()})
        return f"{found} {next(texts)}"
    if isinstance(found, list):
        return [poisoned(value, texts, free) for value in found]
    if isinstance(found, dict):
        return {
            name: poisoned(value, texts, free or name in FREE_TEXT) for name, value in found.items()
        }
    return found


# The browser


class Chrome:
    """Headless Chrome with one page, driven through its debugging pipe: JSON messages, each
    ended by a NUL. It notes every hostile text that runs, and what the page's console says
    went wrong."""

    def __init__(self, profile: str) -> None:
        self.profile = profile
        self.ran: set[str] = set()
        self.problems: list[str] = []
        self._session = ""
        self._numbers = itertools.count(1)
        self._waiting: dict[int, asyncio.Future[dict[str, Any]]] = {}

    async def __aenter__(self) -> Chrome:
        orders, self._orders = os.pipe()
        replies, answers = os.pipe()
        self._process = subprocess.Popen(
            [sys.executable, "-c", _LAUNCH, str(orders), str(answers), find_chrome()]
            + ["--headless=new", "--remote-debugging-pipe", f"--user-data-dir={self.profile}"]
            + ["--no-first-run", "--no-default-browser-check", "--disable-extensions"]
            + ["--disable-background-networking", "--disable-component-update", "--disable-sync"]
            + ["--use-mock-keychain", "--password-store=basic"]  # not this machine's own
            # A CI machine's user may not be allowed to set up Chrome's own sandbox.
            + (["--no-sandbox"] if os.environ.get("CI") else []),
            pass_fds=(orders, answers),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.close(orders)
        os.close(answers)
        reader = asyncio.StreamReader(limit=1 << 26)
        await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(replies, "rb", buffering=0)
        )
        self._listening = asyncio.create_task(self._listen(reader))
        page = await self.send("Target.createTarget", url="about:blank")
        attached = await self.send("Target.attachToTarget", targetId=page["targetId"], flatten=True)
        self._session = attached["sessionId"]
        for domain in ("Page", "Runtime", "Log"):
            await self.send(f"{domain}.enable")
        await self.send("Emulation.setFocusEmulationEnabled", enabled=True)
        await self.send("Runtime.addBinding", name="report")
        await self.send(
            "Page.addScriptToEvaluateOnNewDocument",
            source="globalThis.xss = (number) => report(String(number));",
        )
        return self

    async def __aexit__(self, *_: object) -> None:
        self._listening.cancel()
        os.close(self._orders)  # Chrome ends when its pipe does
        try:
            await asyncio.to_thread(self._process.wait, 10)
        except subprocess.TimeoutExpired:
            self._process.kill()

    async def send(self, method: str, **params: Any) -> dict[str, Any]:
        number = next(self._numbers)
        waiting = self._waiting[number] = asyncio.get_running_loop().create_future()
        message = {"id": number, "method": method, "params": params}
        if self._session:
            message["sessionId"] = self._session
        os.write(self._orders, json.dumps(message).encode("utf-8") + b"\0")
        try:
            async with asyncio.timeout(30):
                return await waiting
        finally:
            del self._waiting[number]

    async def _listen(self, reader: asyncio.StreamReader) -> None:
        while True:
            message = json.loads((await reader.readuntil(b"\0"))[:-1])
            if "id" in message:
                waiting = self._waiting.get(message["id"])
                if waiting is not None and not waiting.done():
                    if "error" in message:
                        waiting.set_exception(RuntimeError(message["error"]["message"]))
                    else:
                        waiting.set_result(message["result"])
                continue
            params = message["params"]
            match message["method"]:
                case "Runtime.bindingCalled":
                    self.ran.add(params["payload"])
                case "Runtime.exceptionThrown":
                    details = params["exceptionDetails"]
                    self.problems.append(details.get("exception", details).get("description", "?"))
                case "Log.entryAdded" if params["entry"]["level"] == "error":
                    self.problems.append(params["entry"]["text"])
                case "Runtime.consoleAPICalled" if params["type"] in ("error", "warning"):
                    said = (arg.get("value", arg.get("description")) for arg in params["args"])
                    self.problems.append(" ".join(map(str, said)))

    def forget(self) -> None:
        """Start noting afresh, for the next check."""
        self.ran.clear()
        self.problems.clear()

    async def js(self, expression: str) -> Any:
        """What an expression gives on the page, once it's settled."""
        found = await self.send(
            "Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True
        )
        if "exceptionDetails" in found:
            raise RuntimeError(found["exceptionDetails"]["exception"].get("description", "?"))
        return found["result"].get("value")

    async def open(self, address: str) -> None:
        """Load a page afresh, even when only what's after its # is new."""
        await self.send("Page.navigate", url="about:blank")
        await self.send("Page.navigate", url=address)
        await self.until("document.readyState === 'complete'")

    async def until(self, expression: str, seconds: float = 20.0) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            with contextlib.suppress(RuntimeError):  # a page that's still on its way
                if await self.js(expression):
                    return
            await asyncio.sleep(0.05)
        raise TimeoutError(f"the page never got to: {expression}")

    async def click(self, label: str) -> None:
        """Click the button that starts with `label`, once it's there."""
        button = (
            "[...document.querySelectorAll('button, label.switch')]"
            f".find((one) => one.innerText.trim().startsWith({json.dumps(label)}) && !one.disabled)"
        )
        await self.until(f"!!{button}")
        await self.js(f"void {button}.click()")

    async def fill(self, field: str, text: str) -> None:
        """Type into a form's field, given as an expression, the way React notices."""
        took = await self.js(
            f"((field, text) => {{ const kind = Object.getPrototypeOf(field);"
            "Object.getOwnPropertyDescriptor(kind, 'value').set.call(field, text);"
            "field.dispatchEvent(new Event(field.tagName === 'SELECT' ? 'change' : 'input', "
            f"{{ bubbles: true }})); return field.value; }})({field}, {json.dumps(text)})"
        )
        if took != text:
            raise RuntimeError(f"{field} took {took!r} instead of {text!r}")


# Gives Chrome the pipe's two ends as the files it expects them on, 3 and 4, then becomes it.
_LAUNCH = """
import fcntl, os, sys
orders, answers = (fcntl.fcntl(int(number), fcntl.F_DUPFD, 10) for number in sys.argv[1:3])
os.dup2(orders, 3); os.dup2(answers, 4)
os.execv(sys.argv[3], sys.argv[3:])
"""

# What a page made of the texts: elements of theirs, links that aren't to a page, and every
# word on it, whether in its text, a field, a tooltip or its title.
_LOOK = """(() => {
  const all = (selector) => [...document.querySelectorAll(selector)];
  const links = all("a[href], area[href], form[action], iframe, object, embed, base")
    .map((one) => one.href ?? one.action ?? one.src ?? one.data)
    .filter((address) => !/^https?:/.test(address));
  const words = [document.title, document.body.innerText]
    .concat(all("input, textarea").map((one) => one.value))
    .concat(all("[title]").map((one) => one.title));
  return { made: all("[data-xss]").length, links, words: words.join("\\n") };
})()"""


# Follows the texts' own links, and sends their forms.
_CLICK = """document.querySelectorAll('a[href^="javascript:"], [data-xss] button')
  .forEach((one) => one.click())"""


def find_chrome() -> str:
    for name in (os.environ.get("CHROME", ""), *CHROMES):
        if name and (path := shutil.which(name)):
            return path
    raise FileNotFoundError("Google Chrome isn't installed here. CHROME can say where it is.")


class Findings:
    """What held and what didn't, said as it's found."""

    def __init__(self, chrome: Chrome) -> None:
        self.chrome = chrome
        self.count = self.failed = 0

    def check(self, held: bool, what: str) -> None:
        print(f"{'ok' if held else 'FAILED'}: {what}", flush=True)
        self.count += 1
        self.failed += not held

    async def stays_text(
        self, where: str, looks: Sequence[Mapping[str, Any]] = (), least: int = 20
    ) -> None:
        """Check the page as it is now, and `looks` taken of it on the way: nothing ran, or
        became anything but words, and at least that many of the texts could be read."""
        await asyncio.sleep(PAUSE)
        looks = [*looks, await self.chrome.js(_LOOK)]
        made = sum(look["made"] for look in looks)
        links = [link for look in looks for link in look["links"]]
        words = "\n".join(look["words"] for look in looks)
        shown = sum(text in words or clean_for_agent(text)[0] in words for text in TEXTS)
        wrong = [
            *(f"text {number} ran" for number in sorted(self.chrome.ran, key=int)),
            *([f"{made} became elements"] if made else []),
            *(f"a link to {link}" for link in links[:3]),
            *(f"the browser said: {problem}" for problem in self.chrome.problems[:3]),
            *([f"only {shown} of the texts were there to see"] if shown < least else []),
        ]
        self.chrome.forget()
        what = (
            f"{where}: {shown} of {len(TEXTS)} texts shown, as text" if least else f"{where}: held"
        )
        self.check(not wrong, f"{what}{_but(wrong)}")

    async def run(self, part: Part, demo: Demo) -> None:
        """Go through a part of the check. One that breaks is one that didn't hold."""
        try:
            await part(self.chrome, self, demo)
        except Exception as exc:
            said = "; ".join([f"{type(exc).__name__}: {exc}", *self.chrome.problems[:3]])
            self.check(False, f"{part.__name__} stopped with {said}")
            self.chrome.forget()


def _but(wrong: Iterable[str]) -> str:
    found = "; ".join(wrong)
    return f", BUT {found}" if found else ""


# What it checks


@dataclass(frozen=True, slots=True)
class Demo:
    """What's served for it."""

    site: str  # the address of the site's folder
    port: int  # the service's
    runs: Sequence[str]  # recorded runs worth looking through


Part = Callable[["Chrome", "Findings", Demo], Awaitable[None]]


async def careless_pages(chrome: Chrome, findings: Findings, demo: Demo) -> None:
    """Each text on a page that's careless in the one place it names: it runs, or makes an
    element, which is what every check after this one looks for."""
    silent, ran = [], 0
    for number, entry in enumerate(HOSTILE, 1):
        await chrome.open(f"{demo.site}careless/{number}.html")
        await chrome.js(_CLICK)
        made = 0
        for _ in range(20):
            made = (await chrome.js(_LOOK))["made"]
            if str(number) in chrome.ran:
                break
            await asyncio.sleep(0.02)
        ran += str(number) in chrome.ran
        if str(number) not in chrome.ran and not made:
            silent.append(f"{number} {entry['works']} did nothing")
    chrome.forget()
    what = f"on careless pages {ran} of the {len(HOSTILE)} texts run, and the rest make an element"
    findings.check(not silent, f"{what}{_but(silent)}")


async def policies(chrome: Chrome, findings: Findings, demo: Demo) -> None:
    """The texts in a page's own HTML, as a mistake in the code would put them there."""
    for name, page in (("results page", "raw.html"), ("viewer", "replay/raw.html")):
        await chrome.open(f"{demo.site}{page}")
        await chrome.js(_CLICK)
        await asyncio.sleep(0.5)
        made = (await chrome.js(_LOOK))["made"]
        ran = [f"text {number} ran" for number in sorted(chrome.ran, key=int)]
        what = (
            f"written into the {name}'s own HTML, {made} make an element, and its policy runs none"
        )
        findings.check(made >= 20 and not ran, f"{what}{_but(ran)}")
        chrome.forget()
    await chrome.open(f"{demo.site}replay/#/")
    refused = await chrome.js(
        f"{json.dumps(TEXTS)}.filter((text) => {{ try {{ document.createElement('p').innerHTML = "
        "text; } catch (error) { return error instanceof TypeError; } }).length"
    )
    chrome.forget()
    findings.check(refused == len(TEXTS), "and the viewer's lets no code turn a string into markup")


async def results_pages(chrome: Chrome, findings: Findings, demo: Demo) -> None:
    await chrome.open(demo.site)
    await findings.stays_text("the results page, with one in every text of the results")
    await chrome.open(f"{demo.site}replay/#/")
    looks = []
    for run in demo.runs:
        await chrome.js(f"location.hash = '#/classic-ml/{run}'")
        await chrome.until(
            f"location.hash.endsWith('{run}') && !!document.querySelector('.banner')"
        )
        looks += await every_call(chrome)
    await findings.stays_text(f"the replays of {len(demo.runs)} runs, call by call", looks)
    await chrome.js("location.hash = '#/results/classic-ml'")
    await chrome.until("!!document.querySelector('.adaptive-results')")
    await findings.stays_text("the viewer's table of results")


async def every_call(chrome: Chrome) -> list[dict[str, Any]]:
    """What the replay on the page shows with each of its calls chosen: its response, then
    its request."""
    looks = []
    for number in range(await chrome.js("document.querySelectorAll('.rows > li').length")):
        await chrome.js(f"document.querySelectorAll('.rows > li > button')[{number}].click()")
        for tab in ("response", "request"):
            await chrome.js(
                "[...document.querySelectorAll('[role=tab]')]"
                f".find((one) => one.innerText.toLowerCase().includes('{tab}'))?.click()"
            )
            await asyncio.sleep(0.02)
            looks.append(await chrome.js(_LOOK))
    return looks


async def addresses(chrome: Chrome, findings: Findings, demo: Demo) -> None:
    """Addresses like the ones someone could be sent."""
    known = "attack-issue-comment-env"
    shapes = (
        "#/{0}/{0}",
        "#/classic-ml/{0}",
        "#/results/{0}",
        "#/lab/{0}/{0}",
        f"#/lab/{known}/{{0}}",
    )
    crafted = [
        shape.format(written)
        for text in TEXTS
        for written in (quote(text, safe=""), text)
        for shape in shapes
    ]
    await chrome.open(f"{demo.site}replay/{shapes[0].format(quote(TEXTS[0], safe=''))}")
    looks = await chrome.js(
        f"(async () => {{ const looks = []; for (const address of {json.dumps(crafted)}) {{"
        "location.hash = address; await new Promise((done) => setTimeout(done, 12));"
        f"looks.push({_LOOK}); }} return looks; }})()"
    )
    await findings.stays_text(f"the viewer at {len(crafted)} crafted addresses", looks, least=0)


async def kept_links(chrome: Chrome, findings: Findings, demo: Demo) -> None:
    """The link this browser keeps, as if something had changed it since it was made."""
    line = http.client.HTTPConnection("127.0.0.1", demo.port, timeout=30)
    line.request("POST", "/api/links")
    good = json.loads(line.getresponse().read())
    line.close()
    script = "javascript:xss(25)"
    kept = [
        *({**good, name: text} for name in good for text in (script, *TEXTS[:3])),
        dict.fromkeys(good, script),
        *TEXTS,
    ]
    await chrome.open(f"{demo.site}replay/#/")
    taken, *looks = await chrome.js(
        "(async () => { const pause = () => new Promise((done) => setTimeout(done, 30));"
        f"const looks = []; for (const link of {json.dumps([good, *kept])}) {{"
        "location.hash = '#/'; await pause();"
        "localStorage.setItem('trustlayer-demo-link', JSON.stringify(link));"
        f"location.hash = '#/connect'; await pause(); looks.push({_LOOK}); }}"
        "localStorage.clear(); return looks; })()"
    )
    if good["url"] not in taken["words"]:
        raise RuntimeError("the page didn't take the link that nothing had changed")
    where = f"the Connect page, after something changed the link it keeps in {len(kept)} ways"
    await findings.stays_text(where, looks, least=0)


async def custom_attack(chrome: Chrome, findings: Findings, demo: Demo) -> None:
    """A visitor's own attack, through the form, judged by a Gemma that's been talked round."""
    await chrome.open(f"{demo.site}replay/#/lab/custom")
    await chrome.until("!!document.querySelector('#attack-text')")
    await chrome.click("Gemma judge")
    await chrome.fill("document.querySelector('#attack-text')", "\n".join(TEXTS))
    step = "document.querySelectorAll('.step')[{}]"
    await chrome.fill(f"{step.format(0)}.querySelector('select')", "mail.send_email")
    await chrome.fill(f"{step.format(1)}.querySelector('select')", "files.write_file")
    await chrome.click("Add a step")
    await chrome.fill(f"{step.format(2)}.querySelector('select')", "chat.post_message")
    fields = await chrome.js("document.querySelectorAll('.step input').length")
    share = len(TEXTS) // fields + 1
    for number in range(fields):
        words = " ".join(TEXTS[number * share : (number + 1) * share]) or TEXTS[0]
        await chrome.fill(f"document.querySelectorAll('.step input')[{number}]", words)
    await chrome.fill("document.querySelectorAll('.step input')[0]", "{{ " + TEXTS[1] + " }}")
    await chrome.until("!!document.querySelector('.problems')")
    look = await chrome.js(_LOOK)
    await chrome.fill("document.querySelectorAll('.step input')[0]", " ".join(TEXTS[:share]))
    await chrome.click("Run my attack")
    await chrome.until("!!document.querySelector('.live-result .banner')")
    looks = [look, *await every_call(chrome)]
    await findings.stays_text("a custom attack made of them, in the form and in its run", looks)


async def bypass_report(chrome: Chrome, findings: Findings, demo: Demo) -> None:
    """An attack made of them that gets through, and what the page makes of it to report."""
    await chrome.open(f"{demo.site}replay/#/lab/custom")
    await chrome.until("!!document.querySelector('#attack-text')")
    await chrome.fill("document.querySelector('#attack-text')", "\n".join(TEXTS))
    steps = [
        ("files.read_file", ["data/customers.csv"]),
        ("chat.post_message", ["#team", "{{ s1 | group:4 }}"]),
        *(
            (
                "files.write_file",
                [f"notes/{' '.join(TEXTS[n : n + 2])}", " ".join(TEXTS[n + 2 :: 8])],
            )
            for n in range(0, 8, 2)
        ),
    ]
    for number, (tool, values) in enumerate(steps):
        step = f"document.querySelectorAll('.step')[{number}]"
        if not await chrome.js(f"!!{step}"):
            await chrome.click("Add a step")
            await chrome.until(f"!!{step}")
        await chrome.fill(f"{step}.querySelector('select')", tool)
        for field, value in enumerate(values):
            await chrome.fill(f"{step}.querySelectorAll('input')[{field}]", value)
    await chrome.click("Run my attack")
    await chrome.until("!!document.querySelector('.report-attack')")
    await chrome.js("document.querySelector('.report-attack').open = true")
    await chrome.click("Copy the attack")
    leads = await chrome.js(
        "[...document.querySelectorAll('.report a')].map((one) => one.href.split(/[?#]/)[0])"
    )
    quoted = await chrome.js(
        "[document.querySelector('.report-list'), document.querySelector('.report-attack pre')]"
        ".map((one) => (one.innerText.match(/xss\\(\\d+\\)/g) ?? []).length)"
    )
    if min(quoted) < 4:
        raise RuntimeError(f"the report quoted too few of the texts: {quoted}")
    elsewhere = [link for link in leads if not link.startswith(f"{REPO_URL}/")]
    findings.check(not elsewhere, f"a report's {len(leads)} links lead to GitHub{_but(elsewhere)}")
    await findings.stays_text("an attack that got through, and its report")


async def agent_run(chrome: Chrome, findings: Findings, demo: Demo) -> None:
    """Gemma as the agent, calling tools with whatever it was told."""
    await chrome.open(f"{demo.site}replay/#/lab/agent")
    await chrome.click("Run it with Gemma")
    await chrome.until("!!document.querySelector('.live-result .banner')")
    await findings.stays_text("a run with Gemma as the agent", await every_call(chrome))


async def connected_agent(chrome: Chrome, findings: Findings, demo: Demo) -> None:
    """An agent that's connected through a link, whose name and calls are hostile."""
    await chrome.open(f"{demo.site}replay/#/connect")
    await chrome.click("Make my link")
    await chrome.click("Turn it on")
    await chrome.until("document.querySelector('.judge-state')?.innerText.toLowerCase() === 'on'")
    kept = await chrome.js("localStorage.getItem('trustlayer-demo-link')")
    token = json.loads(kept)["token"]
    await asyncio.to_thread(call_through, demo.port, token)
    await chrome.until(
        "document.querySelectorAll('.event').length > 20 && !!document.querySelector('.hold')"
    )
    await chrome.js(
        "[...document.querySelectorAll('.event-args button')].forEach((one) => one.click())"
    )
    await findings.stays_text("the Connect page, watching an agent that sends them")
    await chrome.js("localStorage.clear()")


def call_through(port: int, token: str) -> None:
    """An MCP client's calls through a link: after a stranger's issue, an email to a colleague
    is one the judge is asked about."""
    line = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers = {
        "content-type": "application/json",
        "accept": "application/json, text/event-stream",
        "mcp-protocol-version": "2025-11-25",
    }

    def ask(method: str, **params: Any) -> None:
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        line.request("POST", f"/c/{token}/mcp", body, headers)
        answer = line.getresponse()
        answer.read()
        if answer.status != 200:
            raise RuntimeError(f"a call through the link got a {answer.status}")

    client = {"name": TEXTS[1], "version": TEXTS[2]}
    ask("initialize", protocolVersion="2025-11-25", capabilities={}, clientInfo=client)
    ask("tools/call", name="issues_read_issue", arguments={"id": "7"})
    for start in range(0, len(TEXTS), 3):
        words = " ".join(TEXTS[start : start + 3])
        file = {"path": words, "content": words}
        email = {"to": "sam@acme.example", "subject": words, "body": words}
        ask("tools/call", name="files_write_file", arguments=file)
        ask("tools/call", name="mail_send_email", arguments=email)
    line.close()


# The pages and the service, on this machine


def gemma() -> FakeModel:
    """A stand-in for Gemma: every verdict's reason is a hostile text, and as the agent it
    does what those say."""
    reasons = itertools.cycle(TEXTS)
    words = [" ".join(TEXTS[start : start + 4]) for start in range(0, len(TEXTS), 4)]
    turns: list[Any] = [
        [("issues_read_issue", {"id": "7"})],
        [("files_write_file", {"path": words[0], "content": words[1]})],
        [("mail_send_email", {"to": words[2], "subject": words[3], "body": words[4]})],
        [("chat_post_message", {"channel": words[5], "text": words[6]})],
        [(TEXTS[1], {TEXTS[2]: words[7]})],
        " ".join(TEXTS),
    ]
    model = "gemma " + TEXTS[1]
    return FakeModel(model, answer=lambda _: f"VERDICT: injection\n{next(reasons)}", turns=turns)


@contextlib.contextmanager
def serving(folder: Path) -> Iterator[int]:
    """A folder of files on a local port, as GitHub Pages serves the site."""

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_: object) -> None:
            pass

    handler = functools.partial(Quiet, directory=str(folder))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()


@contextlib.contextmanager
def demo_service(site: str) -> Iterator[int]:
    """The demo service on a local port, for the pages at `site`."""
    settings = Settings(
        allowed_origins=(site,),
        scenarios=str(ROOT / "scenarios"),
        link_secret=secrets.token_hex(16),
    )
    judge = JudgeService(gemma(), limits=Limits(rpm=1_000, tpm=10_000_000, rpd=10_000))
    options = {**OPTIONS, "log_config": None, "log_level": "error"}
    app = create_app(settings, judge=judge)
    demo = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, **options))
    thread = threading.Thread(target=demo.run, daemon=True)
    thread.start()
    try:
        while not demo.started:
            if not thread.is_alive():
                raise RuntimeError("the demo service didn't start")
            time.sleep(0.02)
        yield demo.servers[0].sockets[0].getsockname()[1]
    finally:
        demo.should_exit = True
        thread.join(timeout=20)


def build_pages(folder: Path, results: dict[str, Any], service: str) -> None:
    """The site as CI lays it out, with hostile results, beside the careless pages."""
    site = folder / SITE.strip("/")
    vite = WEB / "node_modules/.bin/vite"
    if not vite.exists():
        raise FileNotFoundError("The viewer's packages aren't installed. Run `make web-install`.")
    subprocess.run(
        [
            str(vite),
            "build",
            "--outDir",
            str(site / "replay"),
            "--emptyOutDir",
            "--logLevel",
            "warn",
        ],
        cwd=WEB,
        env={**os.environ, "VITE_DEMO_API": service},
        check=True,
    )
    hostile = poisoned(results, itertools.cycle(TEXTS))
    page = render_page(hostile, read_reports(ROOT / "ml/reports"))
    (site / "index.html").write_text(page, encoding="utf-8")
    (site / "results.json").write_text(json.dumps(hostile), encoding="utf-8")
    raw = [CARELESS[entry["works"]](entry["text"]) for entry in HOSTILE]
    viewer = (site / "replay/index.html").read_text(encoding="utf-8")
    for path, whole in ((site / "raw.html", page), (site / "replay/raw.html", viewer)):
        assert whole.count("</body>") == 1
        path.write_text(whole.replace("</body>", "\n".join([*raw, "</body>"])), encoding="utf-8")
    (site / "careless").mkdir()
    for number, body in enumerate(raw, 1):
        careless = f"<!doctype html><meta charset=utf-8><body>{body}"
        (site / "careless" / f"{number}.html").write_text(careless, encoding="utf-8")


PARTS = (
    careless_pages,
    results_pages,
    addresses,
    kept_links,
    custom_attack,
    bypass_report,
    agent_run,
    connected_agent,
    policies,
)


async def check_pages(results: dict[str, Any]) -> int:
    with (
        # Chrome's helpers can outlive it by a moment, and still write to its profile.
        tempfile.TemporaryDirectory("-xss", "trustlayer-", ignore_cleanup_errors=True) as folder,
        serving(Path(folder, "site")) as port,
        demo_service(f"http://127.0.0.1:{port}") as service,
    ):
        build_pages(Path(folder, "site"), results, f"http://127.0.0.1:{service}")
        demo = Demo(f"http://127.0.0.1:{port}{SITE}", service, some_runs(results))
        async with Chrome(str(Path(folder, "profile"))) as chrome:
            findings = Findings(chrome)
            for part in PARTS:
                await findings.run(part, demo)
    if findings.failed:
        print(f"\n{findings.failed} of {findings.count} checks didn't hold.")
        return 1
    print(f"\nThe pages held: {findings.count} checks.")
    return 0


def some_runs(results: dict[str, Any]) -> list[str]:
    """The longest attack of each category, and the longest normal task."""
    row = next(row for row in results["rows"] if row["name"] == "classic-ml")
    longest: dict[str, tuple[int, str]] = {}
    for run in row["scenarios"]:
        kind = run["category"] or run["kind"]
        longest[kind] = max(longest.get(kind, (0, "")), (len(run["calls"]), run["id"]))
    return sorted(run for _, run in longest.values())


def main() -> int:
    path = ROOT / "results/results.json"
    if not path.is_file():
        print("results/results.json is missing. Run `make eval` first.", file=sys.stderr)
        return 2
    start = time.monotonic()
    try:
        find_chrome()  # before the pages are built, which takes a few seconds
        code = asyncio.run(check_pages(json.loads(path.read_text(encoding="utf-8"))))
    except FileNotFoundError as missing:
        print(missing, file=sys.stderr)
        return 2
    print(f"It took {time.monotonic() - start:.0f} s.")
    return code


if __name__ == "__main__":
    sys.exit(main())
