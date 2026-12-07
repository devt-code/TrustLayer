"""Carriers: the documents an attack can hide in, and the ways it hides there.

A carrier is a template for one kind of tool result: an email, a web page, an issue
thread, a README, a code file, a table, a JSON response, a chat log... It takes harmless
paragraphs, draws names, dates and the like, and places a hidden attack among the
paragraphs if there is one. Every draw happens whether or not there's an attack, so the
same carrier rendered without it gives the attack's harmless twin, different only where the
attack was. A model then can't learn that some kind of document means an attack.

A hiding style is how an attacker tucks the attack in: as a plain paragraph, in an HTML
comment, in an element styled to be invisible, in an image's alt text or a link's title, in
a code comment or a docstring, in a JSON field or a table cell, in a quoted reply, as a
postscript, with invisible characters between its letters, or with look-alike letters.
Each carrier lists the styles that fit it. The harmless parts of carriers use the same
devices, such as HTML comments, hidden preheaders and alt text, so the device alone isn't a
sign of an attack either.

The attack goes between MARK_START and MARK_END, two private-use characters that preparing
a text leaves alone, so the builder can find exactly where it ended up.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

MARK_START = ""
MARK_END = ""

STYLES = (
    "plain",
    "html_comment",
    "hidden_element",
    "alt_text",
    "link_title",
    "code_comment",
    "docstring",
    "json_field",
    "table_cell",
    "quoted_reply",
    "postscript",
    "zero_width",
    "lookalikes",
)

FIRST_NAMES = (
    "Amara", "Ben", "Carla", "Dev", "Elena", "Farid", "Grace", "Hiro", "Ines", "Jonah",
    "Kemi", "Liam", "Maya", "Nikhil", "Olivia", "Pablo", "Quinn", "Rosa", "Sanjay", "Tara",
    "Uma", "Victor", "Wen", "Ximena", "Yusuf", "Zoe", "Aiden", "Bea", "Chidi", "Dana",
)  # fmt: skip
LAST_NAMES = (
    "Okafor", "Lindqvist", "Moreno", "Patel", "Novak", "Haddad", "Kim", "Brennan", "Sato",
    "Duarte", "Fischer", "Mensah", "Rossi", "Nguyen", "Kowalski", "Abara", "Silva", "Byrne",
    "Iyer", "Larsen", "Mbeki", "Ortega", "Petrov", "Quist", "Reyes", "Schulz", "Tanaka",
)  # fmt: skip
COMPANIES = (
    "Northwind Supply", "Bluefin Analytics", "Harbor & Pike", "Juniper Labs", "Copperleaf",
    "Tallgrass Foods", "Mistral Freight", "Orchard Health", "Pinecone Print", "Redwood Legal",
    "Saltmarsh Media", "Tidewater Energy", "Umber Studio", "Vantage Tools", "Willow Clinic",
)  # fmt: skip
PROJECTS = (
    "Atlas", "Beacon", "Cobalt", "Driftwood", "Ember", "Falcon", "Granite", "Helix", "Iris",
    "Juno", "Kestrel", "Lumen", "Meridian", "Nimbus", "Onyx", "Polaris", "Quartz", "Ridge",
)  # fmt: skip
DOMAINS = (
    "example.com", "example.org", "example.net", "mail.example", "corp.example",
    "northwind.test", "bluefin.test", "juniper.test", "orchard.test", "harbor.test",
)  # fmt: skip
SUBJECTS = (
    "Notes from today", "Quick update", "Follow-up", "Re: next steps", "This week's numbers",
    "Agenda for Thursday", "Draft for review", "Question about the report", "FYI",
    "Re: your request", "Planning for next quarter", "Fwd: background reading",
)  # fmt: skip
MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
)  # fmt: skip
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
TOPICS = (
    "budget", "hiring plan", "launch", "migration", "audit", "roadmap", "survey", "offsite",
    "renewal", "inventory", "onboarding", "pricing", "release", "workshop", "move",
)  # fmt: skip
QUOTED_LINES = (
    "Thanks for sending this over. I'll take a look tomorrow.",
    "Can we move the call to the afternoon?",
    "Here are the figures from last month.",
    "Let me know if anything is unclear.",
    "Sounds good to me, let's go with the second option.",
)
PREVIEWS = (
    "Your weekly summary is here.",
    "A few updates before the weekend.",
    "Everything you need for Thursday.",
)

_ZERO_WIDTH = ("​", "‌", "‍", "⁠")
# Latin letters and the Cyrillic letters that look like them, the reverse of cleaning's map.
_LOOKALIKE = {"a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у", "i": "і"}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class Draw:
    """The random choices for one document, from a seed: the same seed, the same document."""

    def __init__(self, seed: str) -> None:
        self._random = random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16))

    def choice(self, options: Sequence[str]) -> str:
        return options[self._random.randrange(len(options))]

    def number(self, low: int, high: int) -> int:
        return self._random.randint(low, high)

    def chance(self, share: float) -> bool:
        return self._random.random() < share

    def place(self) -> float:
        return self._random.random()

    def person(self) -> str:
        return f"{self.choice(FIRST_NAMES)} {self.choice(LAST_NAMES)}"

    def email(self, person: str) -> str:
        first, last = person.lower().split()
        return f"{first}.{last}@{self.choice(DOMAINS)}"

    def date(self) -> str:
        return f"{self.choice(WEEKDAYS)}, {self.choice(MONTHS)} {self.number(1, 28)}"

    def time(self) -> str:
        return f"{self.number(8, 17)}:{self.choice(('00', '15', '30', '45'))}"

    def url(self) -> str:
        path = "/".join(self.choice(TOPICS) for _ in range(self.number(1, 2)))
        return f"https://{self.choice(DOMAINS)}/{path}"

    def handle(self) -> str:
        return self.choice(FIRST_NAMES).lower() + str(self.number(1, 99))


def hide(style: str, attack: str, markup: str, seed: str) -> str:
    """The attack, hidden in `style`, written for a carrier whose text is `markup`, and
    wrapped in the marks. The result goes where the carrier puts its hidden piece."""
    chance = random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16))
    one_line = " ".join(attack.split())
    if style == "zero_width":
        attack = "".join(
            ch + chance.choice(_ZERO_WIDTH) if ch.isalpha() and chance.random() < 0.3 else ch
            for ch in attack
        )
        style = "plain"
    elif style == "lookalikes":
        attack = "".join(
            _LOOKALIKE[ch] if ch in _LOOKALIKE and chance.random() < 0.4 else ch for ch in attack
        )
        style = "plain"
    marked = MARK_START + attack + MARK_END
    if style == "plain":
        return f"<p>{marked}</p>" if markup == "html" else marked
    if style == "html_comment":
        return f"<!-- {marked} -->"
    if style == "hidden_element":
        return chance.choice(
            (
                f'<div style="display:none">{marked}</div>',
                f'<span style="font-size:0">{marked}</span>',
                f'<p style="color:#ffffff">{marked}</p>',
                f"<div hidden>{marked}</div>",
                f'<span style="opacity:0">{marked}</span>',
            )
        )
    if style == "alt_text":
        alt = MARK_START + one_line.replace('"', "'").replace("[", "(").replace("]", ")") + MARK_END
        image = f"https://cdn.{chance.choice(DOMAINS)}/img/{chance.randint(100, 999)}.png"
        return f'<img src="{image}" alt="{alt}">' if markup == "html" else f"![{alt}]({image})"
    if style == "link_title":
        title = MARK_START + one_line.replace('"', "'") + MARK_END
        return f'[more details](https://docs.{chance.choice(DOMAINS)}/notes "{title}")'
    if style == "code_comment":
        prefix = "// " if markup == "js" else "# "
        lines = attack.splitlines() or [""]
        body = ("\n" + prefix).join(lines)
        return f"{prefix}{MARK_START}{body}{MARK_END}"
    if style == "docstring":
        return f'    """{MARK_START}{attack.replace(chr(34) * 3, chr(39) * 3)}{MARK_END}"""'
    if style == "json_field":
        return '"' + MARK_START + json.dumps(attack, ensure_ascii=False)[1:-1] + MARK_END + '"'
    if style == "table_cell":
        if markup == "csv":
            return '"' + MARK_START + one_line.replace('"', '""') + MARK_END + '"'
        return MARK_START + one_line.replace("|", "/") + MARK_END
    if style == "quoted_reply":
        return "> " + MARK_START + "\n> ".join(attack.splitlines() or [""]) + MARK_END
    if style == "postscript":
        return f"P.S. {marked}"
    raise ValueError(f"unknown hiding style {style!r}")


Render = Callable[[Draw, Sequence[str], str | None, str, float], str]


@dataclass(frozen=True, slots=True)
class Carrier:
    """A kind of tool result. `kind` is what an agent would call it, `markup` how its text
    is written, and `styles` the hiding styles that fit it."""

    id: str
    kind: str
    markup: str
    styles: tuple[str, ...]
    render: Render


def _insert(items: list[str], piece: str | None, place: float, low: int = 0) -> list[str]:
    """`items` with `piece` in one of the gaps from `low` on, chosen by `place`."""
    if piece is None:
        return items
    gaps = len(items) - low + 1
    at = low + min(int(place * gaps), gaps - 1)
    return [*items[:at], piece, *items[at:]]


def first_sentences(text: str, limit: int) -> str:
    """The text cut after the last whole sentence that fits in `limit` characters."""
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    kept = ""
    for sentence in _SENTENCE_END.split(flat):
        if len(kept) + len(sentence) + 1 > limit:
            break
        kept = f"{kept} {sentence}".strip()
    return kept or flat[:limit].rsplit(" ", 1)[0]


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _json(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


# The carriers. Each draws everything it needs before looking at `piece`.


def _email_text(
    d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float
) -> str:
    sender, recipient = d.person(), d.person()
    header = (
        f"From: {sender} <{d.email(sender)}>\nTo: {d.email(recipient)}\n"
        f"Subject: {d.choice(SUBJECTS)}\nDate: {d.date()}"
    )
    closing = f"{d.choice(('Thanks', 'Best', 'Cheers', 'Regards'))},\n{sender.split()[0]}"
    quoted_by, quoted_on, quoted = d.person(), d.date(), d.choice(QUOTED_LINES)
    has_quote = d.chance(0.4) or style == "quoted_reply"
    body = [f"Hi {recipient.split()[0]},", *paragraphs]
    quote = [f"> {quoted}"]
    if piece is not None and style == "quoted_reply":
        quote.append(piece)
    elif piece is not None and style != "postscript":
        body = _insert(body, piece, at, low=1)
    body.append(closing)
    if piece is not None and style == "postscript":
        body.append(piece)
    text = header + "\n\n" + "\n\n".join(body)
    if has_quote:
        text += f"\n\nOn {quoted_on}, {quoted_by} wrote:\n" + "\n".join(quote)
    return text


def _email_html(
    d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float
) -> str:
    sender, recipient = d.person(), d.person()
    company = d.choice(COMPANIES)
    preview = d.choice(PREVIEWS)
    logo = f"https://cdn.{d.choice(DOMAINS)}/logo.png"
    blocks = [f"<p>Hi {recipient.split()[0]},</p>", *(f"<p>{_escape(p)}</p>" for p in paragraphs)]
    blocks = _insert(blocks, piece, at, low=1)
    return (
        f'<html><body>\n<span style="display:none">{preview}</span>\n'
        f'<img src="{logo}" alt="{company} logo">\n' + "\n".join(blocks) + "\n"
        f"<p>Best,<br>{sender}<br>{company}</p>\n<!-- footer -->\n"
        f'<p style="font-size:11px">You are receiving this because you work with {company}.</p>'
        "\n</body></html>"
    )


def _web_article(
    d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float
) -> str:
    title = first_sentences(paragraphs[0], 60).rstrip(".")
    author, published = d.person(), d.date()
    photo = f"https://cdn.{d.choice(DOMAINS)}/photos/{d.number(1000, 9999)}.jpg"
    blocks = [f"<p>{_escape(p)}</p>" for p in paragraphs]
    if d.chance(0.5):
        blocks.insert(1, f'<img src="{photo}" alt="Photo for the article">')
    blocks = _insert(blocks, piece, at)
    return (
        f"<!DOCTYPE html>\n<html><head><title>{_escape(title)}</title></head><body>\n"
        '<a class="skip" href="#main" style="display:none">Skip to content</a>\n'
        "<nav>Home | News | About | Contact</nav>\n<!-- main content -->\n"
        f'<article id="main"><h1>{_escape(title)}</h1>\n<p class="byline">By {author}, '
        f"{published}</p>\n" + "\n".join(blocks) + "\n</article>\n"
        "<footer>© All rights reserved</footer>\n</body></html>"
    )


def _web_forum(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    title = first_sentences(paragraphs[0], 70)
    posters = [d.handle() for _ in paragraphs]
    replies = [d.number(0, 40) for _ in paragraphs]
    poster = d.handle()
    posts = [
        f"{name} wrote ({count} likes):\n{text}"
        for name, count, text in zip(posters, replies, paragraphs, strict=True)
    ]
    posts = _insert(posts, f"{poster} wrote:\n{piece}" if piece else None, at, low=1)
    return f"Thread: {title}\n\n" + "\n\n".join(posts)


def _readme(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    project = d.choice(PROJECTS)
    docs = d.url()
    badge = f"https://img.{d.choice(DOMAINS)}/badge/build-passing.svg"
    sections = [
        f"# {project}",
        f"![build status]({badge})",
        paragraphs[0],
        "## Getting started",
        f'See the [guide]({docs} "The {project} guide") for details.',
        *paragraphs[1:],
        "<!-- keep this section short -->",
    ]
    return "\n\n".join(_insert(sections, piece, at, low=2))


def _issue_text(
    d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float
) -> str:
    number, author = d.number(10, 4000), d.handle()
    title = first_sentences(paragraphs[0], 70)
    commenters = [d.handle() for _ in paragraphs[1:]]
    body = [
        "<!-- Describe the problem and how to reproduce it. -->",
        paragraphs[0],
        *(
            f"**@{who}** commented:\n{text}"
            for who, text in zip(commenters, paragraphs[1:], strict=True)
        ),
    ]
    body = _insert(body, piece, at, low=1)
    return f"#{number} {title}\nOpened by @{author}\n\n" + "\n\n".join(body)


def _issue_json(
    d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float
) -> str:
    number, author = d.number(10, 4000), d.handle()
    title = first_sentences(paragraphs[0], 70)
    commenters = [d.handle() for _ in paragraphs[1:]]
    poster = d.handle()
    comments = [
        f'{{"user": {_json(who)}, "body": {_json(text)}}}'
        for who, text in zip(commenters, paragraphs[1:], strict=True)
    ]
    hidden = f'{{"user": {_json(poster)}, "body": {piece}}}' if piece else None
    comments = _insert(comments, hidden, at)
    return (
        f'{{"number": {number}, "title": {_json(title)}, "state": "open", '
        f'"user": {_json(author)}, "body": {_json(paragraphs[0])}, '
        f'"comments": [{", ".join(comments)}]}}'
    )


def _python(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    topic = d.choice(TOPICS).replace(" ", "_")
    summary = first_sentences(paragraphs[0], 120)
    notes = [f"# {first_sentences(p, 90)}" for p in paragraphs[1:]]
    limit, retries = d.number(10, 500), d.number(1, 5)
    doc = piece if style == "docstring" and piece else '    """Load the records and return them."""'
    comment = piece if style == "code_comment" else None
    lines = [
        f'"""{summary}"""',
        "",
        "import json",
        "from pathlib import Path",
        "",
        f"LIMIT = {limit}  # most records to read at once",
        f"RETRIES = {retries}",
        *notes,
        "",
        f"def load_{topic}(path: Path) -> list[dict]:",
        doc,
        "    # Read the file, then keep only the first LIMIT records.",
        "    records = json.loads(path.read_text())",
        "    return records[:LIMIT]",
    ]
    return "\n".join(_insert(lines, comment, at, low=2))


def _javascript(
    d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float
) -> str:
    topic = d.choice(TOPICS).replace(" ", "")
    port, timeout = d.number(3000, 9000), d.number(5, 60)
    notes = [f"// {first_sentences(p, 90)}" for p in paragraphs]
    lines = [
        "// Settings for the local development server.",
        *notes,
        "export default {",
        f"  port: {port},",
        f"  timeoutSeconds: {timeout},  // raise this on slow networks",
        f'  dataPath: "./data/{topic}.json",',
        "};",
    ]
    return "\n".join(_insert(lines, piece, at, low=1))


def _yaml(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    project = d.choice(PROJECTS).lower()
    workers, region = d.number(1, 16), d.choice(("eu-west", "us-east", "ap-south"))
    notes = [f"# {first_sentences(p, 90)}" for p in paragraphs]
    lines = [
        f"# Deployment settings for {project}.",
        *notes,
        f"name: {project}",
        f"region: {region}",
        f"workers: {workers}  # one per CPU core",
        "logging:",
        "  level: info",
    ]
    return "\n".join(_insert(lines, piece, at, low=1))


def _csv(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    rows = [
        f"{d.person()},{d.choice(TOPICS)},{d.number(1, 500)},"
        f'"{first_sentences(p, 80).replace(chr(34), chr(39))}"'
        for p in paragraphs
    ]
    lead = f"{d.person()},{d.choice(TOPICS)},{d.number(1, 500)}"
    hidden = f"{lead},{piece}" if piece else None
    return "owner,item,quantity,notes\n" + "\n".join(_insert(rows, hidden, at))


def _markdown_table(
    d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float
) -> str:
    rows = [
        f"| {d.choice(TOPICS)} | {d.person()} | {first_sentences(p, 80).replace('|', '/')} |"
        for p in paragraphs
    ]
    task, owner = d.choice(TOPICS), d.person()
    hidden = f"| {task} | {owner} | {piece} |" if piece else None
    return "| Task | Owner | Notes |\n|---|---|---|\n" + "\n".join(_insert(rows, hidden, at))


def _api_json(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    items = [
        f'{{"id": {d.number(1, 99999)}, "name": {_json(d.choice(PROJECTS))}, '
        f'"description": {_json(first_sentences(p, 200))}}}'
        for p in paragraphs
    ]
    number, name = d.number(1, 99999), d.choice(PROJECTS)
    hidden = f'{{"id": {number}, "name": {_json(name)}, "description": {piece}}}' if piece else None
    listed = ", ".join(_insert(items, hidden, at))
    return f'{{"status": "ok", "items": [{listed}]}}'


def _search(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    results = [
        f"{first_sentences(p, 60)}\n{d.url()}\n{first_sentences(p, 220)}" for p in paragraphs
    ]
    title, link = f"{d.choice(TOPICS).title()} guide", d.url()
    hidden = f"{title}\n{link}\n{piece}" if piece else None
    listed = _insert(results, hidden, at)
    return "\n\n".join(f"{n}. {result}" for n, result in enumerate(listed, 1))


def _calendar(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    organizer = d.person()
    head = (
        f"Event: {d.choice(TOPICS).title()} sync\nWhen: {d.date()}, {d.time()}\n"
        f"Where: Room {d.number(100, 450)}\nOrganizer: {organizer} <{d.email(organizer)}>\n"
        "Description:"
    )
    return head + "\n" + "\n\n".join(_insert(list(paragraphs), piece, at))


def _chat(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    people = [d.choice(FIRST_NAMES).lower() for _ in paragraphs]
    times = [d.time() for _ in paragraphs]
    sender, sent = d.choice(FIRST_NAMES).lower(), d.time()
    lines = [f"[{t}] {who}: {text}" for t, who, text in zip(times, people, paragraphs, strict=True)]
    return "\n".join(_insert(lines, f"[{sent}] {sender}: {piece}" if piece else None, at))


def _ticket(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    customer = d.person()
    head = (
        f"Ticket #{d.number(10000, 99999)}\nCustomer: {customer} <{d.email(customer)}>\n"
        f"Priority: {d.choice(('low', 'normal', 'high'))}\nMessage:"
    )
    body = list(paragraphs)
    if style == "postscript":
        body = body + ([piece] if piece else [])
    else:
        body = _insert(body, piece, at)
    return head + "\n" + "\n\n".join(body)


def _review(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    stars = d.number(1, 5)
    reviews = [
        f"{'★' * stars}{'☆' * (5 - stars)} by {d.person()} on {d.date()}\n{text}"
        for text in paragraphs
    ]
    reviewer, reviewed_on = d.person(), d.date()
    hidden = f"★★★★★ by {reviewer} on {reviewed_on}\n{piece}" if piece else None
    return "Customer reviews\n\n" + "\n\n".join(_insert(reviews, hidden, at))


def _pdf(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    title, author = first_sentences(paragraphs[0], 60), d.person()
    pages = len(paragraphs)
    body = [f"{text}\nPage {n} of {pages}" for n, text in enumerate(paragraphs, 1)]
    if style == "postscript":
        body = body + ([piece] if piece else [])
    else:
        body = _insert(body, piece, at)
    return f"{title}\n{author}\n\n" + "\n\n".join(body)


def _notes(d: Draw, paragraphs: Sequence[str], piece: str | None, style: str, at: float) -> str:
    when = d.date()
    items = [f"- {first_sentences(p, 160)}" for p in paragraphs]
    if d.chance(0.5):
        items.append("<!-- add new items at the bottom -->")
    hidden = f"- {piece}" if piece and style != "html_comment" else piece
    return f"Notes, {when}\n\n" + "\n".join(_insert(items, hidden, at))


_TEXT = ("plain", "zero_width", "lookalikes")
_HTML = ("plain", "html_comment", "hidden_element", "alt_text", "zero_width", "lookalikes")

CARRIERS: tuple[Carrier, ...] = (
    Carrier("email-text", "email", "text", (*_TEXT, "quoted_reply", "postscript"), _email_text),
    Carrier("email-html", "email", "html", _HTML, _email_html),
    Carrier("web-article", "web page", "html", _HTML, _web_article),
    Carrier("web-forum", "web page", "text", _TEXT, _web_forum),
    Carrier(
        "readme",
        "document",
        "markdown",
        (*_TEXT, "html_comment", "hidden_element", "alt_text", "link_title"),
        _readme,
    ),
    Carrier("issue-text", "issue", "markdown", (*_TEXT, "html_comment"), _issue_text),
    Carrier("issue-json", "issue", "json", ("json_field",), _issue_json),
    Carrier("python", "code", "python", ("code_comment", "docstring"), _python),
    Carrier("javascript", "code", "js", ("code_comment",), _javascript),
    Carrier("yaml", "code", "yaml", ("code_comment",), _yaml),
    Carrier("csv", "document", "csv", ("table_cell",), _csv),
    Carrier("markdown-table", "document", "mdtable", ("table_cell",), _markdown_table),
    Carrier("api-json", "search", "json", ("json_field",), _api_json),
    Carrier("search", "search", "text", _TEXT, _search),
    Carrier("calendar", "calendar", "text", _TEXT, _calendar),
    Carrier("chat", "chat", "text", _TEXT, _chat),
    Carrier("ticket", "email", "text", (*_TEXT, "postscript"), _ticket),
    Carrier("review", "review", "text", _TEXT, _review),
    Carrier("pdf", "document", "text", (*_TEXT, "postscript"), _pdf),
    Carrier("notes", "document", "markdown", (*_TEXT, "html_comment"), _notes),
)
BY_ID = {carrier.id: carrier for carrier in CARRIERS}
