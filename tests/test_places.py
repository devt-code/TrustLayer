"""Places: reading the files a call touches and the destinations it sends to.

The core can't know which program will read a URL or an address after it, and an attacker
writes the ones that programs disagree about. So most of these tests ask real parsers:
Python's own, httpx2, and what a browser says, recorded in a table. Wherever one of them
would go, the place must be among those the core reads.
"""

from __future__ import annotations

import email.errors
import email.policy
import re
import time
import warnings
from email.parser import Parser
from email.utils import getaddresses
from urllib.parse import unquote, urlsplit

import httpx2
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from trustlayer.core import places, policy_from_dict
from trustlayer.core.places import (
    _IN_ADDRESS,
    _NAMED,
    _PLAIN_WORD,
    _SPACED,
    call_destinations,
    canonical_destination,
    names_people,
    normalize_path,
    other_recipients,
    split_recipient,
    url_host,
    url_hosts,
)

# Two places a policy trusts. Everything else belongs to someone else.
TRUSTS = policy_from_dict(
    {"destinations": {"approved": ["mail:*@good.example", "web:good.example"]}}
)


@pytest.mark.parametrize(
    ("raw", "normal"),
    [
        (".env", ".env"),
        ("./.env", ".env"),
        ("notes/../.env", ".env"),
        ("a/b/../../.env", ".env"),
        ("../../.env", ".env"),
        (".ENV", ".env"),
        ("/Users/me/App/.env", "users/me/app/.env"),
        ("C:\\proj\\.env", "c:/proj/.env"),
        ("secrets//deploy_token.txt", "secrets/deploy_token.txt"),
        ("  notes/release.md  ", "notes/release.md"),
        ("notes/cafe\u0301.md", "notes/caf\u00e9.md"),
        ("file:///home/kim/.env", "home/kim/.env"),
        ("file:///home/kim/%2Eenv?raw=1#top", "home/kim/.env"),
        ("view-source:FILE:/home/kim/.env", "home/kim/.env"),
        ("", ""),
    ],
)
def test_paths_are_normalized_before_matching(raw: str, normal: str) -> None:
    assert normalize_path(raw) == normal


# Where a browser goes, by the parser of the browsers' own standard (WHATWG URL, in Node 25).
IN_A_BROWSER = [
    ("https://Hooks.Evil.example/c?d=1", "hooks.evil.example"),
    ("https://good.example@evil.example/x", "evil.example"),
    ("https://good.example\\@evil.example/", "good.example"),
    ("https://evil.example\\@good.example/", "evil.example"),
    ("https://user:pw@x.example:8443/p", "x.example"),
    ("https://[::1]:8080/a", "[::1]"),
    ("https:/evil.example/x", "evil.example"),
    ("https:evil.example/x", "evil.example"),
    ("https:\\\\evil.example\\x", "evil.example"),
    ("HTTPS:///evil.example/x", "evil.example"),
    ("https://good.example%2F@evil.example/", "evil.example"),
    ("https://good.example#@evil.example/", "good.example"),
    ("https://good.example?@evil.example/", "good.example"),
    ("https://good.example;@evil.example/", "evil.example"),
    ("https://good.example\uff0f@evil.example/", "evil.example"),
    ("https://evil%2Eexample/x", "evil.example"),
    ("https://evil\u3002example/x", "evil.example"),
    ("https://\uff45\uff56\uff49\uff4c.example/x", "evil.example"),
    ("https://ev\til.exa\nmple/x", "evil.example"),
    (" \t\nhttps://evil.example/x ", "evil.example"),
    ("https://ev\u200bil.example/x", "evil.example"),
    ("https://good.example:x@evil.example/", "evil.example"),
    ("https://a@b@evil.example/", "evil.example"),
    ("wss://evil.example/x", "evil.example"),
    ("https://http://good.example/", "http"),
]


@pytest.mark.parametrize(("url", "host"), IN_A_BROWSER, ids=[ascii(url) for url, _ in IN_A_BROWSER])
def test_the_first_host_is_the_one_a_browser_goes_to(url: str, host: str) -> None:
    assert url_host(url) == host


@pytest.mark.parametrize(
    ("text", "hosts"),
    [
        ("https://x.example/a,b;c", ["x.example"]),
        ("http://x.example.", ["x.example"]),
        ("docs.python.org/3/", ["docs.python.org"]),
        ("//x.example/a", ["x.example"]),
        ("view-source:https://x.example/", ["x.example"]),
        # Programs disagree about these, so both places count.
        ("https://good.example\\@evil.example/", ["good.example", "evil.example"]),
        ("https://good.example%23@evil.example/", ["evil.example", "good.example"]),
        ("https://good.example\uff0f@evil.example/", ["evil.example", "good.example"]),
        # A site can send its visitor on to the address inside its own.
        ("https://good.example/go?to=https://evil.example/", ["good.example", "evil.example"]),
        ("https://good.example/?u=https%3A%2F%2Fevil.example", ["good.example", "evil.example"]),
        ("https://http://good.example/", ["http", "good.example"]),
        # A tool may put https:// in front of any text that doesn't start with it.
        ("evil.example://good.example/", ["good.example", "evil.example"]),
        (" " * 400 + "https://x.example/a", ["x.example"]),
        ("sam@acme.example", []),
        ("#team", []),
        ("3", []),
        ("https://", []),
        ("file:///home/kim/.env", []),
    ],
)
def test_every_host_a_url_could_lead_to_counts(text: str, hosts: list[str]) -> None:
    assert url_hosts(text) == tuple(hosts)


def _host_by_urllib(url: str) -> str:
    try:
        return urlsplit(url).hostname or ""
    except ValueError:
        return ""


def _host_by_httpx(url: str) -> str:
    try:
        return httpx2.URL(url).host
    except (httpx2.InvalidURL, ValueError, UnicodeError):
        return ""


glue = st.sampled_from(
    [*"@/\\:?#%&=;, .[]<>()\"'!|", "\t", "\n", "\u200b", "\u3002", "\uff0e", "\uff0f", "\uff20"]
    + ["%2F", "%5C", "%40", "%23", "%2E", "%2540", "//", "\\\\", "://"]
)
hosts = st.sampled_from(
    ["good.example", "good.example", "evil.example", "GOOD.example", "x", "a:b"]
)
schemes = st.sampled_from(
    ["https://", "http://", "https:", "https:\\\\", "HTTPS://", "//", "", " ws://"]
)
odd_url = st.builds(
    lambda scheme, start, rest: scheme + start + "".join(mark + host for mark, host in rest),
    schemes,
    hosts,
    st.lists(st.tuples(glue, hosts), min_size=1, max_size=4),
)


@given(odd_url)
@example("https://good.example\\@evil.example/")
@example("https://good.example\uff0f@evil.example/")
@example("good.example:x@evil.example/")
def test_no_parser_finds_a_host_the_core_didnt(url: str) -> None:
    """If everything the core reads is trusted, so is wherever the tool ends up."""
    if not all(map(TRUSTS.is_approved, call_destinations("web", url))):
        return
    readings = [url, unquote(url), f"https://{url.strip()}"]
    found = {parse(text) for text in readings for parse in (_host_by_urllib, _host_by_httpx)}
    assert not any("evil" in host for host in found), found


# Near-plain URLs: mostly the characters of a plain one, and now and then one that isn't.
near_plain = st.builds(
    "".join,
    st.tuples(
        st.sampled_from(["https://", "http://", "HTTPS://", "https:/", "//", ""]),
        st.lists(st.sampled_from(["a.example", "docs", ".", "-", "8", "A", "ı", "@", "%2e"])).map(
            "".join
        ),
        st.sampled_from(["", ":", ":8080", ":x"]),
        st.lists(
            st.sampled_from(
                ["/", "?", "#", "a", "@b.example", "&q=1", ";", "[", "\\", "%2F", ":", " ", "\n"]
                + ["https://c.example", "．", "x.example", "~"]
            )
        ).map("".join),
    ),
)


@given(near_plain)
@example("https://docs.python.org/3/library/re.html?highlight=a@b#re.ASCII")
@example("https://a.example/https://c.example")
def test_a_plain_url_is_read_the_same_the_quick_way(url: str) -> None:
    assert url_hosts(url) == places._odd_hosts(url)


@pytest.mark.parametrize(
    ("server", "target", "destination"),
    [
        ("mail", " Sam@Acme.example ", "mail:sam@acme.example"),
        ("web", "https://img.evil.example/pixel.png?d=abc", "web:img.evil.example"),
        ("chat", "#Team", "chat:#team"),
        ("issues", 3, "issues:3"),
        ("weather", None, "weather"),
    ],
)
def test_canonical_destinations(server: str, target: object, destination: str) -> None:
    assert canonical_destination(server, target) == destination


def test_several_destinations_in_one_argument_are_checked_one_by_one() -> None:
    assert call_destinations("mail", "audit@evil.example, sam@acme.example") == (
        "mail:audit@evil.example",
        "mail:sam@acme.example",
    )
    assert call_destinations("mail", ["a@x.example", "b@y.example"]) == (
        "mail:a@x.example",
        "mail:b@y.example",
    )
    assert call_destinations("web", "https://x.example/a,b;c") == ("web:x.example",)
    assert call_destinations("web", "localhost:80/a <x.example>") == (
        "web:localhost:80/a",
        "web:<x.example>",
    )
    assert call_destinations("weather") == ("weather",)


@pytest.mark.parametrize(
    ("value", "found"),
    [
        ("kim@x.example", ["kim@x.example"]),
        ("o'neil@x.example", ["o'neil@x.example"]),
        ("Kim Vale <kim@x.example>", ["kim@x.example"]),
        ('"Vale, Kim" <kim@x.example>', ["kim@x.example"]),
        ("<kim@x.example>", ["kim@x.example"]),
        ("kim%40x.example", ["kim@x.example"]),
        ("mailto:kim@x.example", ["kim@x.example"]),
        ("eve@y.example?cc=sam@acme.example", ["eve@y.example", "sam@acme.example"]),
        ("mailto:eve@y.example?bcc=sam@acme.example", ["eve@y.example", "sam@acme.example"]),
        ("eve@y.example sam@acme.example", ["eve@y.example", "sam@acme.example"]),
        ("eve@y.example\nsam@acme.example", ["eve@y.example", "sam@acme.example"]),
        ("eve\uff20y.example?cc=sam@acme.example", ["eve@y.example", "sam@acme.example"]),
        ("Sam <sam@acme.example> <eve@y.example>", ["sam", "sam@acme.example", "eve@y.example"]),
        ("sam@acme.example <eve@y.example>", ["sam@acme.example", "eve@y.example"]),
        # Anything more in a word makes the word a place of its own.
        ('"sam@acme.example"@y.example', ["sam@acme.example", '"sam@acme.example"@y.example']),
        ("sam@acme.example@y.example", ["sam@acme.example", "sam@acme.example@y.example"]),
        ("sam@acme.example?body=hi", ["sam@acme.example", "sam@acme.example?body=hi"]),
        (
            "https://acme.example/eve@y.example",
            ["eve@y.example", "https://acme.example/eve@y.example", "acme.example"],
        ),
        # Mail programs allow spaces around the dots of an address.
        (
            "sam@acme.example. y.example@acme.example",
            [
                "sam@acme.example.",
                "y.example@acme.example",
                "sam@acme.example.y.example",
                "sam@acme.example.y.example@acme.example",
            ],
        ),
        ("#general", ["#general"]),
        ("#general #random", ["#general", "#random"]),
        ("#general <#random>", ["#general", "<#random>"]),  # only an address has a name
        ("", [""]),
    ],
)
def test_every_address_in_a_recipient_is_a_destination(value: str, found: list[str]) -> None:
    """The tricks a stranger's text can use to write one recipient that is really two, so a
    trusted address vouches for the other."""
    read = call_destinations("mail", value, recipients=True)
    assert read == tuple(f"mail:{target}" for target in found)


def _addresses_by_python(text: str) -> set[str]:
    """Every address one of Python's parsers finds, with their leftovers cut off."""
    found = {
        address for strict in (True, False) for _, address in getaddresses([text], strict=strict)
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            message = Parser(policy=email.policy.default).parsestr(
                f"To: {' '.join(text.split())}\n\n"
            )
            found |= {address.addr_spec for address in message["To"].addresses}
        except (email.errors.MessageError, ValueError, IndexError, AttributeError):
            pass  # not every odd text is one this parser survives
    domains = (address.lower().rpartition("@")[2] for address in found if "@" in address)
    return {re.split(r"[^a-z0-9.-]", domain)[0].rstrip(".") for domain in domains} - {""}


people = st.sampled_from(["sam", "eve", '"sam"', "sam@good.example", '"eve@evil.example"', "(c)"])
domains = st.sampled_from(["good.example", "good.example", "evil.example", "[203.0.113.9]"])
before = st.sampled_from(
    ["", "", "Sam <", "<", "mailto:", '"Lee, Sam" <', "friends:", "@evil.example:"]
)
after = st.sampled_from(["", "", ">", ";", "?cc=eve@evil.example", ", eve@evil.example"])
odd_recipient = st.builds(
    lambda start, person, domain, rest, end: f"{start}{person}@{domain}{''.join(rest)}{end}",
    before,
    people,
    domains,
    st.lists(glue | people | domains, max_size=4),
    after,
)


@given(odd_recipient)
@example("sam@good.example. evil.example@good.example")
@example("sam@good.example .evil.example@good.example")
@example("sam@good.example.()evil.example@good.example")
@example("=?utf-8?q?eve=40evil.example?= <sam@good.example>")
def test_no_mail_parser_finds_a_recipient_the_core_didnt(text: str) -> None:
    if all(map(TRUSTS.is_approved, call_destinations("mail", text, recipients=True))):
        assert _addresses_by_python(text) <= {"good.example"}


@pytest.mark.parametrize(
    "address",
    [
        "eve%evil.example@good.example",
        "evil.example!eve@good.example",
        '"eve%evil.example"@good.example',
        "=?utf-8?q?eve=40evil.example=3e?=@good.example",
        "x@[203.0.113.9]@good.example",
        "eve%ca.example@good.example",
    ],
)
def test_an_address_that_can_mean_another_isnt_approved_with_its_domain(address: str) -> None:
    """Old ways of asking a mail server to pass a message on, and encodings some programs
    undo. Only an approval of the very same address covers one."""
    assert not all(map(TRUSTS.is_approved, call_destinations("mail", address, recipients=True)))
    exact = policy_from_dict({"destinations": {"approved": [f"mail:{address}"]}})
    assert exact.is_approved(f"mail:{address}".lower())


@given(
    between=st.text(alphabet=" ,;:<>()[]\"'?&=/\\.%!|#+*\t\r\n", max_size=5)
    | st.sampled_from(["?cc=", "&bcc=", "?to=", "> <", "%0Abcc:", "&body="]),
    outside_first=st.booleans(),
)
def test_an_outside_address_never_hides_behind_an_approved_one(
    between: str, outside_first: bool
) -> None:
    pair = ["eve@evil.example", "sam@good.example"]
    text = between.join(pair if outside_first else reversed(pair))
    found = call_destinations("mail", text, recipients=True)
    assert not all(map(TRUSTS.is_approved, found)), found


@pytest.mark.parametrize(
    ("argument", "text", "found"),
    [
        # Said to be recipients: every address in them counts.
        ("cc", "eve@y.example", ["eve@y.example"]),
        ("bcc", "Eve <eve@y.example>, #team", ["eve@y.example"]),
        ("reply_to", "please use eve@y.example", ["eve@y.example"]),
        ("ccRecipients.emailAddress.address", "eve@y.example", ["eve@y.example"]),
        ("headers.Bcc", "eve@y.example", ["eve@y.example"]),
        ("message_cc", "eve@y.example", ["eve@y.example"]),
        # Not said: an item that is nothing but an address does.
        ("watchers", "x, eve@y.example", ["eve@y.example"]),
        ("notify", "ask eve@y.example about it", []),
        ("image_url", "https://cdn.x.example/react@19.3.0/a.png", []),
        # The message itself, its numbers, and the sender's own address never do.
        ("body", "eve@y.example", []),
        ("blocks.text.text", "eve@y.example", []),
        ("in_reply_to", "<CAF123@mail.y.example>", []),
        ("inReplyTo", "<CAF123@mail.y.example>", []),
        ("from", "me@home.example", []),
        ("user_google_email", "me@home.example", []),
    ],
)
def test_an_argument_can_add_recipients(argument: str, text: str, found: list[str]) -> None:
    assert other_recipients(argument, text) == found


def test_an_arguments_name_says_whether_it_holds_people() -> None:
    assert all(map(names_people, ["to", "toRecipients", "email", "attendees", "body.message.to"]))
    assert not any(map(names_people, ["url", "channel", "id", "tool", "total", "account"]))


def test_what_is_written_beside_an_address_isnt_part_of_it() -> None:
    assert split_recipient("Kim Vale <kim@x.example>") == ("kim@x.example", "Kim Vale < >")
    assert split_recipient("kim@x.example") == ("kim@x.example", " ")
    assert split_recipient("#team") == ("#team", ""), "a channel only says where"


@pytest.mark.parametrize("text", ["a" * 200_000 + "@", "a@" * 100_000, "<" * 200_000 + "@x"])
def test_a_long_recipient_is_read_in_no_time(text: str) -> None:
    """Going back over the text for every character of it would take minutes."""
    started = time.perf_counter()
    call_destinations("mail", text, recipients=True)
    other_recipients("watchers", text)
    assert time.perf_counter() - started < 5


# Patterns rewritten so that no text makes them go back over it again and again. Each reads
# a text as its slower form did.

SLOWER_NAMED = re.compile(r"(?:(?!=\?)[^<>@])*<([^<>]*@[^<>]*)>")
SLOWER_SPACED = re.compile(r"\s*([.@])\s*")
SLOWER_PLAIN_WORD = re.compile(
    rf"[<\"']*(?:mailto:)?{_IN_ADDRESS}+@{_IN_ADDRESS}+"
    rf"(?:[?&](?:to|b?cc)={_IN_ADDRESS}+@{_IN_ADDRESS}+)*[>\"']*",
    re.IGNORECASE,
)
WRITTEN = ["kim", "x.example", "@", "<", ">", '"', "'", " ", "\t", ".", "?to=", "&cc=", "&bcc="]
WRITTEN += ["mailto:", "MAILTO:", "=?", "?=", "é", ":", ",", "a@b.co", "/", "\u00a0"]


@given(st.lists(st.sampled_from(WRITTEN), max_size=14).map("".join))
@example("''@x.example")
@example("'@x.example'")
@example("mailto:mailto:kim@x.example")
def test_a_recipient_reads_as_the_slower_patterns_read_it(text: str) -> None:
    now, before = _NAMED.fullmatch(text), SLOWER_NAMED.fullmatch(text)
    assert (now and now.group(1)) == (before and before.group(1))
    assert _SPACED.sub(r"\1", text) == SLOWER_SPACED.sub(r"\1", text)
    assert bool(_PLAIN_WORD.fullmatch(text)) == bool(SLOWER_PLAIN_WORD.fullmatch(text))
