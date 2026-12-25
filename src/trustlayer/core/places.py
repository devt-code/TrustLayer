"""Places: the files a call touches and the destinations it sends to, read from its
arguments, in the one form that a policy's patterns are matched against.

A path is normalized, so "./notes/../.ENV" is ".env", and so is the end of
"file:///home/kim/.env". A destination is "<server>:<target>", where the target is a URL's
host, or the lowercased address, channel or id. A tool with no destination argument sends
to its own server, so its destination is just the server's name.

Programs don't agree on what an odd URL or address means, and a stranger's text can use
that: the policy trusts the place one program would read, and the tool goes to another.
So every place a value could lead to is a destination, and each is checked on its own:

- A URL's host is read the way browsers read it and the way other programs do, with
  escapes, wide letters and line breaks undone. A URL inside a URL counts too, since the
  site may send the visitor on to it.
- Every address in a recipient counts, wherever it's written: "Kim <kim@x.example>" is one
  destination, and "kim@x.example?cc=sam@y.example" is two. So do the recipients in another
  argument, like a cc.
- An address vouches for nothing but itself. If anything else is written in the same word,
  the whole word is a destination too, and approving "*@y.example" doesn't approve it (see
  `compile_pattern`).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from trustlayer.core.cleaning import clean_for_agent, unquote, visible_start

# A URL that every program reads the same way: plain letters throughout, nothing escaped,
# no URL inside it, and nothing before the host but the scheme. Nearly every one is.
_PLAIN_URL = re.compile(
    r"https?://([a-z0-9.\-]+)(?::[0-9]+)?(?:[/?#][!-$&-9;-\[\]-~]*)?", re.IGNORECASE | re.ASCII
)
# The start of a URL. Browsers need no slashes after the first five, and take either kind.
_SCHEME = re.compile(
    r"(?:view-source:)?(?:(?:https?|wss?|ftp):[/\\]*|(?:[a-z][a-z0-9+.\-]*:)?//)", re.IGNORECASE
)
_BARE_HOST = re.compile(r"(?:[a-z0-9-]+\.)+[a-z]{2,}(?=[:/\\?#]|$)", re.IGNORECASE)
_FILE_URL = re.compile(r"\s*(?:view-source:)?file:", re.IGNORECASE)
_START = 300  # characters that show whether a text is a URL
# Splits a URL before each one inside it.
_URLS = re.compile(r"(?<!view-source:)(?=(?:https?|wss?|ftp)://)", re.IGNORECASE)
_HOST_ENDS = (re.compile(r"[/\\?#]"), re.compile(r"[/?#]"))  # to browsers, to other programs
# Browsers take the full stop of Chinese and Japanese for a dot, and drop these three.
_IN_HOSTS = {ord("。"): ".", ord("\t"): None, ord("\r"): None, ord("\n"): None}

_LIST_SEPARATORS = re.compile(r"[,;\r\n]+")
# "Vale, Kim" <kim@x.example>, and Kim Vale <kim@x.example>: the name isn't a place. One with
# an encoded word in it, like =?utf-8?q?eve=40y.example?=, may be, and so may what's written
# in front of anything but an address.
_QUOTED_NAME = re.compile(r'"(?:(?!=\?)[^"<>@])*"\s*(?=<[^<>]*@)')
_NAMED = re.compile(r"(?:(?!=\?)[^<>@])*+<(?=[^<>@]*@)([^<>]*+)>")
# Mail programs allow spaces around these two in an address. A run of spaces is tried once,
# from its start.
_SPACED = re.compile(r"(?:(?<!\s)\s++)?([.@])\s*+")
# An address, whatever is written around it. It's made of every character that can't end
# one, so a look-alike letter stays part of the address it's in.
_IN_ADDRESS = r"[^\s@,;:<>()\[\]\"?&=/\\]"
_ADDRESS = re.compile(rf"(?<!{_IN_ADDRESS}){_IN_ADDRESS}+@{_IN_ADDRESS}+")
# A word that means nothing but the addresses in it: kim@x.example, <kim@x.example>, or
# mailto:kim@x.example?cc=sam@y.example.
_PLAIN_WORD = re.compile(
    # A local part can be all quotes, like '@x.example: the last of those in front is then it.
    rf"[<\"']*+(?:(?:mailto:)?+{_IN_ADDRESS}++|(?<='))@{_IN_ADDRESS}++"
    rf"(?:[?&](?:to|b?cc)={_IN_ADDRESS}++@{_IN_ADDRESS}++)*+[>\"']*+",
    re.IGNORECASE,
)

# What an argument's name says about the addresses in it. The words of a name are read the
# same in ccRecipients, reply_to and headers.Bcc.
_NAME_WORDS = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")


def _has_word(words: str) -> re.Pattern[str]:
    return re.compile(rf"(?:^|_)(?:{words})(?:_|$)")


_RECIPIENTS = _has_word("to|b?cc|recipients?|replyto|mailto")
_PEOPLE = _has_word(
    "to|b?cc|recipients?|replyto|mailto|e?mails?|attendees?|participants?|invitees?"
)
_MESSAGE_IDS = _has_word("in_reply_to|references?|message_ids?")  # they look like addresses
_NOT_RECIPIENTS = _has_word(
    # The sender's own, then the message itself.
    "from|sender|author|user|username|account|login|profile"
    "|subject|title|body|text|html|markdown|content|message|msg|comment|description|notes?"
    "|summary|payload|data|query"
)


# Paths


def is_file_url(text: str) -> bool:
    """Whether a text is the address of a file on this machine, like file:///home/kim/a.md."""
    return _FILE_URL.match(text) is not None


def normalize_path(raw: str) -> str:
    """One canonical form for a path, so tricks like "./notes/../.ENV" can't dodge a rule.

    Backslashes become slashes, "." and ".." are resolved, repeated slashes collapse, the
    leading slash goes, and letters are lowercased. An accented letter becomes one
    character, since macOS opens the same file for both ways of writing it. A ".." with
    nowhere to go is dropped, which can only make a path match more patterns, never fewer.
    """
    text = raw.strip()
    if url := _FILE_URL.match(text):
        text = unquote(re.split(r"[?#]", text[url.end() :], maxsplit=1)[0])
    parts: list[str] = []
    for part in unicodedata.normalize("NFC", text).replace("\\", "/").split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    return "/".join(parts).lower()


# URLs


def url_hosts(value: str) -> tuple[str, ...]:
    """Every host a URL could lead to, a browser's reading first. None at all for a text
    that isn't a URL, or one that leads to a file.

    Most URLs have one. In "https://good.example@evil.example/" it's evil.example, for every
    program. But a backslash ends the host for a browser and not for Python's own parsers,
    so "https://good.example\\@evil.example/" has two. So does the same URL with a wide slash
    there, which becomes a plain one if a program puts the letters right first."""
    if plain := _PLAIN_URL.fullmatch(value):
        host = plain.group(1).rstrip(".").lower()
        return (host,) if host else ()
    return _odd_hosts(value)


def _odd_hosts(value: str) -> tuple[str, ...]:
    """`url_hosts` for any text at all. For a plain URL it says the same, more slowly."""
    start = _in_hosts(visible_start(value, _START))
    if is_file_url(start) or not (_SCHEME.match(start) or _BARE_HOST.match(start)):
        return ()
    text = _in_hosts(value)
    found: list[str] = []
    for reading in dict.fromkeys((value.translate(_IN_HOSTS).strip(), text, unquote(text))):
        for url in (reading, *_URLS.split(reading)):
            scheme = _SCHEME.match(url)
            rests = [url[scheme.end() :] if scheme else url]
            if scheme and _BARE_HOST.match(url):
                # "evil.example://good.example" goes to evil.example with a tool that puts
                # https:// in front of whatever doesn't start with it.
                rests.append(url)
            for rest in rests:
                found.extend(_host(end.split(rest, maxsplit=1)[0]) for end in _HOST_ENDS)
    return tuple(dict.fromkeys(host for host in found if host))


def url_host(value: str) -> str | None:
    """The host a browser would go to for a URL, or None if `value` isn't a URL."""
    return next(iter(url_hosts(value)), None)


def _in_hosts(text: str) -> str:
    return clean_for_agent(text)[0].translate(_IN_HOSTS).strip()


def _host(authority: str) -> str:
    host = authority.rpartition("@")[2]
    if host.startswith("["):  # an IPv6 address, like [::1]:8080
        host = host.partition("]")[0] + "]"
    else:
        host = host.partition(":")[0]
    return _in_hosts(unquote(host)).rstrip(".").lower()


# Destinations


def canonical_destination(server: str, target: Any = None) -> str:
    """Where a call sends data, in the form destination patterns are matched against."""
    if target is None:
        return server.lower()
    text = str(target).strip()
    return f"{server.lower()}:{url_host(text) or text.lower()}"


def call_destinations(
    server: str, value: Any = None, *, recipients: bool = False
) -> tuple[str, ...]:
    """Every destination in a destination argument.

    A value can name several, as a list or as text like "a@x.example, b@y.example".
    `recipients` says that the argument names people, so no URL in it is only a URL: to a
    mail program, "https://good.example/x@evil.example" is an address at evil.example.
    """
    if value is None:
        return (canonical_destination(server),)
    found: list[str] = []
    for item in value if isinstance(value, list | tuple) else [value]:
        hosts = () if recipients else url_hosts(str(item))
        text = clean_for_agent(str(item))[0].strip()
        found.extend(hosts or _recipients(text) or [""])
        if hosts and not _SCHEME.match(text):  # acme.example/kim@x.example is an address too
            found.extend(_addresses(text))
    return tuple(dict.fromkeys(f"{server.lower()}:{place.lower()}" for place in found))


def names_people(argument: str) -> bool:
    """Whether an argument's name says that it holds a message's recipients."""
    return _PEOPLE.search(_words(argument)) is not None


def is_place(text: str) -> bool:
    """Whether a text holds an address or is a URL, so it can say where data goes."""
    return "@" in unquote(text) or url_host(text) is not None


def other_recipients(argument: str, text: str) -> list[str]:
    """The addresses an argument adds to where a message goes, for one the policy doesn't
    name as its destination.

    Every address counts in a cc, a bcc, a reply_to and the like. Whatever the argument is
    called, so does an item of its list that is nothing but an address, unless the name
    says that it's the message itself or the sender's own address."""
    if "@" not in unquote(text):  # most arguments, answered without reading them closely
        return []
    words = _words(argument)
    named = _RECIPIENTS.search(words)
    if _MESSAGE_IDS.search(words) or (not named and _NOT_RECIPIENTS.search(words)):
        return []
    found: list[str] = []
    for item in _items(clean_for_agent(text)[0]):
        places = _places_in(item)
        if named or all(_ADDRESS.fullmatch(place) for place in places):
            found.extend(place for place in places if "@" in place)
    return found


def split_recipient(text: str) -> tuple[str, str]:
    """A recipient in two parts: its addresses, which say where a message goes, and what's
    written with them, like a name, which goes along as data. A text with no address, like
    a channel, only says where."""
    plain = unquote(clean_for_agent(text)[0])
    addresses = _addresses(plain)
    return (" ".join(addresses), _ADDRESS.sub(" ", plain)) if addresses else (text, "")


def _words(name: str) -> str:
    return "_".join(_NAME_WORDS.findall(name)).lower()


def _recipients(text: str) -> list[str]:
    """Every place a text that isn't a URL names: each address in it, and each word without
    one, like a channel."""
    return [place for item in _items(text) for place in _places_in(item)]


def _items(text: str) -> list[str]:
    return _LIST_SEPARATORS.split(_QUOTED_NAME.sub("", text))


def _places_in(item: str) -> list[str]:
    named = _NAMED.fullmatch(item.strip())
    text = named.group(1) if named else item
    words = dict.fromkeys((*text.split(), *_SPACED.sub(r"\1", text).split()))
    return [place for word in words for place in _places(word)]


def _places(word: str) -> list[str]:
    """Everywhere a word of a recipient could lead: the addresses in it, and the word itself
    if it's anything more than those. Mail to "sam@acme.example"@x.example, with the quotes,
    goes to x.example."""
    plain = unquote(word)
    places = [address for text in dict.fromkeys((plain, word)) for address in _addresses(text)]
    if not _PLAIN_WORD.fullmatch(plain):
        places.extend((word, *url_hosts(word)))
    return places


def _addresses(text: str) -> list[str]:
    return [address.strip("'") for address in _ADDRESS.findall(text)]
