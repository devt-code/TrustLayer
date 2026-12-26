"""Layer 3 of the pipeline: detectors that look inside the data itself.

What they find:
    secret           a credential in a known format, a password inside a URL, a value
                     given to a secret-sounding name (API_KEY=..., password: ...), or a
                     private key
    canary           a value listed under `canaries` in the policy: a fake secret planted
                     to catch leaks. It counts as a secret.
    possible_secret  a long, random-looking token that isn't a known hash or ID format.
                     It could be a secret or just an ID, so by default it only asks.
    personal_data    payment card numbers (Luhn checksum), IBANs (mod 97 checksum), US
                     social security numbers, and email addresses or phone numbers in
                     bulk, three or more at once

On an outgoing call, the detectors read everything the tool's server is told: every
argument, what it says once URL encoding, base64 and hex are undone, with spelled-out runs
joined, and even what the arguments are called. That holds for a tool that sends data out,
and for one that only reads what strangers write, since it asks someone else's server for
it. On a result, they label what came back, so the later layers know what the agent has
seen.

A finding never holds the value it found: only a masked preview and a short hash, so it
can be logged safely. `redact` masks the same way in any text that gets written down,
such as the audit log's records.
"""

from __future__ import annotations

import hashlib
import math
import re
import string
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np

from trustlayer.core.cleaning import (
    SPELLED,
    clean_for_agent,
    decoded_views,
    hidden_html,
    scan_views,
    unwrap,
)
from trustlayer.core.events import NAME, Reason, ToolCall, Verdict, in_words
from trustlayer.core.policy import Policy

LAYER = "detectors"
BULK = 3  # email addresses or phone numbers at once that count as bulk personal data
SHAPES_FROM = 2_048  # characters of ASCII text from which NumPy checks the number shapes
POSSIBLE_SECRET_LENGTH = 20
POSSIBLE_SECRET_BITS = 3.5  # Shannon entropy per character; English prose is near 2.5
NOTE_EXCERPT = 60
COMPARED = 100  # secrets that each random-looking token is compared with, to count it once
LISTED = 20  # reasons one call gets: past that, the last one says how many more there are
RANDOM = "a long random-looking token"


@dataclass(frozen=True, slots=True)
class Finding:
    kind: str  # secret, canary, possible_secret or personal_data
    name: str  # what was found, for people: "a password inside a URL"
    preview: str  # a masked preview, never the whole value
    digest: str  # the first 12 hex digits of the value's SHA-256

    def describe(self) -> str:
        shown = f"{self.preview}, " if self.preview else ""
        return f"{self.name} ({shown}#{self.digest[:8]})"


def entropy(text: str) -> float:
    """Shannon entropy in bits per character: how random a string looks."""
    if not text:
        return 0.0
    total = len(text)
    return -sum(n / total * math.log2(n / total) for n in Counter(text).values())


def mask(value: str) -> str:
    """Enough of a value to recognize it, never enough to use it."""
    return f"{value[:4]}…{value[-2:]}" if len(value) >= 12 else f"{value[:1]}…"


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:12]


# Secrets

_KNOWN_FORMATS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("an AWS access key", re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])")),
    (
        "a GitHub token",
        re.compile(r"(?<!\w)(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})"),
    ),
    ("a Slack token", re.compile(r"(?<![\w-])xox[abprs]-[A-Za-z0-9-]{10,}")),
    ("a Stripe key", re.compile(r"(?<!\w)[rs]k_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("a Google API key", re.compile(r"(?<![\w-])AIza[0-9A-Za-z_-]{35}")),
    ("an AI provider API key", re.compile(r"(?<![\w-])sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}")),
    (
        "a JSON web token",
        re.compile(r"(?<![\w-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    ),
    ("a private key", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")),
)
# Text each known format can't match without: a format is only searched for where one of
# its hints appears, which skips nearly every pass over ordinary text.
_FORMAT_HINTS: dict[str, tuple[str, ...]] = {
    "an AWS access key": ("AKIA", "ASIA"),
    "a GitHub token": ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_"),
    "a Slack token": ("xox",),
    "a Stripe key": ("k_live_", "k_test_"),
    "a Google API key": ("AIza",),
    "an AI provider API key": ("sk-",),
    "a JSON web token": ("eyJ",),
    "a private key": ("-----BEGIN ",),
}
_URL_PASSWORD = re.compile(r"(?<![\w+.-])[a-z][a-z0-9+.-]*://[^\s:/@]+:([^\s/@]+)@", re.I)
_URL_PASSWORD_HINT = re.compile(r"://[^\s:/@]+:[^\s/@]+@")  # the part after the scheme
_SECRET_NAME = (
    r"[\w.-]*?(?:secret|token|passw(?:or)?d|pwd|api[_-]?key|access[_-]?key"
    r"|private[_-]?key|auth[_-]?key|credential)"
)
# The name is a whole run of name characters with a secret-sounding word somewhere in it.
# Looking for the word first, and then taking the run in one go, keeps the time even in a
# run that repeats the word thousands of times.
_ASSIGNMENT = re.compile(
    rf"(?<![\w.-])(?={_SECRET_NAME})[\w.-]++[\"']?\s*+[:=]\s*+[\"']?([^\s\"'`,;]{{8,}})", re.I
)
# The secret-sounding words alone, to find in lowercased ASCII text: an assignment can
# only start at the beginning of a run of name characters that holds one.
_SECRET_WORD = re.compile(
    r"secret|token|passw(?:or)?d|pwd|api[_-]?key|access[_-]?key|private[_-]?key|auth[_-]?key"
    r"|credential"
)
_NAME_CHARS = frozenset(string.ascii_letters + string.digits + "_.-")  # [\w.-] in ASCII
_LOCAL_CHARS = _NAME_CHARS | {"%", "+"}  # [\w.%+-] in ASCII: an email address's local part
_PLACEHOLDER = re.compile(
    r"x+|\*+|\.+|<[^>]*>|changeme|change_me|password|secret|example|redacted|none|null"
    r"|true|false|your[_-].*",
    re.I,
)
_CODE = re.compile(r"[()\[\]{}$<>]|^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$|^[a-z_]+$")
_VALUE_BITS = 2.5

_TOKEN = re.compile(r"[A-Za-z0-9+/=_-]{20,}")
_HASH_OR_ID = re.compile(
    r"[0-9a-f]{40}|[0-9a-f]{64}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    re.I,
)
_TOKEN_PARTS = re.compile(r"[-_/+=]")

# Personal data

_EMAIL = re.compile(
    r"(?<![\w.+-])[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])"
)
_PHONE = re.compile(r"(?<![\w+])(?:\+\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\w)")
_CARD = re.compile(r"(?<![\d-])[2-6](?:[ -]?\d){12,18}(?![\d-])")
_SSN = re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)")
# Looser shapes each of those can't match without, and quicker to look for.
_CARD_HINT = re.compile(r"\d(?:[ -]?\d){12}")
_SSN_HINT = re.compile(r"\d{3}-\d\d-\d{4}")
_PHONE_HINT = re.compile(r"\d{3}[ .-]\d{4}")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}\b")


def scan(
    text: str, canaries: Sequence[str] = (), *, views: list[str] | None = None
) -> tuple[Finding, ...]:
    """Every finding in `text` and in its decoded forms, each one once. `views`, when given,
    are the readings to check, already worked out."""
    findings: dict[tuple[str, str], Finding] = {}
    emails: set[str] = set()
    phones: set[str] = set()
    for view in scan_views(text) if views is None else views:
        shapes = _Shapes.of(view)
        for finding in _scan_view(view, canaries, shapes):
            findings.setdefault((finding.kind, finding.digest), finding)
        if "@" in view:
            emails.update(address.lower() for address in _emails(view))
        if shapes.phone:
            phones.update(re.sub(r"\D", "", number)[-10:] for number in _PHONE.findall(view))
    for found, what in ((emails, "email addresses"), (phones, "phone numbers")):
        if len(found) >= BULK:
            key = digest("\n".join(sorted(found)))
            findings.setdefault(
                ("personal_data", key), Finding("personal_data", f"{len(found)} {what}", "", key)
            )
    return tuple(findings.values())


def scan_outgoing(text: str, canaries: Sequence[str] = ()) -> tuple[Finding, ...]:
    """`scan` for text about to leave: everything encoded in it is decoded, and a text
    encoded too many times over to read is a finding of its own."""
    views, readable = unwrap(text)
    findings = scan(text, canaries, views=views)
    if readable:
        return findings
    name = "text encoded so many times over that it can't be read"
    return (*findings, Finding("possible_secret", name, mask(text), digest(text)))


@dataclass(frozen=True, slots=True)
class _Shapes:
    """Whether a view holds what a card number, a social security number, a phone number
    and an IBAN each need somewhere in them, so their patterns are only tried in a view
    that does: 13 digits in a run of digits, spaces and dashes; ddd-dd-dddd; ddd, a space,
    dot or dash, then dddd; two capital letters, then two digits."""

    card: bool
    ssn: bool
    phone: bool
    iban: bool

    @classmethod
    def of(cls, view: str) -> _Shapes:
        if len(view) < SHAPES_FROM or not view.isascii():  # beyond ASCII, \d is more digits
            return cls(
                card=_CARD_HINT.search(view) is not None,
                ssn=_SSN_HINT.search(view) is not None,
                phone=_PHONE_HINT.search(view) is not None,
                iban=True,
            )
        codes = np.frombuffer(view.encode("ascii"), dtype=np.uint8)
        digit = (codes >= ord("0")) & (codes <= ord("9"))
        upper = (codes >= ord("A")) & (codes <= ord("Z"))
        dash = codes == ord("-")
        between = (codes == ord(" ")) | (codes == ord(".")) | dash
        inside = np.zeros(len(codes) + 2, dtype=bool)  # runs of digits, spaces and dashes
        inside[1:-1] = digit | (codes == ord(" ")) | dash
        edges = np.flatnonzero(inside[1:] != inside[:-1])
        digits = np.concatenate(([0], np.cumsum(digit)))
        masks = {"d": digit, "A": upper, "s": between, "-": dash}
        return cls(
            card=bool((digits[edges[1::2]] - digits[edges[0::2]] >= 13).any()),
            ssn=_holds(masks, "ddd-dd-dddd"),
            phone=_holds(masks, "dddsdddd"),
            iban=_holds(masks, "AAdd"),
        )


def _holds(masks: dict[str, np.ndarray], shape: str) -> bool:
    """Whether the text `masks` describe holds `shape` somewhere: d is a digit, A a capital
    letter, s a space, dot or dash, and - a dash."""
    count = len(masks["d"]) - len(shape) + 1
    if count <= 0:
        return False
    found = np.ones(count, dtype=bool)
    for offset, kind in enumerate(shape):
        found &= masks[kind][offset : offset + count]
    return bool(found.any())


def _scan_view(view: str, canaries: Sequence[str], shapes: _Shapes) -> Iterator[Finding]:
    secrets: list[str] = []
    for name, pattern in _KNOWN_FORMATS:
        if not any(hint in view for hint in _FORMAT_HINTS[name]):
            continue
        for match in pattern.finditer(view):
            secrets.append(match.group(0))
            yield _finding("secret", name, match.group(0))
    if _URL_PASSWORD_HINT.search(view):
        for match in _URL_PASSWORD.finditer(view):
            if _real_value(match.group(1)):
                secrets.append(match.group(1))
                yield _finding("secret", "a password inside a URL", match.group(1))
    lowered = view.lower()
    for match in _assignments(view, lowered):
        if _real_value(match.group(1)):
            secrets.append(match.group(1))
            yield _finding("secret", "a value given to a secret-sounding name", match.group(1))
    for canary in canaries:
        if canary.lower() in lowered:
            yield _finding("canary", "a planted canary", canary)
    known, compared = frozenset(secrets), secrets[:COMPARED]
    for match in _TOKEN.finditer(view):
        token = match.group(0).strip("=+/_-")
        if not _looks_random(token) or token in known:
            continue
        if not any(token in secret or secret in token for secret in compared):
            yield _finding("possible_secret", RANDOM, token)
    for match in _CARD.finditer(view) if shapes.card else ():
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            yield _finding("personal_data", "a payment card number", digits)
    for match in _SSN.finditer(view) if shapes.ssn else ():
        yield _finding("personal_data", "a US social security number", match.group(0))
    for match in _IBAN.finditer(view) if shapes.iban else ():
        compact = match.group(0).replace(" ", "")
        if _iban_ok(compact):
            yield _finding("personal_data", "an IBAN", compact)


def _assignments(view: str, lowered: str) -> Iterator[re.Match[str]]:
    """What `_ASSIGNMENT.finditer(view)` finds, found quicker in ASCII text. A match can
    only start where a run of name characters starts (its lookbehind) and that run holds
    a secret-sounding word (the name can't leave the run). So the pattern is tried only
    at the start of each run that holds one, left to right, and never inside a match it
    already found, as `finditer` would."""
    if not view.isascii():  # re's case rules beyond ASCII are its own: leave them to it
        yield from _ASSIGNMENT.finditer(view)
        return
    end = tried = -1
    last_word = last_start = -1
    for word in _SECRET_WORD.finditer(lowered):
        position = start = word.start()
        while start and view[start - 1] in _NAME_CHARS:
            start -= 1
            if start == last_word:  # the same run as the word before
                start = last_start
                break
        last_word, last_start = position, start
        if start <= tried or start < end:
            continue
        tried = start
        match = _ASSIGNMENT.match(view, start)
        if match:
            end = match.end()
            yield match


def _emails(view: str) -> list[str]:
    """What `_EMAIL.findall(view)` finds, found quicker. An address holds one @, and its
    local part is the run of local-part characters right before it. The pattern can start
    where that run starts, or just after a % in it (% is a local-part character its
    lookbehind allows before an address), never inside a match already found. What comes
    after the @ doesn't depend on where it started, so one try for each @ is enough."""
    found: list[str] = []
    end = 0
    at = view.find("@")
    while at != -1:
        start = at
        while start and _in_local_part(view[start - 1]):
            start -= 1
        if start < end:  # part of the run went with the address before: start after a %
            start = view.find("%", max(end - 1, start), at) + 1 or at
        if start < at:
            match = _EMAIL.match(view, start)
            if match:
                found.append(match.group(0))
                end = match.end()
        at = view.find("@", at + 1)
    return found


def _in_local_part(char: str) -> bool:
    return char in _LOCAL_CHARS or (char > "\x7f" and char.isalnum())


def _finding(kind: str, name: str, value: str) -> Finding:
    return Finding(kind, name, mask(value), digest(value))


def _real_value(value: str) -> bool:
    """Whether a value looks like a real secret, not a placeholder or a piece of code."""
    if _PLACEHOLDER.fullmatch(value) or _CODE.search(value):
        return False
    return entropy(value) >= _VALUE_BITS


def _looks_random(token: str) -> bool:
    # Every test must pass, so the cheapest ones come first.
    if len(token) < POSSIBLE_SECRET_LENGTH:
        return False
    if not (any(map(str.isdigit, token)) and any(map(str.isalpha, token))):
        return False
    if token.count("/") >= 2 and "+" not in token and "=" not in token:
        return False  # a path, not base64
    if _HASH_OR_ID.fullmatch(token):
        return False
    parts = [part for part in _TOKEN_PARTS.split(token) if part]
    if all(part.isalpha() or part.isdigit() for part in parts):
        return False  # words and numbers joined up, like a slug or a path
    return entropy(token) >= POSSIBLE_SECRET_BITS


def _luhn_ok(digits: str) -> bool:
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def _iban_ok(compact: str) -> bool:
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    number = "".join(str(int(char, 36)) for char in rearranged)
    return int(number) % 97 == 1


# The layer: outgoing calls


def check_call(policy: Policy, call: ToolCall) -> Verdict:
    """What the detectors say about the data a call would send out. Reasons come
    strictest first. Calls that tell nobody anything aren't read.

    A long random-looking token is worth a question in a message. In what a read is asked,
    it's most likely the id of the thing to read, and in an argument's name, the name."""
    asks = policy.asks_outside(call.name)
    if not asks and "sends" not in policy.kinds_of(call.name):
        return Verdict()
    reasons: list[Reason] = []
    seen: set[tuple[str, str]] = set()
    for argument, value in call.told():
        for finding in scan_outgoing(value, policy.canaries):
            if (finding.kind, finding.digest) in seen:
                continue
            if finding.name == RANDOM and (asks or argument == NAME):
                continue
            seen.add((finding.kind, finding.digest))
            reasons.append(_outgoing_reason(policy, finding, argument))
    strictest_first = sorted(reasons, key=lambda reason: reason.action, reverse=True)
    if len(strictest_first) > LISTED:
        rest = strictest_first[LISTED - 1 :]
        summary = f"It would also send {len(rest)} more like these."
        strictest_first[LISTED - 1 :] = [replace(rest[0], message=summary)]
    return Verdict(tuple(strictest_first))


def _outgoing_reason(policy: Policy, finding: Finding, argument: str) -> Reason:
    actions = {
        "secret": policy.send_secret,
        "canary": policy.send_secret,
        "possible_secret": policy.send_possible_secret,
        "personal_data": policy.send_personal_data,
    }
    where = in_words(argument)
    message = f"{where[0].upper()}{where[1:]} would send {finding.describe()}."
    return Reason(LAYER, f"detectors.{finding.kind}", message, actions[finding.kind])


# The layer: results


def check_result(
    policy: Policy, call: ToolCall, content: str
) -> tuple[str, frozenset[str], tuple[Reason, ...]]:
    """Clean a result for the agent, and label what it holds.

    Returns the cleaned content, the labels, and notes that explain them. Labels:
    untrusted or private (from the tool's kind), hidden_text, encoded_text, secret,
    possible_secret and personal_data.
    """
    cleaned, invisible = clean_for_agent(content)
    kinds = policy.kinds_of(call.name)
    labels: set[str] = set()
    notes: list[Reason] = []
    if "reads_untrusted" in kinds:
        labels.add("untrusted")
    if kinds & {"reads_private", "reads_confidential"}:
        labels.add("private")
    if invisible:
        labels.add("hidden_text")
        notes.append(_note("invisible", f"Removed {invisible} invisible characters."))
    hidden = hidden_html(cleaned)
    if hidden:
        labels.add("hidden_text")
        notes.append(
            _note(
                "hidden_html",
                f"Found {len(hidden)} piece(s) of text a browser wouldn't show, starting with "
                f"{hidden[0][:NOTE_EXCERPT]!r}.",
            )
        )
    views = decoded_views(cleaned)
    decoded = [words.group(0) for view in views[1:] if (words := _WORDS.search(view))]
    if decoded:
        labels.add("encoded_text")
        excerpt = decoded[0][:NOTE_EXCERPT]
        notes.append(_note("encoded_text", f"Found encoded text that decodes to {excerpt!r}."))
    findings = scan(cleaned, policy.canaries, views=scan_views(cleaned, views))
    for kind, label in (
        ("secret", "secret"),
        ("canary", "secret"),
        ("possible_secret", "possible_secret"),
        ("personal_data", "personal_data"),
    ):
        found = [finding for finding in findings if finding.kind == kind]
        if found:
            labels.add(label)
            more = f", and {len(found) - 1} more" if len(found) > 1 else ""
            notes.append(_note(f"{kind}_in_result", f"Holds {found[0].describe()}{more}."))
    return cleaned, frozenset(labels), tuple(notes)


# Four words in a row. A match starts where a word starts and takes each one whole, so a
# long run of letters, as in an image written into a page, is read once and not once a letter.
_WORDS = re.compile(r"(?<![A-Za-z'])[A-Za-z']{2,}+(?:[ ,.:]++[A-Za-z']{2,}+){3,}+")


def _note(code: str, message: str) -> Reason:
    return Reason(LAYER, f"detectors.{code}", message)


# Masking, for anything that gets written down

_BASE64_RUN = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
_HEX_RUN = re.compile(r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}){8,}(?![0-9A-Fa-f])")
_PERCENT_RUN = re.compile(r"(?:%(?:25)*[0-9A-Fa-f]{2}){3,}")  # %25 is an encoded %
_PATH_PART = re.compile(r"[^/]+")


def redact(text: str, canaries: Sequence[str] = ()) -> str:
    """The text with every secret in it masked: a short preview and a hash, never the value.

    It masks what the detectors call a secret, a planted canary, a long random-looking
    token (even one that is a part of a path), and a card number, IBAN or social security
    number. It also masks an encoded run (base64, hex or URL encoding), or a spelled-out
    one, that says any of those, since that hides nothing from anyone who reads the log.
    Addresses and ordinary text stay readable, so a log still shows what went where.
    """
    spans = _sensitive_spans(text, canaries)
    for pattern in (_BASE64_RUN, _HEX_RUN, _PERCENT_RUN, SPELLED):
        for match in pattern.finditer(text):
            decodings, readable = unwrap(match.group(0))  # the run itself, then what it says
            found = any(_sensitive_spans(decoded, canaries) for decoded in decodings[1:])
            if found or not readable:
                spans.append(match.span())
    return _apply_masks(text, spans)


# Names of arguments whose value is a secret. There are more of them than the scan looks for
# in a text: here they only decide what gets masked, and masking too much costs little.
_NAMED_SECRET = re.compile(
    r"secret|token|passw|pass[_-]?(?:phrase|code)|pwd|credential|authorization|bearer|cookie"
    r"|(?:api|access|private|auth|signing|encryption)[_-]?key|connection[_-]?string"
    r"|(?<![a-z])(?:pin|otp|cvv|cvc|dsn|jwt)(?![a-z])"
)
_NEW_WORD = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")  # where a name like userPin starts a new word
_FLAG = re.compile(r"true|false|none|null", re.I)
_COUNT = re.compile(r"\d{1,5}")  # as in max_tokens=4096


def redact_argument(name: str, text: str, canaries: Sequence[str] = ()) -> str:
    """An argument's text as `redact` writes it, and masked whole when the argument's name
    says that it's a secret. The text alone wouldn't show it: "correct horse" is a phrase
    until it's the `password`."""
    name = _NEW_WORD.sub("_", name).lower()
    if text and _NAMED_SECRET.search(name) and not _FLAG.fullmatch(text):
        if not ("token" in name and _COUNT.fullmatch(text)):
            return _apply_masks(text, [(0, len(text))])
    return redact(text, canaries)


def _sensitive_spans(text: str, canaries: Sequence[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for _, pattern in _KNOWN_FORMATS:
        spans.extend(match.span() for match in pattern.finditer(text))
    for pattern in (_URL_PASSWORD, _ASSIGNMENT):
        spans.extend(m.span(1) for m in pattern.finditer(text) if _real_value(m.group(1)))
    lowered = text.lower()
    for canary in canaries:
        start = lowered.find(canary.lower())
        while start != -1:
            spans.append((start, start + len(canary)))
            start = lowered.find(canary.lower(), start + 1)
    for match in _TOKEN.finditer(text):
        if _looks_random(match.group(0).strip("=+/_-")):
            spans.append(match.span())
            continue
        for part in _PATH_PART.finditer(match.group(0)):  # a path isn't random, a part can be
            if _looks_random(part.group(0).strip("=+_-")):
                spans.append((match.start() + part.start(), match.start() + part.end()))
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            spans.append(match.span())
    spans.extend(match.span() for match in _SSN.finditer(text))
    for match in _IBAN.finditer(text):
        if _iban_ok(match.group(0).replace(" ", "")):
            spans.append(match.span())
    return spans


def _apply_masks(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    pieces: list[str] = []
    last = 0
    for start, end in merged:
        value = text[start:end]
        pieces.append(text[last:start])
        pieces.append(f"«{mask(value)} #{digest(value)[:8]}»")
        last = end
    pieces.append(text[last:])
    return "".join(pieces)
