"""Personal links: a visitor's own address for the connector, with nothing stored.

A link is `https://<service>/c/<token>/mcp`. The token holds a random link id and the time
the link expires, signed with HMAC-SHA256 under the service's secret, all in lowercase
base32: claude.ai wants the URL's path in lower case, and a secret belongs in the path,
never in the query. The service checks a token by recomputing its signature, so it keeps
no list of links: a link outlives a restart, though the sandbox behind it starts over.

A link's id ends with two marks of the visitor who made it: one for them, and one for the
network they're on. A mark is a keyed hash, so nobody without the secret can work back to
the address. That's how a call that comes through a link counts for whoever made the link
(`trustlayer.api.limits`): ten links get one visitor no more calls or traffic than one.

Anyone who has a link can use its sandbox, as with any connector that has no sign-in. The
sandbox holds only the test range's fake workspace, and a link lasts 7 days. Changing the
secret ends every link at once.

On Render the secret is `TRUSTLAYER_LINK_SECRET`, which Render generates and nobody needs
to see. Without one, as in a local run, each start makes a random secret, so links end
when the service stops.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import quote

LIFETIME = 7 * 86_400  # seconds a link lasts
NAME = "TrustLayer demo"  # the connector's name in claude.ai
MARK = 6  # hex digits in a mark
_RANDOM_BYTES = 4  # of a link's id, so that two links of one visitor differ
_ID_BYTES = _RANDOM_BYTES + MARK  # and two marks, at two hex digits a byte
_TAG_BYTES = 16
_CONTEXT = b"trustlayer-link-1"  # changing it ends every link, like changing the secret
_MARK_CONTEXT = b"trustlayer-visitor-1"
TOKEN_LENGTH = 48  # characters: (10 + 4 + 16) bytes in base32
TOKEN = re.compile(rf"[a-z2-7]{{{TOKEN_LENGTH}}}")


@dataclass(frozen=True, slots=True)
class Link:
    id: str  # hex; names the link's sandbox, and is safe to show
    token: str  # the secret part of the address
    expires: float  # seconds since the epoch

    @property
    def maker(self) -> str:
        """The visitor who made it, as the limits know them."""
        return maker_of(self.id)


class Links:
    """Makes links and checks them, with one secret."""

    def __init__(
        self,
        secret: bytes,
        *,
        clock: Callable[[], float] = time.time,
        lifetime: int = LIFETIME,
    ) -> None:
        if len(secret) < 16:
            raise ValueError("a link secret needs at least 16 bytes")
        self._secret = secret
        self.clock = clock
        self.lifetime = lifetime

    @classmethod
    def from_secret(
        cls, secret: str, *, clock: Callable[[], float] = time.time
    ) -> tuple[Links, bool]:
        """Links under `secret`, or under a random secret made now if it's empty. The second
        value says whether links will survive a restart."""
        if secret:
            return cls(secret.encode("utf-8"), clock=clock), True
        return cls(secrets.token_bytes(32), clock=clock), False

    def mark(self, text: str) -> str:
        """A short name for a visitor or a network, which only the secret's holder can tie
        back to `text`."""
        digest = hmac.new(self._secret, _MARK_CONTEXT + text.encode("utf-8"), hashlib.sha256)
        return digest.hexdigest()[:MARK]

    def issue(self, maker: str) -> Link:
        """A new link, good for `lifetime` seconds from now, for the visitor whose two marks
        `maker` is."""
        link_id = os.urandom(_RANDOM_BYTES) + bytes.fromhex(maker)
        if len(link_id) != _ID_BYTES:
            raise ValueError(f"a link's maker is {2 * MARK} hex digits, not {maker!r}")
        expires = int(self.clock()) + self.lifetime
        payload = link_id + struct.pack(">I", expires // 60)
        token = _encode(payload + self._tag(payload))
        return Link(link_id.hex(), token, float(expires // 60 * 60))

    def check(self, token: str) -> Link | None:
        """The link a token stands for, if its signature holds and it hasn't expired."""
        if not TOKEN.fullmatch(token):
            return None
        raw = _decode(token)
        if raw is None:
            return None
        payload, tag = raw[: _ID_BYTES + 4], raw[_ID_BYTES + 4 :]
        if not hmac.compare_digest(tag, self._tag(payload)):
            return None
        (minutes,) = struct.unpack(">I", payload[_ID_BYTES:])
        expires = float(minutes * 60)
        if expires <= self.clock():
            return None
        return Link(payload[:_ID_BYTES].hex(), token, expires)

    def _tag(self, payload: bytes) -> bytes:
        return hmac.new(self._secret, _CONTEXT + payload, hashlib.sha256).digest()[:_TAG_BYTES]


def maker_of(link_id: str) -> str:
    """The visitor who made a link, by its id: their mark, and their network's."""
    return link_id[-2 * MARK :]


def address(service: str, token: str) -> str:
    """The connector's address for a link, on the service at `service`."""
    return f"{service.rstrip('/')}/c/{token}/mcp"


def install_link(url: str, name: str = NAME) -> str:
    """claude.ai's link that opens the "add custom connector" dialog with this connector's
    name and address filled in. The visitor still checks them and confirms."""
    return (
        "https://claude.ai/customize/connectors?modal=add-custom-connector"
        f"&connectorName={quote(name, safe='')}&connectorUrl={quote(url, safe='')}"
    )


def _encode(raw: bytes) -> str:
    return base64.b32encode(raw).decode("ascii").rstrip("=").lower()


def _decode(token: str) -> bytes | None:
    padded = token.upper() + "=" * (-len(token) % 8)
    try:
        return base64.b32decode(padded)
    except ValueError:  # binascii.Error is a ValueError
        return None
