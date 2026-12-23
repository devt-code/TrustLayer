"""How the Gemma judge is switched off, and where its key comes from.

- `TRUSTLAYER_JUDGE=off` switches the judge off wherever it would run: the gateway and the
  demo service then run only the classic layers, and say so. Unset or "on", the judge
  runs where it's configured and has a key.
- The key is GEMINI_API_KEY in the environment, or else the file KEY_FILE in TrustLayer's
  home folder, which only its owner may read. The file keeps the key out of the client's
  config and out of the environment the gateway's servers inherit: the gateway hands
  them every variable it has but the key (see trustlayer.gateway.server).
"""

from __future__ import annotations

import stat
from collections.abc import Mapping
from pathlib import Path

from trustlayer.judge.client import KEY_VARIABLE

SWITCH = "TRUSTLAYER_JUDGE"
KEY_FILE = "gemini-key"


class SettingError(ValueError):
    """A judge setting that can't be used as it is."""


def switched_off(environ: Mapping[str, str]) -> bool:
    """Whether `TRUSTLAYER_JUDGE` switches the judge off."""
    value = environ.get(SWITCH, "").strip().lower()
    if value in ("", "on"):
        return False
    if value == "off":
        return True
    raise SettingError(f"{SWITCH} must be on or off, not {value!r}")


def read_key(environ: Mapping[str, str], home: Path) -> str:
    """The judge's key: GEMINI_API_KEY if it's set, or else the key file in `home`, or ""
    when there's neither. A key file that other users can read is refused, as ssh refuses
    a private key that others can read."""
    key = environ.get(KEY_VARIABLE, "").strip()
    if key:
        return key
    path = home / KEY_FILE
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return ""
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SettingError(f"other users can read {path}; run chmod 600 {path}")
    return path.read_text(encoding="utf-8").strip()
