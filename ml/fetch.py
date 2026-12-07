"""Download the data that the audit, the dataset builders and training read.

    uv run python -m ml.fetch [--data DIR] [--only ID ...]

The files go to a cache outside the project, ~/.cache/trustlayer/data by default. The
project folder may sync to iCloud, and the data is about 120 MB.

Each file is hashed as it downloads, and it's only moved into place if the hash matches
the pin in ml/sources.py. A file that's already there with the right hash isn't
downloaded again.

The Hub's rows API always serves a dataset's latest revision and can't be pinned. So
before reading any row, the fetch checks that the latest revision is still the pinned
one, and stops if it isn't. The rows are saved as JSON Lines.

At the end, manifest.json records the SHA-256 of every file in the cache, so the audit can
say exactly which bytes it read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO, Any

from ml.sources import HF_API, ROWS_API, SOURCES, RemoteFile, RowsSplit, Source

USER_AGENT = "trustlayer-data-fetch"
PAGE = 100  # rows per request: the most the rows API serves
PAUSE = 0.2  # seconds between requests to the rows API, to be polite
TRIES = 4
RETRY_CODES = frozenset({429, 500, 502, 503, 504})
CHUNK = 1 << 16
MANIFEST = "manifest.json"

Opener = Callable[[str], IO[bytes]]  # takes a URL and returns the response, to be read
Sleep = Callable[[float], None]


class FetchError(RuntimeError):
    """A download failed, or what arrived isn't what the pin says."""


def default_data_dir() -> Path:
    """Where the data lives: $TRUSTLAYER_DATA, or ~/.cache/trustlayer/data."""
    configured = os.environ.get("TRUSTLAYER_DATA")
    return Path(configured) if configured else Path.home() / ".cache" / "trustlayer" / "data"


def open_url(url: str) -> IO[bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=60)


def git_blob_sha1(data: bytes) -> str:
    """The name Git gives a file's contents: the SHA-1 of a short header and the bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class _Hasher:
    """Hashes a file the way its pin needs, as the bytes stream in."""

    def __init__(self, remote: RemoteFile) -> None:
        self._expected = remote.sha256 or remote.git_blob
        if remote.sha256:
            self._hash = hashlib.sha256()
        else:
            self._hash = hashlib.sha1()
            self._hash.update(b"blob %d\0" % remote.size)

    def update(self, chunk: bytes) -> None:
        self._hash.update(chunk)

    def matches(self) -> bool:
        return self._hash.hexdigest() == self._expected


def matches(path: Path, remote: RemoteFile) -> bool:
    """Whether the file at `path` is exactly the pinned file."""
    if not path.is_file() or path.stat().st_size != remote.size:
        return False
    hasher = _Hasher(remote)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            hasher.update(chunk)
    return hasher.matches()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_file(remote: RemoteFile, folder: Path, opener: Opener, sleep: Sleep) -> str:
    """Download one pinned file into `folder`, unless it's already there. Returns what
    happened, for the log."""
    target = folder / remote.name
    if matches(target, remote):
        return "already there"
    folder.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    hasher = _Hasher(remote)
    size = 0
    try:
        with _open(opener, remote.url, sleep) as response, partial.open("wb") as out:
            for chunk in iter(lambda: response.read(CHUNK), b""):
                hasher.update(chunk)
                out.write(chunk)
                size += len(chunk)
        if size != remote.size or not hasher.matches():
            raise FetchError(
                f"{remote.url} doesn't match its pin: got {size:,} bytes, expected "
                f"{remote.size:,} with the pinned hash. Nothing was saved."
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return "downloaded"


def fetch_rows(
    source: Source,
    split: RowsSplit,
    folder: Path,
    opener: Opener,
    sleep: Sleep,
    known: dict[str, Any],
) -> str:
    """Read one split through the rows API into `folder` as JSON Lines, unless the file
    from an earlier fetch is still there unchanged. `known` is this source's entry in the
    manifest of the last fetch."""
    target = folder / split.name
    recorded = (known.get("files") or {}).get(split.name, {}).get("sha256")
    if recorded and known.get("revision") == source.revision and target.is_file():
        if sha256_of(target) == recorded:
            return "already there"
    latest = _json(opener, f"{HF_API}/{source.dataset}", sleep).get("sha")
    if latest != source.revision:
        raise FetchError(
            f"{source.dataset} has changed since it was pinned: it's now at {latest}, and the "
            f"pin is {source.revision}. Look at what changed, then update the pin in "
            "ml/sources.py."
        )
    rows: list[Any] = []
    while len(rows) < split.rows:
        query = urllib.parse.urlencode(
            {
                "dataset": source.dataset,
                "config": split.config,
                "split": split.split,
                "offset": len(rows),
                "length": PAGE,
            }
        )
        page = _json(opener, f"{ROWS_API}?{query}", sleep)
        if page.get("num_rows_total") != split.rows:
            raise FetchError(
                f"{source.dataset} {split.split} has {page.get('num_rows_total')} rows, but the "
                f"pin says {split.rows}."
            )
        items = page.get("rows") or []
        if not items:
            raise FetchError(f"{source.dataset} {split.split} ran out of rows at {len(rows)}.")
        for item in items:
            if item.get("truncated_cells"):
                raise FetchError(
                    f"{source.dataset} {split.split}: the rows API cut row {item.get('row_idx')} "
                    "short, so it can't be used."
                )
            rows.append(item["row"])
        sleep(PAUSE)
    if len(rows) != split.rows:
        raise FetchError(f"{source.dataset} {split.split}: got {len(rows)} rows, not {split.rows}.")
    folder.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    lines = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    partial.write_text(lines, encoding="utf-8")
    partial.replace(target)
    return "downloaded"


def fetch(
    data_dir: Path,
    only: Sequence[str] = (),
    *,
    opener: Opener = open_url,
    sleep: Sleep = time.sleep,
    log: Callable[[str], None] = print,
    sources: Sequence[Source] = SOURCES,
) -> dict[str, Any]:
    """Fetch every source that isn't excluded (or only those named), and return the
    manifest. The manifest is written after each source, so a fetch that fails halfway
    keeps what it already got."""
    manifest = load_manifest(data_dir)
    for source in sources:
        if not source.downloaded or (only and source.id not in only):
            continue
        folder = data_dir / source.id
        for remote in source.files:
            what = fetch_file(remote, folder, opener, sleep)
            log(f"{source.id:<11} {remote.name:<46} {_megabytes(remote.size):>8}  {what}")
        for split in source.rows:
            what = fetch_rows(source, split, folder, opener, sleep, manifest.get(source.id, {}))
            log(f"{source.id:<11} {split.name:<46} {split.rows:>5} rows  {what}")
        manifest[source.id] = _describe(source, folder)
        write_manifest(data_dir, manifest)
    return manifest


def load_manifest(data_dir: Path) -> dict[str, Any]:
    path = data_dir / MANIFEST
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(data_dir: Path, manifest: dict[str, Any]) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / MANIFEST
    ordered = {key: manifest[key] for key in sorted(manifest)}
    path.write_text(json.dumps(ordered, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _describe(source: Source, folder: Path) -> dict[str, Any]:
    names = [remote.name for remote in source.files] + [split.name for split in source.rows]
    files = {
        name: {"bytes": (folder / name).stat().st_size, "sha256": sha256_of(folder / name)}
        for name in names
    }
    return {"revision": source.revision, "files": files}


def _open(opener: Opener, url: str, sleep: Sleep) -> IO[bytes]:
    """Open a URL, retrying when the server is busy or the network hiccups."""
    for attempt in range(TRIES):
        last = attempt == TRIES - 1
        try:
            return opener(url)
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRY_CODES or last:
                raise FetchError(f"{url}: the server answered {exc.code}.") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if last:
                raise FetchError(f"{url}: {exc}") from None
        sleep(2.0**attempt)
    raise AssertionError("unreachable")


def _json(opener: Opener, url: str, sleep: Sleep) -> Any:
    with _open(opener, url, sleep) as response:
        return json.loads(response.read().decode("utf-8"))


def _megabytes(size: int) -> str:
    return f"{size / 1e6:.1f} MB"


def main(argv: Sequence[str] | None = None) -> int:
    downloadable = [source.id for source in SOURCES if source.downloaded]
    parser = argparse.ArgumentParser(prog="python -m ml.fetch", description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=default_data_dir(), help="the data cache")
    parser.add_argument("--only", nargs="*", default=(), choices=downloadable, metavar="ID")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        manifest = fetch(args.data, args.only)
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    fetched = [manifest[name] for name in (args.only or downloadable)]
    files = [entry for source in fetched for entry in source["files"].values()]
    total = sum(entry["bytes"] for entry in files)
    print(
        f"\n{len(files)} files ({_megabytes(total)}) from {len(fetched)} sources are in "
        f"{args.data}, all matching their pins ({time.perf_counter() - started:.1f} s)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
