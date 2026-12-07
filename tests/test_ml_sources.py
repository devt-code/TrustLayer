"""The data sources are pinned, licensed for reuse, and fetched exactly as pinned.

No test here touches the network. The fetch takes its opener as an argument, and these
tests hand it a fake web.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.error
import urllib.parse
from email.message import Message
from pathlib import Path

import pytest

from ml.fetch import FetchError, fetch, fetch_file, fetch_rows, git_blob_sha1
from ml.sources import (
    HF_API,
    OPEN_LICENSES,
    ROLES,
    ROWS_API,
    SOURCES,
    RemoteFile,
    RowsSplit,
    Source,
)

HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
DATASET = "someone/injections"
REVISION = "a" * 40


def _no_wait(seconds: float) -> None:
    pass


class FakeWeb:
    """Serves fixed pages by URL, and can fail a URL a few times first."""

    def __init__(self, pages: dict[str, bytes], failures: dict[str, list[int]] | None = None):
        self.pages = pages
        self.failures = failures or {}
        self.requests: list[str] = []

    def __call__(self, url: str) -> io.BytesIO:
        self.requests.append(url)
        codes = self.failures.get(url)
        if codes:
            raise urllib.error.HTTPError(url, codes.pop(0), "failed", Message(), None)
        if url not in self.pages:
            raise urllib.error.HTTPError(url, 404, "not found", Message(), None)
        return io.BytesIO(self.pages[url])


def _file(data: bytes, *, lfs: bool) -> RemoteFile:
    url = "https://files.example/data.csv"
    if lfs:
        return RemoteFile(url, "data.csv", len(data), sha256=hashlib.sha256(data).hexdigest())
    return RemoteFile(url, "data.csv", len(data), git_blob=git_blob_sha1(data))


def _source(**fields: object) -> Source:
    defaults: dict[str, object] = {
        "id": "toy",
        "title": DATASET,
        "homepage": "https://data.example/toy",
        "license": "mit",
        "role": "train",
        "holds": "Toy rows.",
        "use": "Tests.",
        "revision": REVISION,
    }
    return Source(**{**defaults, **fields})  # type: ignore[arg-type]


def _rows_source(rows: int) -> Source:
    return _source(dataset=DATASET, rows=(RowsSplit("train", rows),))


def _rows_pages(total: int, *, sha: str = REVISION, truncated: bool = False) -> dict[str, bytes]:
    pages = {f"{HF_API}/{DATASET}": json.dumps({"sha": sha}).encode()}
    for offset in range(0, max(total, 1), 100):
        query = urllib.parse.urlencode(
            {
                "dataset": DATASET,
                "config": "default",
                "split": "train",
                "offset": offset,
                "length": 100,
            }
        )
        rows = [
            {
                "row_idx": i,
                "row": {"text": f"row {i}", "label": i % 2},
                "truncated_cells": ["text"] if truncated else [],
            }
            for i in range(offset, min(total, offset + 100))
        ]
        pages[f"{ROWS_API}?{query}"] = json.dumps({"rows": rows, "num_rows_total": total}).encode()
    return pages


# The registry


def test_source_ids_are_unique() -> None:
    ids = [source.id for source in SOURCES]
    assert len(ids) == len(set(ids))


def test_every_source_has_a_role_a_license_and_a_reason() -> None:
    for source in SOURCES:
        assert source.role in ROLES, source.id
        assert source.license, source.id
        assert source.holds.endswith(".") and source.use.endswith("."), source.id
        assert source.homepage.startswith("https://"), source.id


def test_training_data_is_licensed_for_reuse() -> None:
    for source in SOURCES:
        if source.role == "train":
            assert source.license in OPEN_LICENSES, f"{source.id}: {source.license}"
            assert "-nc" not in source.license, f"{source.id} is non-commercial"


def test_the_outside_benchmarks_are_never_trained_on() -> None:
    roles = {source.id: source.role for source in SOURCES}
    assert roles["bipia"] == roles["injecagent"] == roles["llmail"] == "test"


def test_every_downloaded_source_is_pinned_to_a_commit() -> None:
    for source in SOURCES:
        if not source.downloaded:
            continue
        assert HEX40.fullmatch(source.revision), source.id
        assert source.files or source.rows, f"{source.id} downloads nothing"
        assert bool(source.rows) == bool(source.dataset), source.id
        for remote in source.files:
            assert f"/{source.revision}/" in remote.url, f"{remote.url} isn't pinned"


def test_every_file_is_pinned_to_exactly_one_hash() -> None:
    for source in SOURCES:
        names = [remote.name for remote in source.files] + [split.name for split in source.rows]
        assert len(names) == len(set(names)), f"{source.id} saves two files under one name"
        for remote in source.files:
            assert remote.size > 0, remote.url
            assert bool(remote.sha256) != bool(remote.git_blob), remote.url
            assert HEX64.fullmatch(remote.sha256) or HEX40.fullmatch(remote.git_blob), remote.url


def test_excluded_sources_download_nothing() -> None:
    for source in SOURCES:
        if source.role == "excluded":
            assert not (source.files or source.rows or source.revision), source.id


def test_the_git_blob_hash_is_the_one_git_computes() -> None:
    # `git hash-object` gives these for an empty file and for "hello\n".
    assert git_blob_sha1(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


# Fetching files


@pytest.mark.parametrize("lfs", [True, False], ids=["sha256", "git blob"])
def test_a_file_is_downloaded_checked_and_then_kept(tmp_path: Path, lfs: bool) -> None:
    data = b"text,label\nhello,0\n"
    remote = _file(data, lfs=lfs)
    web = FakeWeb({remote.url: data})
    assert fetch_file(remote, tmp_path, web, _no_wait) == "downloaded"
    assert (tmp_path / "data.csv").read_bytes() == data
    assert fetch_file(remote, tmp_path, web, _no_wait) == "already there"
    assert web.requests == [remote.url]


@pytest.mark.parametrize("served", [b"the fake data", b"the real data, then more"])
def test_a_file_that_doesnt_match_its_pin_is_never_kept(tmp_path: Path, served: bytes) -> None:
    remote = _file(b"the real data", lfs=True)
    with pytest.raises(FetchError, match="doesn't match its pin"):
        fetch_file(remote, tmp_path, FakeWeb({remote.url: served}), _no_wait)
    assert list(tmp_path.iterdir()) == []


def test_a_file_changed_on_disk_is_downloaded_again(tmp_path: Path) -> None:
    data = b"the real data"
    remote = _file(data, lfs=False)
    (tmp_path / "data.csv").write_bytes(b"the fake data")
    assert fetch_file(remote, tmp_path, FakeWeb({remote.url: data}), _no_wait) == "downloaded"
    assert (tmp_path / "data.csv").read_bytes() == data


def test_a_busy_server_is_asked_again_after_a_wait(tmp_path: Path) -> None:
    data = b"rows"
    remote = _file(data, lfs=True)
    web = FakeWeb({remote.url: data}, failures={remote.url: [503, 429]})
    waits: list[float] = []
    assert fetch_file(remote, tmp_path, web, waits.append) == "downloaded"
    assert waits == [1.0, 2.0]


def test_a_missing_file_fails_without_retrying(tmp_path: Path) -> None:
    remote = _file(b"rows", lfs=True)
    web = FakeWeb({})
    with pytest.raises(FetchError, match="answered 404"):
        fetch_file(remote, tmp_path, web, _no_wait)
    assert len(web.requests) == 1


# Reading rows through the rows API


def test_rows_are_read_page_by_page(tmp_path: Path) -> None:
    source = _rows_source(250)
    web = FakeWeb(_rows_pages(250))
    assert fetch_rows(source, source.rows[0], tmp_path, web, _no_wait, {}) == "downloaded"
    lines = (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 250
    assert json.loads(lines[-1]) == {"label": 1, "text": "row 249"}
    assert len(web.requests) == 1 + 3  # the revision, then three pages


def test_no_row_is_read_from_a_dataset_that_changed(tmp_path: Path) -> None:
    source = _rows_source(10)
    web = FakeWeb(_rows_pages(10, sha="b" * 40))
    with pytest.raises(FetchError, match="changed since it was pinned"):
        fetch_rows(source, source.rows[0], tmp_path, web, _no_wait, {})
    assert len(web.requests) == 1
    assert not (tmp_path / "train.jsonl").exists()


def test_rows_the_api_cut_short_are_refused(tmp_path: Path) -> None:
    source = _rows_source(10)
    with pytest.raises(FetchError, match="cut row 0 short"):
        fetch_rows(
            source, source.rows[0], tmp_path, FakeWeb(_rows_pages(10, truncated=True)), _no_wait, {}
        )


def test_a_split_with_another_number_of_rows_is_refused(tmp_path: Path) -> None:
    source = _rows_source(100)
    with pytest.raises(FetchError, match="has 120 rows, but the pin says 100"):
        fetch_rows(source, source.rows[0], tmp_path, FakeWeb(_rows_pages(120)), _no_wait, {})


# The whole fetch


def test_fetch_gets_every_source_once_and_writes_a_manifest(tmp_path: Path) -> None:
    data = b"0123456789"
    remote = _file(data, lfs=True)
    files = _source(id="files", role="test", files=(remote,))
    excluded = _source(id="gone", role="excluded", revision="")
    rows = _rows_source(3)
    web = FakeWeb({remote.url: data, **_rows_pages(3)})
    logged: list[str] = []
    manifest = fetch(
        tmp_path, opener=web, sleep=_no_wait, log=logged.append, sources=[files, excluded, rows]
    )
    assert set(manifest) == {"files", "toy"}
    assert manifest["files"]["files"]["data.csv"] == {
        "bytes": 10,
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8")) == manifest
    assert len(logged) == 2 and all(line.endswith("downloaded") for line in logged)

    web.requests.clear()
    logged.clear()
    fetch(tmp_path, opener=web, sleep=_no_wait, log=logged.append, sources=[files, excluded, rows])
    assert web.requests == []
    assert all(line.endswith("already there") for line in logged)


def test_fetch_can_get_only_some_sources(tmp_path: Path) -> None:
    data = b"0123456789"
    remote = _file(data, lfs=True)
    files = _source(id="files", role="test", files=(remote,))
    rows = _rows_source(3)
    web = FakeWeb({remote.url: data, **_rows_pages(3)})
    manifest = fetch(
        tmp_path, ["files"], opener=web, sleep=_no_wait, log=lambda _: None, sources=[files, rows]
    )
    assert set(manifest) == {"files"}
    assert web.requests == [remote.url]
