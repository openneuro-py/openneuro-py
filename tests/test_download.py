"""Test downloading and authentication."""

import asyncio
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import niquests
import pytest
from niquests.cookies import RequestsCookieJar, get_cookie_header
from rich.progress import Progress, TaskID
from rich.text import Text

import openneuro
from openneuro import _console, _download, _http, _metadata, _verification
from openneuro._download import (
    _download_file,
    _format_size,
    _retrieve_and_write_to_disk,
    download,
)
from openneuro._models import DatasetFile, Snapshot
from tests.utils import load_json

dataset_id_aws = "ds000246"
tag_aws = "1.0.0"
include_aws = "sub-0001/anat"
exclude_aws: list[str] = []

dataset_id_on = "ds000117"
tag_on = None
include_on = "sub-16/ses-meg"
exclude_on = "*.fif"  # save GBs of downloads

invalid_tag = "abcdefg"


@pytest.mark.network
@pytest.mark.parametrize(
    ("dataset_id", "tag", "include", "exclude"),
    [
        # errors on this one as of 2026/01/19
        pytest.param(
            dataset_id_aws,
            tag_aws,
            include_aws,
            exclude_aws,
            id="aws-ds000246",
            marks=pytest.mark.flaky(reruns=5, reruns_delay=5),
        ),
        pytest.param(dataset_id_on, tag_on, include_on, exclude_on, id="on-ds000117"),
    ],
)
def test_download(tmp_path: Path, dataset_id, tag, include, exclude):
    """Test downloading some files."""
    download(
        dataset=dataset_id,
        tag=tag,
        target_dir=tmp_path,
        include=include,
        exclude=exclude,
    )


@pytest.mark.network
def test_download_invalid_tag(
    tmp_path: Path, dataset_id=dataset_id_on, invalid_tag=invalid_tag
):
    """Test handling of a non-existent tag."""
    with pytest.raises(RuntimeError, match=r"snapshot.*does not exist"):
        download(dataset=dataset_id, tag=invalid_tag, target_dir=tmp_path)


@pytest.mark.network
@pytest.mark.flaky(reruns=5, reruns_delay=5)
def test_resume_download(tmp_path: Path):
    """Test resuming of a dataset download."""
    dataset = "ds000246"
    tag = "1.0.1"
    include = ["CHANGES"]
    download(dataset=dataset, tag=tag, target_dir=tmp_path, include=include)

    # Download some more files
    include = ["sub-0001/meg/*.jpg"]
    download(dataset=dataset, tag=tag, target_dir=tmp_path, include=include)

    # Download from a different revision / tag
    new_tag = "00001"
    include = ["CHANGES"]
    with pytest.raises(FileExistsError, match=f"revision {tag} exists"):
        download(dataset=dataset, tag=new_tag, target_dir=tmp_path, include=include)

    # Try to "resume" from a different dataset
    new_dataset = "ds000117"
    with pytest.raises(
        RuntimeError, match=r"existing dataset.*appears to be different"
    ):
        download(dataset=new_dataset, target_dir=tmp_path, include=include)

    # Remove "DatasetDOI" from JSON
    json_path = tmp_path / "dataset_description.json"
    with json_path.open("r", encoding="utf-8") as f:
        dataset_json = json.load(f)

    del dataset_json["DatasetDOI"]
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(dataset_json, f)

    with pytest.raises(RuntimeError, match=r'does not contain "DatasetDOI"'):
        download(dataset=dataset, target_dir=tmp_path)

    # We should be able to resume a download even if "dataset_description.json"
    # is missing
    json_path.unlink()
    include = ["sub-0001/meg/sub-0001_coordsystem.json"]
    download(dataset=dataset, tag=tag, target_dir=tmp_path, include=include)


@pytest.mark.network
def test_ds000248(tmp_path: Path):
    """Test a dataset for that we ship default excludes."""
    dataset = "ds000248"
    download(dataset=dataset, include=["participants.tsv"], target_dir=tmp_path)


@pytest.mark.network
def test_doi_handling(tmp_path: Path):
    """Test that we can handle DOIs that start with 'doi:`."""
    dataset = "ds000248"
    download(dataset=dataset, include=["participants.tsv"], target_dir=tmp_path)

    # Now inject a `doi:` prefix into the DOI
    dataset_description_path = tmp_path / "dataset_description.json"
    dataset_description_text = dataset_description_path.read_text(encoding="utf-8")
    dataset_description = json.loads(dataset_description_text)
    # Make sure we can dumps to get the same thing back (if they change their
    # indent 4->8 for example, we might try to resume our download of the file
    # and things will break in a challenging way)
    dataset_description_rt = json.dumps(dataset_description, indent=4)
    assert dataset_description_text == dataset_description_rt
    # Ensure the dataset doesn't already have the problematic prefix, then add
    assert not dataset_description["DatasetDOI"].startswith("doi:")
    dataset_description["DatasetDOI"] = "doi:" + dataset_description["DatasetDOI"]
    dataset_description_path.write_text(
        data=json.dumps(dataset_description, indent=4), encoding="utf-8"
    )

    # Try to download again
    download(dataset=dataset, include=["participants.tsv"], target_dir=tmp_path)


@pytest.mark.network
@pytest.mark.restricted
def test_restricted_dataset(tmp_path: Path):
    """Download a restricted dataset using only environment authentication."""
    if not os.getenv("OPENNEURO_API_KEY", "").strip():
        pytest.skip("OPENNEURO_API_KEY environment variable not set")
    download(dataset="ds006412", include="README.txt", target_dir=tmp_path)

    assert (tmp_path / "README.txt").exists()


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://openneuro.org/crn/datasets/ds1/objects/abc?filename=README", True),
        ("https://openneuro.org/crn/graphql", True),
        ("https://s3.amazonaws.com/openneuro.org/ds1/README?versionId=x", False),
        ("https://example.com/openneuro.org", False),
    ],
)
def test_auth_cookie_is_scoped_to_openneuro(
    monkeypatch, capsys, url: str, expected: bool
):
    """The API token must go to openneuro.org and nowhere else.

    Restricted datasets 403 on the file requests unless the token rides along
    (gh-367), but a file's `urls` may be a pre-signed S3 link, and OpenNeuro is
    free to start redirecting elsewhere -- so the jar is domain-scoped rather
    than a plain dict, which cookielib would happily send to any host.
    """
    monkeypatch.setenv("OPENNEURO_API_KEY", "s3cr3t")
    jar = _http.auth_cookies()
    announcement = capsys.readouterr().err
    assert "Using API token" in announcement
    assert "s3cr3t" not in announcement

    header = get_cookie_header(jar, niquests.Request("GET", url).prepare())
    assert header == ("accessToken=s3cr3t" if expected else None)


def test_auth_cookie_empty_without_login():
    """Anonymous use must stay anonymous rather than raise."""
    assert list(_http.auth_cookies()) == []


def _mock_response(
    *chunks: bytes | Exception,
    status: int = 200,
    etag: str | None = None,
    content_range: str | None = None,
) -> AsyncMock:
    """Stream chunks in order, raising any supplied exception mid-response."""
    headers = {}
    if etag is not None:
        headers["etag"] = etag
    if content_range is not None:
        headers["Content-Range"] = content_range
    response = AsyncMock(status_code=status, ok=status < 400, headers=headers)

    async def iter_content(chunk_size=-1, decode_unicode=False):
        async def gen():
            for chunk in chunks:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk

        return gen()

    response.iter_content = iter_content
    return response


def _make_dataset_client(
    *,
    bodies: dict[str, bytes],
    get_status: dict[str, int] | None = None,
    etag: str | None = None,
):
    """Fake `niquests.AsyncSession` serving a whole dataset, keyed by filename.

    `bodies` maps a filename to the bytes its GET yields; `get_status` overrides
    the GET status code for a filename; `etag` is reported by GET.
    """
    get_status = get_status or {}

    quoted_etag = f'"{etag}"' if etag else None

    async def get(url, *, headers=None, timeout=None, stream=None, hooks=None):
        name = next((name for name in bodies if url.endswith(name)), "")
        return _mock_response(
            bodies.get(name, b""), status=get_status.get(name, 200), etag=quoted_etag
        )

    client = AsyncMock()
    client.get = AsyncMock(wraps=get)
    # A real jar, not an AsyncMock child: the auth cookie is merged into the
    # session's jar, and awaiting is not part of that API.
    client.cookies = RequestsCookieJar()
    return client


def test_download_keeps_credentials_across_retries(tmp_path, monkeypatch):
    """Tag lookup, retries, and transfers use the key from the start of the download."""
    monkeypatch.setenv("OPENNEURO_API_KEY", "initial")
    snapshot = {
        "id": "ds000117:1.0.0",
        "files": [
            {"id": "file", "filename": "file", "urls": ["https://openneuro.org/file"]}
        ],
    }
    listing = {"dataset": {"snapshots": [{"id": snapshot["id"]}]}}
    client = _make_dataset_client(bodies={"file": b"hello"})
    with (
        patch("niquests.Session.post") as post,
        patch.object(
            _http.time,
            "sleep",
            side_effect=lambda _: monkeypatch.setenv(
                "OPENNEURO_API_KEY", "replacement"
            ),
        ),
        patch("niquests.AsyncSession") as session,
    ):
        post.side_effect = [
            MagicMock(status_code=503, headers={}),
            MagicMock(status_code=200, json=lambda: {"data": listing}),
            MagicMock(status_code=200, json=lambda: {"data": {"snapshot": snapshot}}),
        ]
        session.return_value.__aenter__.return_value = client
        download(dataset="ds000117", tag="1.0.0", target_dir=tmp_path)

    assert [call.kwargs["cookies"]["accessToken"] for call in post.call_args_list] == [
        "initial",
        "initial",
        "initial",
    ]
    assert client.cookies["accessToken"] == "initial"
    assert (tmp_path / "file").read_bytes() == b"hello"


def _requested_ranges(client):
    """Return one entry per GET, including None for full downloads."""
    return [call.kwargs["headers"].get("Range") for call in client.get.await_args_list]


def _run_download_files(tmp_path: Path, client, files, **kwargs):
    """Drive the real `_download_files` against a fake session."""
    stats = _download._DownloadStats()
    with patch.object(_download.niquests, "AsyncSession") as session:
        session.return_value.__aenter__.return_value = client
        failures = asyncio.run(
            _download._download_files(
                target_dir=tmp_path,
                files=files,
                verify_hash=kwargs.pop("verify_hash", False),
                verify_size=kwargs.pop("verify_size", True),
                max_retries=kwargs.pop("max_retries", 1),
                retry_backoff=0.0,
                max_concurrent_downloads=3,
                debug_hint="test hint",
                stats=stats,
                dataset_id=kwargs.pop("dataset_id", "ds000000"),
                **kwargs,
            )
        )
    return failures, stats


_MD5 = hashlib.md5(b"hello").hexdigest()
_SHA256 = hashlib.sha256(b"hello").hexdigest()
_BLOB = hashlib.sha1(b"blob 5\0hello").hexdigest()


def _snapshot_file(key, *, annexed, size=5, tag=None):
    raw = {
        "id": "ds000246:1.0.1",
        "files": [
            dict(
                filename="file",
                urls=["https://example.org/file"],
                id=key,
                annexed=annexed,
                directory=False,
                size=size,
            )
        ],
    }
    if tag:
        replies = [
            {"data": {"dataset": {"snapshots": [{"id": raw["id"]}]}}},
            {"data": {"snapshot": raw}},
        ]
    else:
        replies = [{"data": {"dataset": {"latestSnapshot": raw}}}]
    with patch.object(_metadata, "_retry_request", side_effect=replies) as query:
        snapshot = _metadata.get_snapshot(dataset_id="ds000246", tag=tag, max_retries=0)
    fields = query.call_args.args[0].split()
    assert "annexed" in fields and "directory" in fields
    return snapshot.files[0]


@pytest.mark.parametrize(
    ("key", "algorithm", "etag"),
    [
        (f"MD5E-s5--{_MD5}.meg4", "md5", "0" * 32 + "-2"),
        (f"SHA256E-s5--{_SHA256}.nii.gz", "sha256", None),
        (_BLOB, "git", hashlib.md5(b"HELLO").hexdigest()),
    ],
)
@pytest.mark.parametrize("body", [b"hello", b"HELLO"])
def test_snapshot_verification(tmp_path, key, algorithm, etag, body):
    """A snapshot hash takes priority even over a plausible but wrong ETag."""
    file = _snapshot_file(key, annexed=algorithm != "git", tag="1.0.1")
    assert file.checksum_algorithm == algorithm
    client = _make_dataset_client(bodies={"file": body}, etag=etag)
    failures, _ = _run_download_files(
        tmp_path, client, [file], verify_hash=True, max_retries=0
    )
    client.head.assert_not_awaited()
    client.get.assert_awaited_once()
    if body == b"hello":
        assert not failures
    else:
        assert "Hash mismatch" in failures[0][1].reason
        assert not (tmp_path / "file").exists()


@pytest.mark.parametrize(
    "key", [f"MD5E-s5--{_MD5}.meg4", f"SHA256E-s5--{_SHA256}.nii.gz", _BLOB]
)
@pytest.mark.parametrize("existing", [b"hello", b"HELLO", b"he", b"HE"])
def test_snapshot_local_bytes(tmp_path, existing, key):
    """Verify local bytes both before skipping and when appending a range."""
    file = _snapshot_file(key, annexed=key != _BLOB)
    target = tmp_path / "file"
    target.write_bytes(existing)
    client = _make_dataset_client(bodies={"file": b"hello"})
    if len(existing) == 2:
        client.get.return_value = _mock_response(
            b"llo", status=206, content_range="bytes 2-4/5"
        )
    failures, stats = _run_download_files(
        tmp_path, client, [file], verify_hash=True, max_retries=0
    )
    client.head.assert_not_awaited()
    if existing == b"hello":
        client.get.assert_not_awaited()
    else:
        assert _requested_ranges(client) == ["bytes=2-" if len(existing) == 2 else None]
    if existing == b"HE":
        assert "Hash mismatch" in failures[0][1].reason
        assert not target.exists()
    else:
        assert not failures
        assert target.read_bytes() == b"hello"
        assert stats.n_bytes == {b"hello": 0, b"HELLO": 5, b"he": 3}[existing]


@pytest.mark.parametrize(
    "size, existing",
    [(None, b"old"), (5, b"too long"), (5, b"wrong")],
    ids=["unknown-size", "oversized", "hash-mismatch"],
)
@pytest.mark.parametrize(
    "status, chunks, reason",
    [
        (404, (), "HTTP 404"),
        (200, (b"he", niquests.ReadTimeout()), "Request timed out"),
        (200, (b'{"error":"busy"}',), "JSON error response"),
        (200, (b"other",), "Hash mismatch"),
    ],
    ids=["404", "timeout", "json", "bad-hash"],
)
def test_failed_replacement_preserves_file(
    tmp_path, size, existing, status, chunks, reason
):
    """Keep the original until the replacement has passed verification."""
    file = _snapshot_file(f"MD5E-s5--{_MD5}", annexed=True, size=size)
    target = tmp_path / "file"
    target.write_bytes(existing)
    client = _make_dataset_client(bodies={})
    client.get.return_value = _mock_response(*chunks, status=status)
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(
            tmp_path, client, [file], verify_hash=True, max_retries=0
        )
    assert len(failures) == 1
    assert reason in failures[0][1].reason
    assert progress.tasks[0].completed == 0
    client.head.assert_not_awaited()
    client.get.assert_awaited_once()
    assert stats.n_files == 0
    assert target.read_bytes() == existing
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("size", [None, 0])
def test_empty_replacement(tmp_path, size):
    """Only replace with an empty file when metadata confirms it is empty."""
    file = _snapshot_file("unknown", annexed=True, size=size)
    target = tmp_path / "file"
    target.write_bytes(b"old")
    client = _make_dataset_client(bodies={"file": b""})
    failures, _ = _run_download_files(
        tmp_path, client, [file], verify_hash=True, max_retries=0
    )
    if size is None:
        assert "Empty response" in failures[0][1].reason
        assert target.read_bytes() == b"old"
    else:
        assert not failures
        assert target.read_bytes() == b""


def test_repeat_empty_download_without_metadata(tmp_path):
    """An empty response can safely replace an already empty file."""
    file = _snapshot_file("unknown", annexed=True, size=None)
    client = _make_dataset_client(bodies={"file": b""})
    for _ in range(2):
        failures, _ = _run_download_files(
            tmp_path, client, [file], verify_hash=True, max_retries=0
        )
        assert not failures
        assert (tmp_path / "file").read_bytes() == b""
    client.head.assert_not_awaited()
    assert client.get.await_count == 2


def test_resume_replacement(tmp_path):
    """Resume the new bytes, not the original, after a short replacement GET."""
    file = _snapshot_file(_BLOB, annexed=False)
    target = tmp_path / "file"
    target.write_bytes(b"wrong")
    client = _make_dataset_client(bodies={})

    async def get(url, *, headers, **kwargs):
        assert target.read_bytes() == b"wrong"
        if headers.get("Range") == "bytes=2-":
            return _mock_response(b"llo", status=206, content_range="bytes 2-4/5")
        return _mock_response(b"he")

    client.get.side_effect = get
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(
            tmp_path, client, [file], verify_hash=True
        )
    assert not failures
    assert client.get.await_count == 2
    assert progress.tasks[0].completed == 5
    assert (stats.n_files, stats.n_bytes) == (1, 5)
    assert target.read_bytes() == b"hello"
    assert list(tmp_path.iterdir()) == [target]


def test_existing_file_verification_is_bounded(tmp_path):
    """Limit local reads independently of the three GET slots in this test."""
    file = _snapshot_file(_BLOB, annexed=False)
    files = [file.model_copy(update={"filename": str(i)}) for i in range(12)]
    for item in files:
        (tmp_path / item.filename).write_bytes(b"hello")

    active = peak = 0
    lock = threading.Lock()
    full = threading.Event()
    file_digest = hashlib.file_digest

    def counted_digest(stream, digest):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 4:
                full.set()
        try:
            # Keep tiny files open until four readers have actually entered.
            assert full.wait(timeout=5)
            return file_digest(stream, digest)
        finally:
            with lock:
                active -= 1

    client = _make_dataset_client(bodies={})
    with patch.object(hashlib, "file_digest", counted_digest):
        failures, stats = _run_download_files(tmp_path, client, files, verify_hash=True)
    assert not failures
    assert stats.n_files == 0
    assert peak == 4


@pytest.mark.parametrize(
    "size, verify_size, detail",
    [
        (5, True, "Only the file size was verified"),
        (5, False, "Neither the file size nor the contents were verified"),
        (None, True, "Neither the file size nor the contents were verified"),
    ],
)
def test_missing_checksum_ignores_etag(tmp_path, capsys, size, verify_size, detail):
    """Report the actual checks once, even after a retry with a plausible ETag."""
    file = _snapshot_file("unknown", annexed=True, size=size)
    client = _make_dataset_client(bodies={})
    client.get.side_effect = [
        niquests.ReadTimeout(),
        _mock_response(b"HELLO", etag=_MD5),
    ]
    failures, stats = _run_download_files(
        tmp_path, client, [file], verify_hash=True, verify_size=verify_size
    )
    assert not failures
    assert (tmp_path / "file").read_bytes() == b"HELLO"
    assert (stats.n_files, stats.n_bytes) == (1, 5)
    client.head.assert_not_awaited()
    assert _requested_ranges(client) == [None, None]
    output = " ".join(capsys.readouterr().err.split())
    assert output.count("No usable checksum for file") == 1
    assert detail in output


@pytest.mark.parametrize("existing", [b"", b"wrong"])
def test_missing_checksum_skips_by_size_without_probes(tmp_path, capsys, existing):
    """Skip matching sizes locally, including zero-byte files."""
    file = _snapshot_file("unknown", annexed=True, size=len(existing))
    target = tmp_path / "file"
    target.write_bytes(existing)
    client = _make_dataset_client(bodies={})
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(
            tmp_path, client, [file], verify_hash=True
        )
    assert not failures
    assert progress.tasks[0].completed == len(existing)
    assert (stats.n_files, stats.n_bytes) == (0, 0)
    client.head.assert_not_awaited()
    client.get.assert_not_awaited()
    assert target.read_bytes() == existing
    assert "based on size alone" in " ".join(capsys.readouterr().err.split())


@pytest.mark.parametrize("key", [_BLOB, "unknown"])
def test_snapshot_verification_disabled(tmp_path, capsys, key):
    """Disabled verification ignores both the snapshot and the ETag."""
    file = _snapshot_file(key, annexed=False)
    client = _make_dataset_client(bodies={"file": b"HELLO"}, etag=_MD5)
    with patch.object(_verification, "make_hasher") as hasher:
        for _ in range(2):
            failures, _ = _run_download_files(
                tmp_path, client, [file], verify_hash=False
            )
            assert not failures
    client.head.assert_not_awaited()
    client.get.assert_awaited_once()
    hasher.assert_not_called()
    assert "No usable checksum" not in capsys.readouterr().err


def test_download_files_collects_failures(tmp_path: Path):
    """Terminal failures are collected while the other files still finish.

    Exercises the real `_download_files` machinery (gh-309), unlike
    `test_partial_download_failure`, which stubs out `_download_file`.
    """
    names = ["ok1.bin", "gone.bin", "short.bin", "ok2.bin", "nourl.bin"]
    files = [
        DatasetFile(
            filename=n,
            # `nourl.bin` has no URLs at all, so it fails before any request.
            urls=None if n == "nourl.bin" else [f"https://example.com/{n}"],
            size=100,
            id=n,
        )
        for n in names
    ]
    failures, stats = _run_download_files(
        tmp_path,
        _make_dataset_client(
            bodies={n: b"x" * 100 for n in names} | {"short.bin": b"x" * 150},
            get_status={"gone.bin": 404},
        ),
        files,
    )

    reasons = {path: exc.reason for path, exc in failures}
    assert set(reasons) == {"gone.bin", "short.bin", "nourl.bin"}
    assert "HTTP 404" in reasons["gone.bin"]
    assert "Size mismatch" in reasons["short.bin"]
    assert "No download URLs" in reasons["nourl.bin"]

    # The healthy files completed despite their neighbours failing.
    for name in ("ok1.bin", "ok2.bin"):
        assert (tmp_path / name).read_bytes() == b"x" * 100
    assert stats.n_files == 2
    assert stats.n_bytes == 200


def test_concurrent_files_resume_independently(tmp_path: Path):
    """Each file can spend its retry and retain its own prefix and checksum."""
    bodies = {"a.txt": b"hello", "b.txt": b"world"}
    files = [
        DatasetFile(
            filename=name,
            urls=[f"https://example.com/{name}"],
            size=len(body),
            id=name,
            checksum=hashlib.md5(body).hexdigest(),
            checksum_algorithm="md5",
        )
        for name, body in bodies.items()
    ]
    ranges = {name: [] for name in bodies}

    async def get(url, *, headers, **kwargs):
        name = url.rsplit("/", 1)[-1]
        body = bodies[name]
        offset = 2 if name == "a.txt" else 3
        ranges[name].append(headers.get("Range"))
        if len(ranges[name]) == 1:
            return _mock_response(body[:offset])
        return _mock_response(
            body[offset:], status=206, content_range=f"bytes {offset}-4/5"
        )

    client = _make_dataset_client(bodies={})
    client.get.side_effect = get
    failures, stats = _run_download_files(tmp_path, client, files, verify_hash=True)

    assert not failures
    assert ranges == {"a.txt": [None, "bytes=2-"], "b.txt": [None, "bytes=3-"]}
    assert (stats.n_files, stats.n_bytes) == (2, 10)
    for name, body in bodies.items():
        assert (tmp_path / name).read_bytes() == body


@pytest.mark.parametrize("cli", [False, True], ids=["library", "cli"])
@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("status", "HTTP 403"),
        ("stream", "ChunkedEncodingError"),
        ("unexpected", "HTTPError: HTTP 401"),
        ("body", "JSON error response"),
        ("range", "Invalid Content-Range"),
    ],
)
def test_signed_url_diagnostics(
    tmp_path, monkeypatch, capsys, caplog, cli, failure, reason
):
    """Only requests, never diagnostics, may contain the signed URL."""
    monkeypatch.setattr(_console, "_RUNNING_FROM_CLI", cli)
    monkeypatch.setattr(_console.logger, "propagate", True)
    url = (
        "https://fakeuser:fakepass@storage.invalid/privatekey"
        "?X-Amz-Signature=fakesig&token=faketoken#fakefragment"
    )
    name = "sub-01/data.bin"
    file = DatasetFile(filename=name, urls=[url], size=1000, id=name)
    client = _make_dataset_client(bodies={})
    if failure == "status":
        client.get.return_value = _mock_response(status=403)
    elif failure == "stream":
        client.get.return_value = _mock_response(
            niquests.exceptions.ChunkedEncodingError(f"Reading {url} failed")
        )
    elif failure == "unexpected":
        client.get.side_effect = niquests.HTTPError(
            f"Unauthorized for {url}", response=_mock_response(status=401)
        )
    elif failure == "body":
        client.get.return_value = _mock_response(json.dumps({"error": url}).encode())
    else:
        (tmp_path / name).parent.mkdir()
        (tmp_path / name).write_bytes(b"partial")
        client.get.return_value = _mock_response(status=206, content_range=url)

    failures, _ = _run_download_files(tmp_path, client, [file])
    assert client.get.await_count
    assert all(call.args == (url,) for call in client.get.await_args_list)
    immediate = capsys.readouterr().err
    with pytest.raises(RuntimeError, match="Failed to download 1 file"):
        _download._print_download_failures(failures)
    summary = capsys.readouterr().err
    assert ("https://github.com/openneuro-py/openneuro-py/issues" in summary) is cli
    for output in (immediate, summary, caplog.text):
        assert "fake" not in output
        assert "privatekey" not in output
    assert name in summary and reason in summary and "storage.invalid" in summary
    if failure != "unexpected":
        assert name in immediate and reason in immediate
    if failure in ("stream", "body", "range"):
        assert "Retrying" in immediate
    if not cli:
        assert reason in caplog.text and name in caplog.text


@pytest.mark.parametrize(
    "chunk, reason",
    [
        (b'{"error":"busy"}', "Server busy"),
        (b'{"error":"Permission denied"}', "Permission denied"),
        (
            niquests.exceptions.ChunkedEncodingError("Response ended prematurely"),
            "Response ended prematurely",
        ),
        (
            b'{"error":"Permission denied: https://storage.invalid/?token=fake"}',
            "JSON error response",
        ),
        (
            niquests.exceptions.ChunkedEncodingError(
                "Response ended prematurely at https://storage.invalid/?token=fake"
            ),
            "Response ended prematurely",
        ),
    ],
)
def test_unsigned_url_diagnostics(tmp_path, monkeypatch, capsys, caplog, chunk, reason):
    """Keep useful categories, but an unsigned URL may redirect to a signed one."""
    monkeypatch.setattr(_console.logger, "propagate", True)
    url = "https://openneuro.org/crn/data.bin"
    file = DatasetFile(filename="data.bin", urls=[url], size=1000, id="data")
    client = _make_dataset_client(bodies={})
    client.get.return_value = _mock_response(chunk)

    failures, _ = _run_download_files(tmp_path, client, [file])
    assert reason in failures[0][1].reason
    assert any(reason in msg and "Retrying" in msg for msg in caplog.messages)
    with pytest.raises(RuntimeError, match="Failed to download 1 file"):
        _download._print_download_failures(failures)
    for output in (capsys.readouterr().err, caplog.text):
        assert reason in output
        assert "storage.invalid" not in output and "fake" not in output


@pytest.mark.parametrize(
    "url",
    [
        "https://[broken/file?token=fake",
        "https://fakeuser:fake/pass@storage.invalid/privatekey",
    ],
)
def test_malformed_download_url(capsys, url):
    """A malformed host must neither hide the original error nor leak the URL."""
    error = _download._DownloadError(reason="ValueError", hint="", url=url)
    with pytest.raises(RuntimeError, match="Failed to download 1 file"):
        _download._print_download_failures([("data.bin", error)])
    summary = capsys.readouterr().err
    assert "data.bin" in summary and "ValueError" in summary
    assert "Host:" not in summary
    assert "broken" not in summary and "fake" not in summary


def test_unexpected_exception_keeps_its_type(tmp_path: Path):
    """A non-_DownloadError escaping a task is reported with its type.

    These are bugs rather than download failures, and a bare message says very
    little without the exception class that produced it.
    """
    name = "boom.bin"
    files = [
        DatasetFile(
            filename=name, urls=[f"https://example.com/{name}"], size=1, id=name
        )
    ]

    async def explode(**kwargs):
        raise KeyError("urls")

    with patch.object(_download, "_download_file", side_effect=explode):
        failures, _ = _run_download_files(
            tmp_path, _make_dataset_client(bodies={}), files
        )

    assert [path for path, _ in failures] == [name]
    assert failures[0][1].reason == "KeyError: 'urls'"


def test_all_files_missing_urls(tmp_path: Path):
    """Every file failing before any request still returns a clean summary."""
    names = ["a.bin", "b.bin"]
    files = [DatasetFile(filename=n, urls=None, size=100, id=n) for n in names]

    failures, stats = _run_download_files(
        tmp_path, _make_dataset_client(bodies={}), files
    )

    assert [path for path, _ in failures] == names
    assert all("No download URLs" in exc.reason for _, exc in failures)
    assert stats.n_files == 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "bad", ["../x", "a/../../x", "/etc/passwd", "C:\\x", "C:x", "\\foo", "\\\\s\\s", ""]
)
def test_validated_outfile(tmp_path: Path, bad: str):
    """Remote metadata must not be able to write outside the target directory."""
    validate = partial(
        _download._validated_outfile, target_dir=tmp_path, dataset_id="ds000000"
    )
    with pytest.raises(RuntimeError, match="open an issue"):
        validate(bad)
    assert validate("sub/dir/f") == tmp_path / "sub/dir/f"


def test_download_files_rejects_escaping_paths(tmp_path: Path):
    """The pipeline itself must refuse a bad name before writing anything."""
    target_dir = tmp_path / "ds000000"
    target_dir.mkdir()
    files = [
        DatasetFile(filename="../x", urls=["https://example.com/x"], size=1, id="x")
    ]

    with pytest.raises(RuntimeError, match="open an issue"):
        _run_download_files(target_dir, _make_dataset_client(bodies={}), files)

    assert list(tmp_path.iterdir()) == [target_dir]
    assert not list(target_dir.iterdir())


def test_download_files_accepts_nested_paths(tmp_path: Path):
    """The usual dataset layout keeps working, parent directories included."""
    name = "sub/dir/file.txt"
    files = [
        DatasetFile(filename=name, urls=[f"https://example.com/{name}"], size=4, id="x")
    ]

    failures, _ = _run_download_files(
        tmp_path, _make_dataset_client(bodies={name: b"abcd"}), files
    )

    assert not failures
    assert (tmp_path / name).read_bytes() == b"abcd"


@pytest.mark.parametrize("extra_bytes", [0, 10])
def test_json_error_body_is_never_silently_accepted(tmp_path: Path, extra_bytes: int):
    """An error blob must not be mistaken for the file on a later attempt.

    The server sometimes returns `{"error": ...}` instead of the data. That is
    retryable, but if the blob is left on disk and its size happens to match the
    declared size, the next attempt sees a complete file and skips -- reporting
    success while the blob stays on disk. No checksum is available here.
    """
    blob = b'{"error": "an unknown error occurred accessing this file"}'
    name = "tiny.json"
    files = [
        DatasetFile(
            filename=name,
            urls=[f"https://example.com/{name}"],
            size=len(blob) + extra_bytes,
            id=name,
        )
    ]
    failures, stats = _run_download_files(
        tmp_path,
        _make_dataset_client(bodies={name: blob}),
        files,
        verify_hash=True,
    )

    assert len(failures) == 1
    assert "JSON error response" in failures[0][1].reason
    assert not (tmp_path / name).exists()
    assert stats.n_files == 0


def test_terminal_failure_reported_immediately(tmp_path: Path):
    """Terminal failures are announced as they happen, not only at the end.

    The end-of-run summary can be hours away on a large dataset, and a 404 has
    no retries to report, so it would otherwise be silent (gh-309).
    """
    names = ["gone.bin", "ok.bin"]
    files = [
        DatasetFile(filename=n, urls=[f"https://example.com/{n}"], size=100, id=n)
        for n in names
    ]
    said: list[str] = []

    def record(msg: str, **kwargs: object) -> None:
        said.append(msg)

    with patch.object(_download, "cprint", side_effect=record):
        failures, _ = _run_download_files(
            tmp_path,
            _make_dataset_client(
                bodies={n: b"x" * 100 for n in names}, get_status={"gone.bin": 404}
            ),
            files,
        )

    assert len(failures) == 1
    # Announced by _download_file, i.e. before _download_files even returns.
    assert any("gone.bin" in msg and "HTTP 404" in msg for msg in said)
    assert not any("ok.bin" in msg for msg in said)


@pytest.mark.parametrize(
    "first_body", [b"wrong", b'{"error":"busy"}', b"too long", b""]
)
@pytest.mark.parametrize("retry_body", [b"hello", b"wrong"])
def test_hash_mismatch_retry(tmp_path: Path, first_body, retry_body):
    """Discard bad responses and verify the retry against the snapshot."""
    target = tmp_path / "file"
    file = _snapshot_file(f"MD5E-s5--{_MD5}", annexed=True)
    client = _make_dataset_client(bodies={})
    client.get.side_effect = [_mock_response(first_body), _mock_response(retry_body)]
    failures, stats = _run_download_files(
        tmp_path, client, [file], verify_hash=True, max_retries=1
    )

    client.head.assert_not_awaited()
    assert client.get.await_count == 2
    assert "Range" not in client.get.await_args.kwargs["headers"]
    if retry_body == b"hello":
        assert not failures
        assert target.read_bytes() == retry_body
        assert (stats.n_files, stats.n_bytes) == (1, 5)
    else:
        assert len(failures) == 1
        assert "Hash mismatch" in failures[0][1].reason
        assert not target.exists()


@pytest.mark.parametrize(
    "existing, body",
    [(None, b"hello"), (b"he", b"hello"), (b"wrong", b"hello"), (b"wrong", b"other")],
)
@pytest.mark.parametrize("timeout", [False, True])
def test_checksum_after_json_error(tmp_path, existing, body, timeout):
    """A JSON error must not disable verification of a replacement."""
    file = _snapshot_file(f"MD5E-s5--{_MD5}", annexed=True)
    target = tmp_path / "file"
    if existing is not None:
        target.write_bytes(existing)
    client = _make_dataset_client(bodies={})
    error = b'{"error":"busy"}'
    ending = niquests.ReadTimeout() if timeout else b""
    client.get.side_effect = [
        _mock_response(error, ending),
        _mock_response(body),
    ]
    failures, _ = _run_download_files(tmp_path, client, [file], verify_hash=True)
    assert client.get.await_count == 2
    if body != b"hello":
        assert f"expected {_MD5}" in failures[0][1].reason
        assert target.read_bytes() == existing
    else:
        assert not failures
        assert target.read_bytes() == body


@pytest.mark.parametrize("existing", [None, b"original content"])
@pytest.mark.parametrize("max_retries", [0, 1])
def test_interrupted_json_error_matches_size(tmp_path, existing, max_retries):
    """Even a matching size must not make an error body a valid file."""
    error = b'{"error":"busy"}'
    body = b"x" * len(error)
    digest = hashlib.md5(body).hexdigest()
    file = _snapshot_file(f"MD5E-s{len(body)}--{digest}", annexed=True, size=len(body))
    target = tmp_path / "file"
    if existing is not None:
        target.write_bytes(existing)
    client = _make_dataset_client(bodies={})
    client.get.side_effect = [
        _mock_response(
            error[:5],
            error[5:],
            niquests.ReadTimeout(),
        ),
        _mock_response(body),
    ]
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(
            tmp_path, client, [file], verify_hash=True, max_retries=max_retries
        )
    assert client.get.await_count == 1 + max_retries
    if max_retries:
        assert not failures
        assert target.read_bytes() == body
        assert stats.n_bytes == progress.tasks[0].completed == len(body)
    else:
        assert "JSON error response" in failures[0][1].reason
        assert (target.read_bytes() if target.exists() else None) == existing
        assert stats.n_bytes == progress.tasks[0].completed == 0


@pytest.mark.parametrize("cli", [False, True])
@pytest.mark.parametrize("show_progress", [True, False])
def test_download_progress(tmp_path, capsys, cli, show_progress):
    """Only the bars disappear when progress is disabled via Python or the CLI."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    body = b"x" * 8710
    file = _snapshot_file("unknown", annexed=True, size=len(body))
    snapshot = Snapshot(id="ds000246:1.0.1", files=[file])
    with (
        patch.object(_metadata, "get_snapshot", return_value=snapshot),
        patch.object(_download.niquests, "AsyncSession") as session,
    ):
        session.return_value.__aenter__.return_value = _make_dataset_client(
            bodies={"file": body}
        )
        if cli:
            args = [
                "download",
                "--dataset=ds000246",
                f"--target-dir={tmp_path}",
                "--source=openneuro",
            ]
            if not show_progress:
                args.append("--no-progress")
            result = CliRunner().invoke(app, args)
            assert result.exit_code == 0, result.output
            assert not result.stdout
            output = result.stderr
        else:
            run_download = partial(
                openneuro.download,
                dataset="ds000246",
                target_dir=tmp_path,
                source="openneuro",
            )
            if show_progress:
                run_download()
            else:
                run_download(progress=False)
            output = capsys.readouterr().err

    assert str(tmp_path.resolve()) in output.replace("\n", "")
    output = " ".join(output.split())
    assert (f"Hello! This is openneuro-py {openneuro.__version__}." in output) is cli
    assert ("Please enjoy your brains." in output) is cli
    assert "github.com/openneuro-py/openneuro-py/issues" not in output
    assert ("Overall" in output) is show_progress
    assert "ds000246 from OpenNeuro" in output
    assert "Revision: 1.0.1" in output
    assert "Selected 1 file (8.7 kB total)" in output
    if show_progress:
        assert "8.7/8.7 kB" in output
    assert "No usable checksum" in output
    assert "Downloaded 1 file (8.7 kB)." in output
    assert "already present" not in output
    assert (tmp_path / "file").read_bytes() == body


def test_download_rerun(tmp_path, monkeypatch, capsys):
    """Selected size includes local files, but transfer stats do not."""
    monkeypatch.delenv("OPENNEURO_SOURCE", raising=False)
    monkeypatch.chdir(tmp_path)
    target = tmp_path.resolve() / "ds000246"
    target.mkdir()
    (target / "file").write_bytes(b"hello")
    files = [
        _snapshot_file("unknown", annexed=True),
        DatasetFile(id="new", filename="new", urls=["https://x/new"], size=3),
        DatasetFile(id="other", filename="other", size=100),
    ]
    snapshot = Snapshot(id="ds000246:1.0.0", files=files)
    client = _make_dataset_client(bodies={"new": b"abc"})
    with (
        patch.object(_metadata, "get_snapshot", return_value=snapshot) as lookup,
        patch.object(_download.niquests, "AsyncSession") as session,
    ):
        session.return_value.__aenter__.return_value = client
        for expected in (
            "Downloaded 1 file (3 B). 1 file already present.",
            "All 2 files are already present.",
        ):
            download(dataset="ds000246", tag="1.0.0", exclude="other", progress=False)
            output = capsys.readouterr().err
            assert str(target) in output.replace("\n", "")
            assert "Revision: 1.0.0" in output
            assert "Selected 2 files (8 B total)" in output
            assert expected in " ".join(output.split())
    assert lookup.call_args.kwargs["tag"] == "1.0.0"
    client.get.assert_awaited_once()


@pytest.mark.parametrize(
    ("selected", "downloaded", "expected"),
    [
        (0, 0, "No files selected."),
        (1, 0, "The file is already present."),
        (1, 1, "Downloaded 1 file (0 B)."),
    ],
)
def test_zero_byte_summary(selected, downloaded, expected):
    """No selection, local files and empty downloads all transfer zero bytes."""
    stats = _download._DownloadStats(n_files=downloaded)
    assert _download._download_summary(selected=selected, stats=stats) == expected


@pytest.mark.parametrize("show_progress", [True, False])
def test_notebook_progress(tmp_path, show_progress):
    """Don't schedule a notebook refresher for a hidden display."""
    client = _make_dataset_client(bodies={"file": b"hello"})
    with (
        patch.object(_download.console, "is_jupyter", True),
        patch("rich.live.Live.start") as start,
        patch.object(_download, "_refresh_progress") as refresh,
    ):
        failures, stats = _run_download_files(
            tmp_path,
            client,
            [_snapshot_file("unknown", annexed=True)],
            show_progress=show_progress,
        )
    assert not failures
    assert stats.n_bytes == 5
    assert start.called is show_progress
    assert refresh.called is show_progress


def test_overall_progress_not_double_counted_on_retry(tmp_path: Path):
    """Discarding a bad file on retry must uncount the bytes it contributed.

    A hash mismatch is retried (gh-309), and each attempt re-downloads the whole
    file; without a rollback the overall bar counted every attempt.
    """
    file = _snapshot_file(f"MD5E-s100--{'0' * 32}", annexed=True, size=100)
    name = file.filename
    max_retries = 2
    seen: list[float] = []

    class _RecordingProgress(Progress):
        def update(self, task_id, **kwargs):
            super().update(task_id, **kwargs)
            for task in self.tasks:
                if task.id == task_id and task.description == "Overall":
                    seen.append(task.completed)

    client = _make_dataset_client(bodies={name: b"x" * 100})
    with patch.object(
        _download, "_make_progress", return_value=_RecordingProgress(disable=True)
    ):
        failures, _ = _run_download_files(
            tmp_path,
            client,
            [file],
            verify_hash=True,
            max_retries=max_retries,
        )

    assert len(failures) == 1
    assert "Hash mismatch" in failures[0][1].reason
    client.head.assert_not_awaited()
    assert client.get.await_count == max_retries + 1
    assert f"{max_retries} retries" in failures[0][1].reason
    # Every attempt streams the full file, but the bar must never run past it.
    assert max(seen) == 100
    assert seen[-1] == 0
    assert not (tmp_path / name).exists()


@pytest.mark.parametrize("progress", [True, False])
def test_partial_download_failure(tmp_path: Path, capsys, progress: bool) -> None:
    """A single file failure must not abort other downloads."""
    metadata = Snapshot.model_validate(load_json("mock_metadata_ds000117.json"))
    fail_filename = "participants.tsv"
    attempted: list[str] = []

    async def patched_download_file(*, info: _download._FileInfo, context):
        attempted.append(info.remote_path)
        if info.remote_path == fail_filename:
            raise _download._DownloadError(
                reason="Size mismatch.", hint=context.debug_hint
            )

    with (
        patch.object(_metadata, "get_snapshot", return_value=metadata),
        patch.object(_download, "_get_local_tag", return_value=None),
        patch.object(_download, "_download_file", side_effect=patched_download_file),
        pytest.raises(RuntimeError, match="Failed to download 1 file"),
    ):
        download(
            dataset="ds000117",
            source="openneuro",
            target_dir=tmp_path,
            progress=progress,
        )

    assert fail_filename in attempted
    assert len(attempted) > 1
    err = " ".join(capsys.readouterr().err.split())
    assert "Downloaded " not in err
    assert _metadata.gql_url in err
    assert 'snapshot(datasetId: "ds000117"' in err
    assert 'tag: "1.1.0"' in err


# -- Glob matching tests --


@pytest.mark.parametrize(
    ("filenames", "patterns", "expected"),
    [
        # Leading / anchors to root
        (
            ["participants.tsv", "README", "sub-01/ses-meg/file.tsv"],
            ["/*.tsv"],
            {"/*.tsv": {"participants.tsv"}},
        ),
        # * does not cross /
        (
            ["sub-01/file.tsv", "sub-01/ses-meg/file.tsv"],
            ["sub-01/*.tsv"],
            {"sub-01/*.tsv": {"sub-01/file.tsv"}},
        ),
        # ** crosses /
        (
            ["sub-01/ses-meg/file.tsv", "sub-01/a/b/c/file.tsv", "sub-02/file.tsv"],
            ["sub-01/**/*.tsv"],
            {"sub-01/**/*.tsv": {"sub-01/ses-meg/file.tsv", "sub-01/a/b/c/file.tsv"}},
        ),
        # Bare pattern without / expands as directory prefix
        (
            ["sub-01/file.tsv", "sub-01/ses-meg/file.tsv", "sub-010/file.tsv"],
            ["sub-01"],
            {"sub-01": {"sub-01/file.tsv", "sub-01/ses-meg/file.tsv"}},
        ),
        # Bare wildcard pattern expands as directory prefix
        (
            [
                "sub-01/file.tsv",
                "sub-02/file.tsv",
                "sub-010/file.tsv",
                "participants.tsv",
            ],
            ["sub-0?"],
            {
                "sub-0?": {
                    "sub-01/file.tsv",
                    "sub-02/file.tsv",
                },
            },
        ),
        # ** at end
        (
            ["sub-01/anything/here", "sub-02/other"],
            ["sub-01/**"],
            {"sub-01/**": {"sub-01/anything/here"}},
        ),
        # **/*.tsv matches .tsv files at any depth
        (
            ["participants.tsv", "sub-01/file.tsv", "sub-01/ses-meg/file.tsv"],
            ["**/*.tsv"],
            {
                "**/*.tsv": {
                    "participants.tsv",
                    "sub-01/file.tsv",
                    "sub-01/ses-meg/file.tsv",
                }
            },
        ),
        # * alone matches everything via directory expansion
        (
            ["participants.tsv", "sub-01/file.tsv"],
            ["*"],
            {"*": {"participants.tsv", "sub-01/file.tsv"}},
        ),
        # Combined include/exclude scenario
        (
            ["sub-01/a.tsv", "sub-01/b.nii", "sub-02/a.tsv"],
            ["sub-01/**/*.tsv"],
            {"sub-01/**/*.tsv": {"sub-01/a.tsv"}},
        ),
        # No match returns empty set
        (
            ["sub-01/file.tsv"],
            ["sub-99"],
            {"sub-99": set()},
        ),
        # MATCHBASE: bare *.ext matches at any depth (gitignore semantics)
        (
            [
                "sub-01/meg/run.fif",
                "sub-01/ses-meg/meg/run.fif",
                "root.fif",
            ],
            ["*.fif"],
            {
                "*.fif": {
                    "sub-01/meg/run.fif",
                    "sub-01/ses-meg/meg/run.fif",
                    "root.fif",
                }
            },
        ),
        # *.tsv matches at any depth via MATCHBASE
        (
            ["participants.tsv", "sub-01/file.tsv", "sub-01/ses-meg/file.tsv"],
            ["*.tsv"],
            {
                "*.tsv": {
                    "participants.tsv",
                    "sub-01/file.tsv",
                    "sub-01/ses-meg/file.tsv",
                }
            },
        ),
        # Directory path with / expands via /**
        (
            [
                "sub-0001/anat/T1w.nii",
                "sub-0001/anat/bold.json",
                "sub-0001/func/run.nii",
            ],
            ["sub-0001/anat"],
            {
                "sub-0001/anat": {
                    "sub-0001/anat/T1w.nii",
                    "sub-0001/anat/bold.json",
                }
            },
        ),
        # Trailing slash pattern
        (
            ["sub-01/file.tsv", "sub-01/ses-meg/file.tsv"],
            ["sub-01/"],
            {"sub-01/": {"sub-01/file.tsv", "sub-01/ses-meg/file.tsv"}},
        ),
        # Anchored pattern with / disables MATCHBASE
        (
            ["participants.tsv", "sub-01/file.tsv"],
            ["/*.tsv"],
            {"/*.tsv": {"participants.tsv"}},
        ),
    ],
)
def test_glob_filter(
    filenames: list[str],
    patterns: list[str],
    expected: dict[str, set[str]],
):
    """Test _glob.glob_filter against various patterns."""
    from openneuro._glob import glob_filter

    result = glob_filter(filenames, patterns)
    assert result == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("3", 3.0, id="seconds"),
        pytest.param(" 1.5 ", 1.5, id="fractional"),
        pytest.param("-4", 0.0, id="negative"),
        pytest.param("100000", _http.MAX_RETRY_AFTER, id="capped"),
        pytest.param("Thu, 01 Jan 1970 00:00:30 GMT", 20.0, id="http-date"),
        pytest.param("Thu, 01 Jan 1970 00:00:00 GMT", 0.0, id="past-date"),
        pytest.param("soon", None, id="garbage"),
        pytest.param("nan", None, id="nan"),
        pytest.param(None, None, id="missing"),
    ],
)
def test_parse_retry_after(value: str | None, expected: float | None):
    """`Retry-After` accepts seconds or an HTTP-date, clamped to a sane range."""
    assert _http.parse_retry_after(value, now=10.0) == expected


def test_negative_max_retries(tmp_path: Path):
    """Reject negative retry counts before making any metadata requests."""
    with (
        patch.object(_metadata, "get_snapshot") as metadata,
        pytest.raises(ValueError, match="max_retries must be at least 0"),
    ):
        download(dataset="ds000117", target_dir=tmp_path, max_retries=-1)
    metadata.assert_not_called()


def test_negative_max_retries_cli():
    """The CLI should reject --max-retries < 0."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    with patch("openneuro._cli.download") as mock_download:
        result = CliRunner().invoke(
            app, ["download", "--dataset=ds000117", "--max-retries=-1"]
        )
    assert result.exit_code == 2
    mock_download.assert_not_called()


def test_max_concurrent_downloads_validation(tmp_path: Path):
    """max_concurrent_downloads must be at least 1."""
    with pytest.raises(ValueError, match="max_concurrent_downloads must be at least 1"):
        download(dataset="ds000117", target_dir=tmp_path, max_concurrent_downloads=0)


def test_max_concurrent_downloads_cli_validation():
    """The CLI should reject --max-concurrent-downloads < 1."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["download", "--dataset=ds000117", "--max-concurrent-downloads=0"],
    )
    assert result.exit_code == 2


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_invalid_metadata_timeout(timeout, tmp_path):
    """Reject invalid timeouts before requesting metadata."""
    with (
        patch.object(_metadata, "get_snapshot") as metadata,
        pytest.raises(ValueError, match="metadata_timeout must be positive and finite"),
    ):
        download(dataset="ds000117", target_dir=tmp_path, metadata_timeout=timeout)
    metadata.assert_not_called()


@pytest.mark.parametrize("timeout", ["0", "-1", "nan", "inf", "-inf"])
def test_invalid_metadata_timeout_cli(timeout):
    """Report a parameter error before starting the download."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    with patch("openneuro._cli.download") as mock_download:
        result = CliRunner().invoke(
            app, ["download", "--dataset=ds000117", f"--metadata-timeout={timeout}"]
        )
    assert result.exit_code == 2
    output = Text.from_ansi(result.output).plain
    assert "--metadata-timeout" in output
    assert "positive and finite" in output
    mock_download.assert_not_called()


def test_multiple_include_options_cli():
    """The CLI should honor multiple --include (and --exclude) options."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    with patch("openneuro._cli.download") as mock_download:
        result = runner.invoke(
            app,
            [
                "download",
                "--dataset=ds000117",
                "--include=sub-0001",
                "--include=sub-0002",
                "--exclude=*.fif",
                "--exclude=*.json",
            ],
        )

    assert result.exit_code == 0
    mock_download.assert_called_once()
    _, kwargs = mock_download.call_args
    assert kwargs["include"] == ["sub-0001", "sub-0002"]
    assert kwargs["exclude"] == ["*.fif", "*.json"]


@contextmanager
def _progress_and_task() -> Generator[tuple[Progress, TaskID], None, None]:
    """Yield a disabled ``rich`` progress and an "overall" task (no output)."""
    with Progress(disable=True) as progress:
        yield progress, progress.add_task("overall", total=None)


def _run_download_file(
    tmp_path: Path,
    mock_client: AsyncMock,
    *,
    semaphore: asyncio.Semaphore | None = None,
    remote_file_size: int | None = 5,
    retry_backoff: float = 0.0,
    cooldown: _download._HostCooldown | None = None,
) -> _download._DownloadStats:
    """Run `_download_file` with a mocked client; return the download stats."""
    if semaphore is None:
        semaphore = asyncio.Semaphore(2)
    stats = _download._DownloadStats()

    async def run():
        with _progress_and_task() as (progress, overall_task):
            info = _download._FileInfo(
                url="https://example.com/test.txt",
                size=remote_file_size,
                outfile=tmp_path / "test.txt",
                remote_path="test.txt",
                checksum=_MD5,
                checksum_algorithm="md5",
            )
            context = _download._DownloadContext(
                client=mock_client,
                verify_hash=True,
                verify_size=False,
                max_retries=3,
                retry_backoff=retry_backoff,
                semaphore=semaphore,
                verification_semaphore=asyncio.Semaphore(1),
                cooldown=cooldown or _download._HostCooldown(),
                debug_hint="test query",
                progress=progress,
                overall_task=overall_task,
                stats=stats,
            )
            await _download_file(info=info, context=context)

    asyncio.run(run())
    return stats


def test_semaphore_not_leaked_on_retry(tmp_path: Path):
    """Semaphore value must be preserved after retries.

    Regression test: the old recursive _retry_download() would call
    semaphore.release() explicitly, then the enclosing `async with
    semaphore:` would release again on exit — inflating the counter
    on every retry.
    """
    semaphore = asyncio.Semaphore(2)
    mock_client = _make_dataset_client(bodies={})
    mock_client.get.side_effect = [niquests.ReadTimeout(), _mock_response(b"hello")]
    (tmp_path / "test.txt").write_bytes(b"wrong")

    _run_download_file(tmp_path, mock_client, semaphore=semaphore)
    assert mock_client.get.await_count == 2

    assert semaphore._value == 2, (
        f"Semaphore leaked: expected value 2, got {semaphore._value}"
    )


@pytest.mark.parametrize(
    "error, reason",
    [
        (niquests.ReadTimeout(), "Request timed out"),
        (niquests.ConnectionError(), "Could not connect (DNS or network error)"),
    ],
)
def test_download_network_error_reason(tmp_path, capsys, error, reason):
    """Report the network error both when retrying and when giving up."""
    client = _make_dataset_client(bodies={})
    client.get.side_effect = error
    with pytest.raises(_download._DownloadError) as exc:
        _run_download_file(tmp_path, client)
    assert exc.value.reason == f"{reason} (failed after 3 retries)"
    assert f"{reason} while downloading test.txt" in " ".join(
        capsys.readouterr().err.split()
    )


def test_get_retryable_status_code(tmp_path: Path):
    """A retryable GET status code (e.g. 503) should be retried."""
    (tmp_path / "test.txt").write_bytes(b"wrong")
    mock_client = _make_dataset_client(bodies={})
    mock_client.get.side_effect = [_mock_response(status=503), _mock_response(b"hello")]

    _run_download_file(tmp_path, mock_client)

    assert (tmp_path / "test.txt").read_bytes() == b"hello"


def test_rate_limit_honours_retry_after(tmp_path: Path):
    """A 429 is retried after waiting as long as its `Retry-After` asks."""
    mock_client = _make_dataset_client(bodies={})
    limited = _mock_response(status=429)
    limited.url = "https://example.com/test.txt"
    limited.headers["Retry-After"] = "3"
    mock_client.get.side_effect = [limited, _mock_response(b"hello")]
    delays: list[float] = []
    clock = [0.0]

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)
        clock[0] += delay

    with (
        patch.object(_download.asyncio, "sleep", fake_sleep),
        patch.object(_download.time, "monotonic", lambda: clock[0]),
    ):
        _run_download_file(tmp_path, mock_client)

    assert (tmp_path / "test.txt").read_bytes() == b"hello"
    assert delays == [3.0]


@pytest.mark.parametrize("scheme, port", [("http", 80), ("https", 443)])
def test_cooldown_key_uses_effective_port(scheme: str, port: int):
    """Explicit default ports share a cooldown; other ports are independent."""
    key = _download._cooldown_key(f"{scheme}://EXAMPLE.org/file")
    assert key == _download._cooldown_key(f"{scheme}://example.org:{port}/other")
    assert key != _download._cooldown_key(f"{scheme}://example.org:8080/file")


def test_host_pause_follows_retry_after_not_own_backoff(tmp_path: Path):
    """Other downloads pause as long as the server asked, not this file's backoff."""
    mock_client = _make_dataset_client(bodies={})
    limited = _mock_response(status=503)
    limited.headers["Retry-After"] = "1"
    mock_client.get.side_effect = [limited, _mock_response(b"hello")]
    cooldown = _download._HostCooldown()
    pauses: list[float] = []

    with (
        patch.object(cooldown, "extend", lambda url, seconds: pauses.append(seconds)),
        patch.object(_download.asyncio, "sleep", AsyncMock()),
    ):
        _run_download_file(tmp_path, mock_client, retry_backoff=10.0, cooldown=cooldown)

    assert pauses == [1.0]


@pytest.mark.parametrize(
    "max_retries",
    [
        pytest.param(1, id="retried"),
        # The rate-limited file gives up, but must still pause the others.
        pytest.param(0, id="out-of-retries"),
    ],
)
def test_rate_limit_pauses_all_downloads_from_host(tmp_path: Path, max_retries: int):
    """After a 429, no download may hit that host until `Retry-After` elapses."""
    retry_after = 0.3
    client = _make_dataset_client(bodies={})
    limited = AsyncMock(
        url="https://example.com/file_0.txt",
        status_code=429,
        ok=False,
        headers={"Retry-After": str(retry_after)},
    )

    # Give another file a chance to start while the 429 is being closed.
    async def close():
        await asyncio.sleep(0)
        if max_retries == 0:
            # A cleanup failure must not replace the original HTTP error.
            raise niquests.ConnectionError()

    limited.close.side_effect = close
    request_times: list[float] = []

    async def throttled_get(url, **kwargs):
        request_times.append(time.monotonic())
        if url == limited.url and not limited.close.await_count:
            return limited
        return _mock_response(b"hello")

    client.get = throttled_get
    files = [
        DatasetFile(
            filename=f"file_{i}.txt",
            urls=[f"https://example.com/file_{i}.txt"],
            size=5,
            id=f"id_{i}",
        )
        for i in range(3)
    ]

    failures, _ = _run_download_files(
        tmp_path, client, files, verify_hash=True, max_retries=max_retries
    )

    assert len(failures) == (1 if max_retries == 0 else 0)
    if failures:
        assert failures[0][1].reason == "Rate limited (HTTP 429)"
    limited.close.assert_awaited_once()
    first, *rest = request_times
    # The other two files, plus the rate-limited retry if there is one.
    assert len(rest) == 2 + max_retries
    # Allow for timer granularity, but well above a no-wait retry.
    assert min(rest) - first >= retry_after * 0.9


def test_get_non_retryable_status_code(tmp_path: Path):
    """A missing file should fail immediately without another GET."""
    client = _make_dataset_client(
        bodies={"test.txt": b""}, get_status={"test.txt": 404}
    )
    with pytest.raises(_download._DownloadError, match="HTTP 404"):
        _run_download_file(tmp_path, client)
    client.get.assert_awaited_once()


def test_fallback_get_respects_host_cooldown(tmp_path: Path):
    """Another file can trigger a cooldown while a request is in flight."""
    target = tmp_path / "test.txt"
    target.write_bytes(b"he")
    body = b"hello"
    client = _make_dataset_client(bodies={target.name: body})
    cooldown = _download._HostCooldown()
    clock = 0.0
    get_times = []
    original_get = client.get

    async def sleep(delay):
        nonlocal clock
        clock += delay

    async def get(url, *, headers, hooks, **kwargs):
        await hooks["pre_request"][0](niquests.Request("GET", url).prepare())
        get_times.append(clock)
        if "Range" in headers:
            cooldown.extend(url, 5)
            return AsyncMock(status_code=416, ok=False, headers={})
        return await original_get(url, headers=headers, **kwargs)

    client.get = get
    with (
        patch.object(_download.time, "monotonic", lambda: clock),
        patch.object(_download.asyncio, "sleep", sleep),
    ):
        _run_download_file(
            tmp_path, client, remote_file_size=len(body), cooldown=cooldown
        )

    assert get_times == [0, 5]
    assert target.read_bytes() == body


@pytest.mark.parametrize(
    ("status", "content_range", "expected_ranges"),
    [
        (206, "bytes 2-4/5", ["bytes=2-"]),
        (206, "bytes 2-4/*", ["bytes=2-"]),
        (200, None, ["bytes=2-"]),
        (206, None, ["bytes=2-", None]),
        (206, "invalid", ["bytes=2-", None]),
        (206, "bytes 1-4/5", ["bytes=2-", None]),
        (206, "bytes 3-4/5", ["bytes=2-", None]),
        (206, "bytes 2-3/5", ["bytes=2-", None]),
        (206, "bytes 2-4/6", ["bytes=2-", None]),
        (416, "bytes */5", ["bytes=2-", None]),
    ],
)
@pytest.mark.parametrize("verify", [True, False])
def test_resume_range_response(
    tmp_path, status, content_range, expected_ranges, verify
):
    """Append only a matching range; otherwise fall back without a retry."""
    target = tmp_path / "test.txt"
    target.write_bytes(b"he")
    body = b"hello"
    client = _make_dataset_client(bodies={target.name: body})
    file = DatasetFile(
        filename=target.name,
        urls=["https://example.org/test.txt"],
        size=len(body),
        id="test",
        checksum=_MD5,
        checksum_algorithm="md5",
    )
    ranges = []
    first = _mock_response(
        body if status == 200 else body[2:],
        status=status,
        content_range=content_range,
    )
    full_get = client.get

    async def get(url, *, headers, **kwargs):
        ranges.append(headers.get("Range"))
        if len(ranges) == 1:
            return first
        assert target.read_bytes() == b"he"
        return await full_get(url, headers=headers, **kwargs)

    client.get = get
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(
            tmp_path,
            client,
            [file],
            verify_hash=verify,
            verify_size=verify,
            max_retries=0,
        )

    assert not failures
    assert ranges == expected_ranges
    first.close.assert_awaited_once()
    assert target.read_bytes() == body
    assert stats.n_bytes == (3 if status == 206 and len(ranges) == 1 else 5)
    assert progress.tasks[0].completed == len(body)


@pytest.mark.parametrize("prefix", [b"", b"he"])
@pytest.mark.parametrize("ending", [b"o", b"X"])
def test_resume_after_premature_eof(tmp_path: Path, prefix: bytes, ending: bytes):
    """Verify all bytes against the snapshot after resuming a short GET."""
    file = _snapshot_file(f"MD5E-s5--{_MD5}", annexed=True)
    target = tmp_path / file.filename
    if prefix:
        target.write_bytes(prefix)
    client = _make_dataset_client(bodies={})
    client.get.side_effect = [
        _mock_response(
            b"hell"[len(prefix) :],
            status=206 if prefix else 200,
            content_range="bytes 2-4/5" if prefix else None,
        ),
        _mock_response(ending, status=206, content_range="bytes 4-4/5"),
    ]

    failures, stats = _run_download_files(tmp_path, client, [file], verify_hash=True)

    client.head.assert_not_awaited()
    assert _requested_ranges(client) == ["bytes=2-" if prefix else None, "bytes=4-"]
    if ending == b"o":
        assert not failures
        assert (stats.n_files, stats.n_bytes) == (1, 5 - len(prefix))
        assert target.read_bytes() == b"hello"
    else:
        assert "Hash mismatch" in failures[0][1].reason
        assert not target.exists()


def test_empty_placeholder_keeps_retry_bytes(tmp_path):
    """An empty first attempt must not turn a retry into a staged replacement."""
    file = _snapshot_file(_BLOB, annexed=False)
    client = _make_dataset_client(bodies={})
    client.get.side_effect = [
        _mock_response(niquests.ReadTimeout()),
        _mock_response(b"he", niquests.ReadTimeout()),
        _mock_response(b"llo", status=206, content_range="bytes 2-4/5"),
    ]
    failures, _ = _run_download_files(tmp_path, client, [file], verify_hash=True)
    assert "Request timed out" in failures[0][1].reason
    assert (tmp_path / "file").read_bytes() == b"he"

    failures, stats = _run_download_files(tmp_path, client, [file], verify_hash=True)
    assert not failures
    assert _requested_ranges(client) == [None, None, "bytes=2-"]
    assert stats.n_bytes == 3
    assert (tmp_path / "file").read_bytes() == b"hello"


@pytest.mark.parametrize("prefix", [b"", b"he"])
def test_resume_after_get_timeout(tmp_path: Path, prefix: bytes):
    """Count a partial file only once, even if the first GET times out."""
    target = tmp_path / "test.txt"
    target.write_bytes(prefix)
    client = _make_dataset_client(bodies={})
    client.get.side_effect = [niquests.ReadTimeout(), _mock_response(b"hello")]
    file = DatasetFile(
        filename=target.name, urls=["https://example.org/test.txt"], size=5, id="test"
    )
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, _ = _run_download_files(tmp_path, client, [file])

    assert not failures
    client.head.assert_not_awaited()
    assert _requested_ranges(client) == ["bytes=2-" if prefix else None] * 2
    assert target.read_bytes() == b"hello"
    assert progress.tasks[0].completed == 5


def test_resume_full_get_fallback_fails(tmp_path: Path):
    """Keep the partial file intact if the full GET fallback is unusable too."""
    target = tmp_path / "test.txt"
    target.write_bytes(b"he")
    client = _make_dataset_client(bodies={target.name: b"bad"})
    response = _mock_response(b"bad", status=206, content_range="bytes 0-2/5")
    client.get.return_value = response
    file = DatasetFile(
        filename=target.name, urls=["https://example.org/test.txt"], size=5, id="test"
    )
    failures, _ = _run_download_files(tmp_path, client, [file], max_retries=0)
    assert len(failures) == 1
    assert "Content-Range" in failures[0][1].reason
    assert target.read_bytes() == b"he"
    assert _requested_ranges(client) == ["bytes=2-", None]
    assert response.close.await_count == 2


@pytest.mark.parametrize(
    "ending",
    [b'occurred accessing this file"}', niquests.ReadTimeout(), b""],
    ids=["complete", "timeout", "short-eof"],
)
def test_resume_ignores_json_error_prefix(tmp_path: Path, ending: bytes | Exception):
    """A rejected restart must not contribute bytes to the resumed file."""
    body = b"0123456789" * 10
    target = tmp_path / "test.txt"
    target.write_bytes(body[:90])
    file = DatasetFile(
        filename=target.name,
        urls=["https://example.org/test.txt"],
        size=100,
        id="test",
        checksum=hashlib.md5(body).hexdigest(),
        checksum_algorithm="md5",
    )
    client = _make_dataset_client(bodies={})
    prefix = b'{"error": "an unknown error '
    client.get.side_effect = [
        _mock_response(prefix, ending),
        _mock_response(body[90:], status=206, content_range="bytes 90-99/100"),
    ]
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, _ = _run_download_files(tmp_path, client, [file], verify_hash=True)

    assert not failures
    assert target.read_bytes() == body
    assert _requested_ranges(client) == ["bytes=90-", "bytes=90-"]
    assert progress.tasks[0].completed == len(body)


def test_rejected_restart_keeps_snapshot_checksum(tmp_path):
    """A rejected restart must not disable verification of the retry."""
    file = _snapshot_file(f"MD5E-s5--{_MD5}", annexed=True)
    client = _make_dataset_client(bodies={})
    client.get.side_effect = [
        _mock_response(b"he"),
        _mock_response(b'{"er'),
        _mock_response(b"XXX", status=206, content_range="bytes 2-4/5"),
    ]
    failures, _ = _run_download_files(
        tmp_path, client, [file], verify_hash=True, max_retries=2
    )
    assert client.get.await_count == 3
    assert len(failures) == 1
    assert f"expected {_MD5}" in failures[0][1].reason
    assert not (tmp_path / "file").exists()


@pytest.mark.parametrize("verify_size", [True, False])
@pytest.mark.parametrize("transfer", ["fresh", "resume", "restart", "replace"])
def test_verified_json_file(tmp_path: Path, transfer: str, verify_size: bool):
    """A matching whole-file checksum takes precedence over the JSON heuristic."""
    body = b'{"error": 0.1}'
    target = tmp_path / "metrics.json"
    if transfer in ("resume", "restart"):
        target.write_bytes(body[:5])
    elif transfer == "replace":
        target.write_bytes(b"x" * len(body))
    file = DatasetFile(
        filename=target.name,
        urls=[f"https://example.org/{target.name}"],
        size=len(body),
        id="test",
        checksum=hashlib.sha256(body).hexdigest(),
        checksum_algorithm="sha256",
    )
    client = _make_dataset_client(bodies={})
    if transfer == "resume":
        client.get.return_value = _mock_response(
            body[5:], status=206, content_range=f"bytes 5-{len(body) - 1}/{len(body)}"
        )
    else:
        client.get.return_value = _mock_response(body[:5], body[5:])
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(
            tmp_path,
            client,
            [file],
            verify_size=verify_size,
            verify_hash=True,
            max_retries=0,
        )
    assert not failures
    assert target.read_bytes() == body
    assert stats.n_bytes == (len(body) - 5 if transfer == "resume" else len(body))
    assert progress.tasks[0].completed == len(body)


@pytest.mark.parametrize(
    "verify_hash, verify_size, extra_bytes, reason",
    [
        (False, True, 0, "JSON error response"),
        (True, True, 0, "JSON error response"),
        (True, True, 1, "JSON error response"),
        (True, False, 0, "Hash mismatch"),
    ],
)
@pytest.mark.parametrize("restart", [False, True])
def test_unverified_json_error(
    tmp_path: Path,
    restart: bool,
    verify_hash: bool,
    verify_size: bool,
    extra_bytes: int,
    reason: str,
):
    """Only a verified whole file can override the JSON error heuristic."""
    body = b'{"error":"busy"}'
    # Even a matching digest must not excuse a short body or a disabled check.
    expected = body if extra_bytes or not verify_hash else b"other"
    target = tmp_path / "metrics.json"
    if restart:
        target.write_bytes(b"old")
    file = DatasetFile(
        filename=target.name,
        urls=[f"https://example.org/{target.name}"],
        size=len(body) + extra_bytes,
        id="test",
        checksum=hashlib.sha256(expected).hexdigest(),
        checksum_algorithm="sha256",
    )
    client = _make_dataset_client(bodies={target.name: body})
    failures, stats = _run_download_files(
        tmp_path,
        client,
        [file],
        verify_hash=verify_hash,
        verify_size=verify_size,
        max_retries=0,
    )
    assert reason in failures[0][1].reason
    assert stats.n_bytes == 0
    if restart:
        assert target.read_bytes() == b"old"
    else:
        assert not target.exists()


@pytest.mark.parametrize("matches", [True, False])
def test_restart_json_before_timeout(tmp_path: Path, matches: bool):
    """Only an unverified JSON error should take precedence over a timeout."""
    body = b'{"error": 0.1}'
    target = tmp_path / "metrics.json"
    target.write_bytes(body[:5])
    file = DatasetFile(
        filename=target.name,
        urls=[f"https://example.org/{target.name}"],
        size=len(body),
        id="test",
        checksum=hashlib.sha256(body if matches else b"other").hexdigest(),
        checksum_algorithm="sha256",
    )
    client = _make_dataset_client(bodies={})
    client.get.return_value = _mock_response(body[:5], body[5:], niquests.ReadTimeout())
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(
            tmp_path, client, [file], verify_hash=True, max_retries=0
        )
    reason = "Request timed out" if matches else "JSON error response"
    assert reason in failures[0][1].reason
    assert target.read_bytes() == body[:5]
    assert stats.n_bytes == 0
    assert progress.tasks[0].completed == 5


@pytest.mark.parametrize("timeout", [True, False])
def test_restart_without_data_preserves_partial_file(tmp_path: Path, timeout: bool):
    """A full response with no usable bytes must not truncate the partial file."""
    target = tmp_path / "test.txt"
    target.write_bytes(b"he")
    file = DatasetFile(
        filename=target.name, urls=["https://example.org/test.txt"], size=5, id="test"
    )
    client = _make_dataset_client(bodies={target.name: b"hello"})
    response = _mock_response(b"")
    if timeout:
        response.iter_content = AsyncMock(side_effect=niquests.ReadTimeout())
    client.get = AsyncMock(return_value=response)
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, _ = _run_download_files(tmp_path, client, [file], max_retries=0)

    assert len(failures) == 1
    assert target.read_bytes() == b"he"
    assert progress.tasks[0].completed == 2
    response.close.assert_awaited_once()


@pytest.mark.parametrize(
    "offset, resume_at", [(70, 0), (199, 0), (200, 200), (270, 270)]
)
def test_resume_after_interrupted_full_retry(
    tmp_path: Path, offset: int, resume_at: int
):
    """After a rejected range, resume only once a new prefix has been written."""
    body = b"0123456789" * 30
    target = tmp_path / "test.txt"
    target.write_bytes(body[:90])
    file = DatasetFile(
        filename=target.name,
        urls=["https://example.org/test.txt"],
        size=len(body),
        id="test",
    )
    client = _make_dataset_client(bodies={target.name: body})

    client.get.side_effect = [
        _mock_response(b"", status=416),
        niquests.ReadTimeout(),
        _mock_response(body[:50], body[50:offset], niquests.ReadTimeout()),
        _mock_response(
            body[resume_at:],
            status=206 if resume_at else 200,
            content_range=f"bytes {resume_at}-299/300" if resume_at else None,
        ),
    ]
    progress = Progress(disable=True)
    with patch.object(_download, "_make_progress", return_value=progress):
        failures, stats = _run_download_files(tmp_path, client, [file], max_retries=3)

    final_range = f"bytes={resume_at}-" if resume_at else None
    assert _requested_ranges(client) == ["bytes=90-", None, None, final_range]
    assert not failures
    assert target.read_bytes() == body
    # The full restart replaced the original 90 bytes, even if it took two GETs.
    assert stats.n_bytes == len(body)
    assert progress.tasks[0].completed == len(body)


def test_retrieve_and_write_to_disk_none_size(tmp_path: Path):
    """verify_size=True with remote_file_size=None must not crash."""
    outfile = tmp_path / "test.txt"
    content = b"hello world"

    with _progress_and_task() as (progress, overall_task):
        asyncio.run(
            _retrieve_and_write_to_disk(
                response=_mock_response(content),
                resume=_download._ResumeState(),
                outfile=outfile,
                remote_path="test.txt",
                mode="wb",
                desc="test",
                local_file_size=0,
                remote_file_size=None,
                expected_checksum=None,
                verify_size=True,
                progress=progress,
                overall_task=overall_task,
            )
        )
    assert outfile.read_bytes() == content


# -- download summary stats (gh-322) --


@pytest.mark.parametrize(
    ("num_bytes", "expected"),
    [
        (0, "0 B"),
        (512, "512 B"),
        (999, "999 B"),
        (1000, "1.0 kB"),
        (1024, "1.0 kB"),
        (1536, "1.5 kB"),
        (1_500_000, "1.5 MB"),
        (1048576, "1.0 MB"),
    ],
)
def test_format_size(num_bytes: int, expected: str):
    """`_format_size` renders human-readable, space-separated sizes."""
    assert _format_size(num_bytes) == expected


@pytest.mark.parametrize(
    ("stream", "expected"),
    [
        # `encoding` is None here, and `.lower()` on it used to raise at import.
        (io.StringIO(), False),
        (MagicMock(encoding="UTF-8"), True),
        (MagicMock(encoding="ascii"), False),
    ],
)
def test_probe_unicode(stream: object, expected: bool):
    """The probe tolerates streams that report no usable encoding."""
    with patch.object(sys, "stderr", stream):
        assert _download._probe_unicode() is expected


def test_download_file_updates_stats(tmp_path: Path):
    """Downloaded files are tallied; already-present files are not (gh-322)."""
    content = b"hello"
    client = _make_dataset_client(bodies={"test.txt": content})

    # First run downloads the file: one file, len(content) bytes.
    stats = _run_download_file(tmp_path, client, remote_file_size=len(content))
    assert (stats.n_files, stats.n_bytes) == (1, len(content))

    # Second run finds a matching local file and downloads nothing.
    stats = _run_download_file(tmp_path, client, remote_file_size=len(content))
    assert (stats.n_files, stats.n_bytes) == (0, 0)


# -- local HTTP integration tests --


@pytest.mark.parametrize("backend_host", ["127.0.0.1", "localhost"])
def test_redirect_cooldown_does_not_block_other_hosts(
    tmp_path: Path, backend_host: str
):
    """Direct and redirected requests must pause only at the throttled host."""
    times = {}
    delay = 0.5

    async def run():
        async def serve(reader, writer):
            request = await reader.readuntil(b"\r\n\r\n")
            method, path, _ = request.decode().split(" ", 2)
            status, headers, body = "200 OK", "", b"hello"
            if path.startswith("/redirect"):
                status, body = "302 Found", b""
                headers = f"Location: {backend}{path.removeprefix('/redirect')}\r\n"
            elif path == "/limited":
                status, body = "429 Too Many Requests", b""
                headers = f"Retry-After: {delay}\r\n"
            times[method, path] = time.monotonic()
            writer.write(
                f"HTTP/1.1 {status}\r\n{headers}Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
            writer.close()

        front = await asyncio.start_server(serve, "127.0.0.1", 0)
        back = await asyncio.start_server(serve, "127.0.0.1", 0)
        frontend = f"http://127.0.0.1:{front.sockets[0].getsockname()[1]}"
        backend = f"http://{backend_host}:{back.sockets[0].getsockname()[1]}"
        cooldown = _download._HostCooldown()
        # Only one network slot: a sleeping redirect must give it up for /other.
        semaphore = asyncio.Semaphore(1)
        async with front, back, niquests.AsyncSession() as client:
            with _progress_and_task() as (progress, task):
                context = _download._DownloadContext(
                    client=client,
                    verify_hash=False,
                    verify_size=True,
                    max_retries=0,
                    retry_backoff=0.5,
                    semaphore=semaphore,
                    verification_semaphore=asyncio.Semaphore(1),
                    cooldown=cooldown,
                    debug_hint="test",
                    progress=progress,
                    overall_task=task,
                    stats=_download._DownloadStats(),
                )

                async def fetch(url):
                    name = url.rsplit("/", 1)[-1]
                    info = _download._FileInfo(
                        url=url, size=5, outfile=tmp_path / name, remote_path=name
                    )
                    await _download_file(info=info, context=context)

                with pytest.raises(_download._DownloadError, match="429"):
                    await fetch(frontend + "/redirect/limited")
                await asyncio.gather(
                    # The peer may spell the redirect target differently.
                    fetch(backend.replace("localhost", "LOCALHOST") + "/direct"),
                    fetch(frontend + "/redirect/indirect"),
                    fetch(frontend + "/other"),
                )

    asyncio.run(run())
    start = times["GET", "/limited"]
    assert times["GET", "/direct"] - start >= delay * 0.9
    assert times["GET", "/indirect"] - start >= delay * 0.9
    assert times["GET", "/other"] < times["GET", "/indirect"]
    assert times["GET", "/other"] < times["GET", "/direct"]


async def _serve_counting_http(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    conn_stats: dict[str, int],
    body: bytes,
    *,
    redirect_to: str | None = None,
) -> None:
    """Minimal keep-alive HTTP/1.1 handler that tracks open connections."""
    conn_stats["opened"] = conn_stats.get("opened", 0) + 1
    conn_stats["open"] += 1
    conn_stats["peak"] = max(conn_stats["peak"], conn_stats["open"])
    try:
        while True:
            request = await reader.readuntil(b"\r\n\r\n")
            if redirect_to is not None:
                path = request.split(b" ", 2)[1].decode()
                writer.write(
                    f"HTTP/1.1 302 Found\r\nLocation: {redirect_to}{path}\r\n"
                    "Content-Length: 0\r\n\r\n".encode()
                )
            else:
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body)
                )
                writer.write(body)
            await writer.drain()
    except (asyncio.IncompleteReadError, ConnectionResetError):
        pass  # Client closed the connection.
    finally:
        conn_stats["open"] -= 1
        writer.close()


def test_sequential_redirects_reuse_connections(tmp_path: Path):
    """Keep both origins' connections cached even with a single download slot."""
    counts = {"open": 0, "peak": 0}
    body = b"hello"

    async def run():
        backend = await asyncio.start_server(
            lambda r, w: _serve_counting_http(r, w, counts, body), "127.0.0.1", 0
        )
        destination = f"http://127.0.0.1:{backend.sockets[0].getsockname()[1]}"
        frontend = await asyncio.start_server(
            lambda r, w: _serve_counting_http(
                r, w, counts, b"", redirect_to=destination
            ),
            "127.0.0.1",
            0,
        )
        async with backend, frontend:
            port = frontend.sockets[0].getsockname()[1]
            files = [
                DatasetFile(
                    filename=str(i),
                    id=str(i),
                    size=len(body),
                    urls=[f"http://127.0.0.1:{port}/{i}"],
                )
                for i in range(5)
            ]
            return await _download._download_files(
                target_dir=tmp_path,
                files=files,
                verify_hash=False,
                verify_size=True,
                max_retries=0,
                retry_backoff=0.0,
                max_concurrent_downloads=1,
                debug_hint="test",
                stats=_download._DownloadStats(),
                dataset_id="ds000000",
            )

    assert not asyncio.run(run())
    assert counts["opened"] == 2  # One per origin, not two per file.
    for i in range(5):
        assert (tmp_path / str(i)).read_bytes() == body


def test_resume_ignored_range_http(tmp_path: Path):
    """A server like NEMAR serving the full body needs no second GET."""
    body = b"hello"
    target = tmp_path / "test.txt"
    target.write_bytes(body[:2])
    stats = _download._DownloadStats()

    async def run():
        counts = {"open": 0, "peak": 0}
        server = await asyncio.start_server(
            lambda reader, writer: _serve_counting_http(reader, writer, counts, body),
            "127.0.0.1",
            0,
        )
        async with server:
            port = server.sockets[0].getsockname()[1]
            file = DatasetFile(
                filename=target.name,
                id="test",
                size=len(body),
                urls=[f"http://127.0.0.1:{port}/test.txt"],
                checksum=hashlib.sha256(body).hexdigest(),
                checksum_algorithm="sha256",
            )
            return await _download._download_files(
                target_dir=tmp_path,
                files=[file],
                verify_hash=True,
                verify_size=True,
                max_retries=0,
                retry_backoff=0.0,
                max_concurrent_downloads=1,
                debug_hint="test",
                stats=stats,
                dataset_id="ds000000",
            )

    assert not asyncio.run(run())
    assert target.read_bytes() == body
    assert stats.n_bytes == len(body)


def test_connections_bounded_by_pool_not_file_count(tmp_path: Path):
    """Open connections must stay bounded by the pool size, not the file count.

    Regression test for gh-317: a per-file `niquests.AsyncSession` meant every
    dispatched task held an open connection while waiting for a download
    slot, so connection count grew with the number of files in the dataset.
    """
    max_concurrent_downloads = 3
    connection_bound = max_concurrent_downloads
    n_files = 3 * connection_bound  # Enough that per-file clients would exceed it.
    body = b"0123456789"
    conn_stats = {"open": 0, "peak": 0}

    async def run() -> None:
        server = await asyncio.start_server(
            lambda r, w: _serve_counting_http(r, w, conn_stats, body),
            "127.0.0.1",
            0,
        )
        port = server.sockets[0].getsockname()[1]
        files = [
            DatasetFile(
                filename=f"file_{i}.txt",
                urls=[f"http://127.0.0.1:{port}/file_{i}.txt"],
                size=len(body),
                id=f"id_{i}",
            )
            for i in range(n_files)
        ]
        async with server:
            await _download._download_files(
                target_dir=tmp_path,
                files=files,
                verify_hash=False,
                verify_size=True,
                max_retries=0,
                retry_backoff=0.0,
                max_concurrent_downloads=max_concurrent_downloads,
                debug_hint="test",
                stats=_download._DownloadStats(),
                dataset_id="ds000000",
            )

    asyncio.run(run())

    assert conn_stats["peak"] <= connection_bound, (
        f"Peak connections ({conn_stats['peak']}) exceeded the pool bound "
        f"({connection_bound}) for {n_files} files"
    )
    for i in range(n_files):
        assert (tmp_path / f"file_{i}.txt").read_bytes() == body


def test_size_mismatch_uses_remote_path(tmp_path: Path):
    """Error message must contain remote_path, not the local outfile path."""
    remote_path = "sub-01/meg/file.fif"
    with (
        pytest.raises(
            _download._RetryableError, match=re.escape(remote_path)
        ) as exc_info,
        _progress_and_task() as (progress, overall_task),
    ):
        asyncio.run(
            _retrieve_and_write_to_disk(
                response=_mock_response(b"hello"),
                resume=_download._ResumeState(),
                outfile=tmp_path / "test.txt",
                remote_path=remote_path,
                mode="wb",
                desc="test",
                local_file_size=0,
                remote_file_size=999_999,  # intentional mismatch
                expected_checksum=None,
                verify_size=True,
                progress=progress,
                overall_task=overall_task,
            )
        )
    assert str(tmp_path) not in str(exc_info.value)


# -- blocking coroutine execution, incl. when a loop is already running (gh-329) --


@pytest.mark.parametrize("loop_already_running", [False, True])
def test_run_coroutine_blocking(loop_already_running: bool):
    """Block until the coroutine finishes and surface its errors (gh-329).

    Covers both the plain `asyncio.run` path and the worker-thread path used
    when a loop is already running (e.g. in Jupyter), where the old
    fire-and-forget `loop.create_task` returned early -- leaving the download
    stats empty and swallowing failures.
    """
    ran: list[bool] = []

    async def _ok() -> None:
        await asyncio.sleep(0)
        ran.append(True)

    async def _boom() -> None:
        raise ValueError("boom")

    def _run(coro) -> None:
        if not loop_already_running:
            _download._run_coroutine_blocking(coro)
            return

        async def _driver() -> None:
            _download._run_coroutine_blocking(coro)

        asyncio.run(_driver())

    _run(_ok())
    assert ran == [True]  # returned only after the coroutine completed

    with pytest.raises(ValueError, match="boom"):
        _run(_boom())


# -- NEMAR mirror (gh: source= support) --


@pytest.mark.network
@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_download_from_nemar(tmp_path: Path):
    """Download from NEMAR, and confirm it matches what OpenNeuro serves.

    NEMAR is a mirror, so the data files must be byte-identical. Only
    `dataset_description.json` may differ: NEMAR rewrites `DatasetDOI` to its
    own identifier and records the OpenNeuro one under `SourceDatasets`.
    """
    dataset = "ds004840"
    include = ["sub-01/ses-01/eeg/*preMusicTherapy*"]
    nemar_dir, openneuro_dir = tmp_path / "nemar", tmp_path / "openneuro"

    download(dataset=dataset, source="nemar", target_dir=nemar_dir, include=include)
    download(
        dataset=dataset, source="openneuro", target_dir=openneuro_dir, include=include
    )

    def contents(root: Path) -> dict[str, bytes]:
        return {
            str(p.relative_to(root)): p.read_bytes()
            for p in root.rglob("*")
            if p.is_file()
        }

    from_nemar, from_openneuro = contents(nemar_dir), contents(openneuro_dir)
    data_files = [
        name
        for name in set(from_nemar) & set(from_openneuro)
        if name != "dataset_description.json"
    ]
    assert data_files  # guard against comparing nothing at all
    for name in data_files:
        assert from_nemar[name] == from_openneuro[name], name

    # NEMAR stores the README with an extension; it must still arrive, since
    # the essential BIDS files are downloaded regardless of `include`.
    assert "README.md" in from_nemar
    assert "README" in from_openneuro

    # Both directories must report the same OpenNeuro revision, so that one can
    # be topped up from the other.
    assert _download._get_local_tag(
        dataset_id=dataset, dataset_dir=nemar_dir
    ) == _download._get_local_tag(dataset_id=dataset, dataset_dir=openneuro_dir)


@pytest.mark.network
@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_download_from_nemar_verifies_checksums(tmp_path: Path):
    """A corrupted file is detected by its checksum and re-downloaded.

    Each file is truncated-in-place to the *same* length as the original, so
    only the manifest checksum (not the size check) can catch the damage. Both
    of NEMAR's algorithms are exercised: `sha256` for S3-backed data files and
    the git blob hash for small git-stored ones.
    """
    download_subset = partial(
        download,
        dataset="ds004840",
        source="nemar",
        target_dir=tmp_path,
        include=["sub-01/ses-01/eeg/*preMusicTherapy*"],
    )
    download_subset()

    corrupted = {
        # sha256, served from S3
        tmp_path / "sub-01/ses-01/eeg/sub-01_ses-01_task-preMusicTherapy_eeg.edf",
        # git blob hash, served from raw.githubusercontent.com
        tmp_path / ".bidsignore",
    }
    original = {path: path.read_bytes() for path in corrupted}
    for path, content in original.items():
        path.write_bytes(bytes(len(content)))

    download_subset()

    for path, content in original.items():
        assert path.read_bytes() == content, path


def test_source_cli_option():
    """The CLI should forward --source to download()."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    with patch("openneuro._cli.download") as mock_download:
        result = runner.invoke(
            app, ["download", "--dataset=ds004840", "--source=nemar"]
        )

    assert result.exit_code == 0
    assert mock_download.call_args.kwargs["source"] == "nemar"


def test_source_cli_option_defaults_to_none():
    """Without --source the CLI defers to download()'s own resolution."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    with patch("openneuro._cli.download") as mock_download:
        result = runner.invoke(app, ["download", "--dataset=ds004840"])

    assert result.exit_code == 0
    assert mock_download.call_args.kwargs["source"] is None


def test_source_cli_option_rejects_unknown():
    """An unknown --source is refused by the CLI parser."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    result = runner.invoke(app, ["download", "--dataset=ds004840", "--source=s3"])
    assert result.exit_code == 2


def test_download_uses_source_env_var(tmp_path, monkeypatch, capsys):
    """Use the configured mirror's own version and ignore OpenNeuro credentials."""
    monkeypatch.setenv("OPENNEURO_SOURCE", "nemar")
    monkeypatch.setenv("OPENNEURO_API_KEY", "bad\nkey")
    files = [
        _snapshot_file("unknown", annexed=True),
        DatasetFile(id="new", filename="new", urls=["https://x/new"]),
    ]
    snapshot = Snapshot(id="ds004840:v2", files=files)
    client = _make_dataset_client(bodies={"file": b"hello", "new": b"abc"})
    with (
        patch.object(_metadata, "get_snapshot", return_value=snapshot) as mock_metadata,
        patch.object(_download.niquests, "AsyncSession") as session,
    ):
        session.return_value.__aenter__.return_value = client
        download(dataset="ds004840", target_dir=tmp_path)

    assert mock_metadata.call_args.kwargs["source"] == "nemar"
    output = " ".join(capsys.readouterr().err.split())
    assert "ds004840 from NEMAR" in output
    assert "Snapshot: v2" in output
    assert "Selected 2 files (total size unknown)" in output
    assert "8/? bytes" in output
    assert "Downloaded 2 files (8 B)." in output


# -- verify_hash="auto": consult NEMAR only when it can help --


@pytest.mark.parametrize(
    ("verify_hash", "source", "sizes", "expected"),
    [
        # These files have no snapshot checksum, so size determines the lookup.
        ("auto", "openneuro", [_download._MULTIPART_THRESHOLD], True),
        ("auto", "openneuro", [_download._MULTIPART_THRESHOLD - 1], False),
        ("auto", "openneuro", [10, 20], False),
        # Boundary: exactly at the threshold counts, and an unknown size does not.
        ("auto", "openneuro", [None], False),
        # "nemar" always asks, "True"/False never do.
        ("nemar", "openneuro", [10], True),
        (True, "openneuro", [_download._MULTIPART_THRESHOLD], False),
        (False, "openneuro", [_download._MULTIPART_THRESHOLD], False),
        # A NEMAR download already carries checksums, so never ask again.
        ("auto", "nemar", [_download._MULTIPART_THRESHOLD], False),
        ("nemar", "nemar", [_download._MULTIPART_THRESHOLD], False),
    ],
)
def test_nemar_checksums_are_requested_only_when_useful(
    tmp_path: Path, verify_hash, source, sizes, expected
):
    """`auto` must pay for the extra request exactly when it buys something."""
    files = [
        DatasetFile(
            filename=f"sub-01/f{i}.bin",
            urls=[f"https://example.com/{i}"],
            size=size,
            id=str(i),
        )
        for i, size in enumerate(sizes)
    ]
    snapshot = Snapshot(id="ds000246:1.0.1", files=files)

    with (
        patch.object(_metadata, "get_snapshot", return_value=snapshot),
        patch.object(_download, "_get_local_tag", return_value=None),
        patch.object(_download, "_download_files", return_value=[]),
        patch.object(
            _download, "_apply_nemar_checksums", side_effect=lambda f, **kw: f
        ) as mock_apply,
    ):
        download(
            dataset="ds000246",
            tag="1.0.1",
            target_dir=tmp_path,
            verify_hash=verify_hash,
            source=source,
        )

    assert mock_apply.called is expected


@pytest.mark.parametrize(
    ("verify", "other_size", "lookup_expected", "readme_checksum"),
    [
        ("auto", 5, False, None),
        ("auto", _download._MULTIPART_THRESHOLD, True, None),
        ("nemar", 5, True, None),
        ("nemar", 5, True, ("bad", "md5")),
        ("nemar", 5, True, ("z" * 64, "sha256")),
        (True, 5, False, None),
        (False, 5, False, None),
    ],
)
def test_snapshot_checksum_priority(
    tmp_path, verify, other_size, lookup_expected, readme_checksum, capsys
):
    """Only explicit NEMAR verification replaces covered snapshot checksums."""
    size = _download._MULTIPART_THRESHOLD
    native = _snapshot_file(f"MD5E-s{size}--{_MD5}", annexed=True, size=size)
    other = DatasetFile(id="unknown", filename="other", size=other_size)
    uncovered = _snapshot_file(_BLOB, annexed=False)
    uncovered.filename = "README"
    snapshot = Snapshot(id="ds000246:1.0.1", files=[native, other, uncovered])
    manifest = {"file": ("0" * 32, "md5"), "other": (_SHA256, "sha256")}
    if readme_checksum:
        manifest["README"] = readme_checksum
    with (
        patch.object(_metadata, "get_snapshot", return_value=snapshot),
        patch.object(_download, "_download_files", return_value=[]) as transfer,
        patch.object(
            _download._nemar, "get_checksums", return_value=manifest
        ) as lookup,
    ):
        download(
            dataset="ds000246",
            target_dir=tmp_path,
            source="openneuro",
            verify_hash=verify,
        )
    assert lookup.called is lookup_expected
    assert transfer.call_args.kwargs["verify_hash"] is bool(verify)
    first, second, third = transfer.call_args.kwargs["files"]
    assert first.checksum == ("0" * 32 if verify == "nemar" else _MD5)
    assert second.checksum == (_SHA256 if lookup_expected else None)
    assert third.checksum == _BLOB
    assert native.checksum == _MD5  # Don't mutate the original snapshot.
    if verify == "nemar":
        output = " ".join(capsys.readouterr().err.split())
        assert "Using NEMAR checksums for 2 of 3 files" in output
        assert "Falling back to OpenNeuro verification" in output


@pytest.mark.parametrize("filled", [True, False])
def test_missing_checksum_after_auto_lookup(tmp_path, capsys, filled):
    """A manifest checksum enables local verification and suppresses the warning."""
    file = _snapshot_file("unknown", annexed=True)
    snapshot = Snapshot(id="ds000246:1.0.1", files=[file])
    manifest = {"file": (_SHA256, "sha256")} if filled else {}
    target = tmp_path / "file"
    target.write_bytes(b"wrong")
    client = _make_dataset_client(bodies={"file": b"hello"})
    with (
        patch.object(_download, "_MULTIPART_THRESHOLD", 5),
        patch.object(_metadata, "get_snapshot", return_value=snapshot),
        patch.object(
            _download._nemar, "get_checksums", return_value=manifest
        ) as lookup,
        patch.object(_download.niquests, "AsyncSession") as session,
    ):
        session.return_value.__aenter__.return_value = client
        download(dataset="ds000246", target_dir=tmp_path, source="openneuro")
    lookup.assert_called_once()
    client.head.assert_not_awaited()
    assert _requested_ranges(client) == ([None] if filled else [])
    assert target.read_bytes() == (b"hello" if filled else b"wrong")
    assert ("No usable checksum" in capsys.readouterr().err) is not filled


@pytest.mark.parametrize("body", [b"hello", b"other"])
@pytest.mark.parametrize("prefer_nemar", [False, True])
def test_checksum_selection_on_retry(tmp_path, body, prefer_nemar):
    """Retries never switch to a different checksum, even if it matches."""
    native = _snapshot_file(_BLOB, annexed=False)
    digest = hashlib.sha256(b"other").hexdigest()
    manifest = {"file": (digest, "sha256")}
    with patch.object(_download._nemar, "get_checksums", return_value=manifest):
        files = _download._apply_nemar_checksums(
            [native],
            dataset_id="ds000246",
            tag="1.0.1",
            max_retries=0,
            retry_backoff=0,
            metadata_timeout=1,
            prefer_nemar=prefer_nemar,
        )
    client = _make_dataset_client(
        bodies={"file": body}, etag=hashlib.md5(body).hexdigest()
    )
    failures, _ = _run_download_files(
        tmp_path, client, files, verify_hash=True, max_retries=1
    )
    client.head.assert_not_awaited()
    if body == (b"other" if prefer_nemar else b"hello"):
        assert not failures
        assert (tmp_path / "file").read_bytes() == body
    else:
        assert client.get.await_count == 2
        assert f"expected {digest if prefer_nemar else _BLOB}" in failures[0][1].reason
        assert not (tmp_path / "file").exists()


def test_auto_ignores_the_size_of_excluded_files(tmp_path: Path):
    """A huge file the user excluded must not trigger a NEMAR request."""
    snapshot = Snapshot(
        id="ds000246:1.0.1",
        files=[
            DatasetFile(
                filename="sub-01/huge.bin",
                urls=["https://example.com/huge"],
                size=_download._MULTIPART_THRESHOLD * 4,
                id="huge",
            ),
            DatasetFile(
                filename="sub-02/small.bin",
                urls=["https://example.com/small"],
                size=10,
                id="small",
            ),
            DatasetFile(filename="code/script.py", id="script"),
        ],
    )
    with (
        patch.object(_metadata, "get_snapshot", return_value=snapshot),
        patch.object(_download, "_get_local_tag", return_value=None),
        patch.object(_download, "_download_files", return_value=[]) as transfer,
        patch.object(
            _download, "_apply_nemar_checksums", side_effect=lambda f, **kw: f
        ) as mock_apply,
    ):
        download(
            dataset="ds000246",
            tag="1.0.1",
            target_dir=tmp_path,
            include="sub-*",
            exclude="sub-01",
            verify_hash="auto",
        )

    assert not mock_apply.called
    transfer.assert_awaited_once()
    assert transfer.await_args is not None
    assert transfer.await_args.kwargs["files"] == [snapshot.files[1]]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], "auto"),
        (["--nemar-checksums"], "nemar"),
        (["--no-nemar-checksums"], True),
        (["--no-verify-hash"], False),
        (["--no-verify-hash", "--no-nemar-checksums"], False),
    ],
)
def test_verify_hash_cli_mapping(argv, expected):
    """The CLI flags map onto download()'s verify_hash values."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    with patch("openneuro._cli.download") as mock_download:
        result = runner.invoke(app, ["download", "--dataset=ds000246", *argv])

    assert result.exit_code == 0, result.output
    assert mock_download.call_args.kwargs["verify_hash"] == expected


def test_nemar_checksums_conflicts_with_no_verify_hash():
    """Asking for NEMAR checksums and no verification at once is refused."""
    from typer.testing import CliRunner

    from openneuro._cli import app

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["download", "--dataset=ds000246", "--no-verify-hash", "--nemar-checksums"],
    )
    assert result.exit_code == 2
