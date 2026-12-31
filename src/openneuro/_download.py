"""Openneuro download module.

The flow is roughly:

download
  _get_download_metadata
    _get_openneuro_metadata      (source="openneuro")
      _check_snapshot_exists
          _safe_query
    _nemar.get_metadata          (source="nemar")
  _get_local_tag
  _glob.glob_filter
  _summary_files
  _download_files
    _download_file
      _attempt_download
        _retrieve_and_write_to_disk
"""

import asyncio
import contextlib
import dataclasses
import hashlib
import json
import logging
import re
import shlex
import string
import tempfile
import threading
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
)
from difflib import get_close_matches
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit

import aiofiles
import niquests
from niquests.cookies import RequestsCookieJar
from pydantic import ValidationError
from rich.markup import escape
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from openneuro import __version__, _glob, _nemar
from openneuro._config import Source, get_source, get_token, init_config
from openneuro._console import _probe_unicode as _probe_unicode
from openneuro._console import _unicode, _write_retry, console, cprint
from openneuro._console import unicode_ok as unicode_ok
from openneuro._http import (
    RetryReason,
    allowed_retry_codes,
    allowed_retry_exceptions,
    failed_after,
    request_metadata,
    retry_reason_for_exception,
    retry_reason_for_status,
    retry_sync,
)
from openneuro._http import user_agent_header as user_agent_header
from openneuro._models import Checksum, ChecksumAlgorithm, DatasetFile, Snapshot


def login() -> None:
    """Login to OpenNeuro and store an access token."""
    init_config()


_T = TypeVar("_T")


class _RetryableError(Exception):
    """Raised inside _attempt_download to signal the caller should retry.

    Always carries a `retry_reason`: callers pass one for retryable HTTP
    statuses and network errors, so the retry can honour the server's
    `Retry-After` and pause other downloads from a throttling host. Otherwise
    it is built from `message`.
    """

    def __init__(
        self, message: str = "", *, retry_reason: RetryReason | None = None
    ) -> None:
        self.retry_reason = retry_reason or RetryReason(reason=message or "Error")
        super().__init__(self.retry_reason.reason)


class _JSONErrorResponse(_RetryableError):
    """The response describes an error, not the requested file."""


def _cooldown_key(url: str) -> tuple[str | None, int | None]:
    """Group requests by case-insensitive hostname and effective port."""
    parts = urlsplit(url)
    port = parts.port
    if port is None:
        port = {"http": 80, "https": 443}.get(parts.scheme)
    return parts.hostname, port


class _HostCooldown:
    """A per-host pause shared by all concurrent downloads.

    When a host rate-limits us (or asks us to wait via `Retry-After`), every
    download from that host holds off, rather than each one tripping the limit
    again — and burning one of its retries — before backing off on its own.

    A waiting download gives up its slot so other hosts can still make progress.
    """

    def __init__(self) -> None:
        self._until: dict[tuple[str | None, int | None], float] = {}

    def extend(self, url: str, seconds: float) -> None:
        host = _cooldown_key(url)
        until = time.monotonic() + seconds
        if until > self._until.get(host, 0.0):
            self._until[host] = until

    @contextlib.asynccontextmanager
    async def slot(
        self, url: str, semaphore: asyncio.Semaphore
    ) -> AsyncGenerator[
        Callable[[niquests.PreparedRequest | niquests.Response], Awaitable[None]], None
    ]:
        """Reserve a slot and recheck the destination on each redirect."""
        held = False

        async def acquire(destination: str) -> None:
            nonlocal held
            host = _cooldown_key(destination)
            # A cooldown may start or be extended during either await.
            while True:
                remaining = self._until.get(host, 0.0) - time.monotonic()
                if remaining > 0:
                    if held:
                        semaphore.release()
                        held = False
                    await asyncio.sleep(remaining)
                elif not held:
                    await semaphore.acquire()
                    held = True
                else:
                    return

        async def before_request(
            request: niquests.PreparedRequest | niquests.Response,
        ) -> None:
            if request.url:
                await acquire(request.url)

        try:
            await acquire(url)
            yield before_request
        finally:
            if held:
                semaphore.release()


@dataclasses.dataclass
class _ResumeState:
    """State shared across a file's download attempts.

    Once the server rejects a Range request, later attempts go straight to a
    full GET instead of sending a Range that will be rejected again. This lasts
    until a restart has written new bytes, which can then be resumed.
    """

    require_full_get: bool = False
    # Remember which metadata request the server accepts across retries.
    probe_method: Literal["head", "range", "get"] = "head"
    # A retry may refresh the checksum, but must not silently lose it.
    etag_md5: str | None = None
    # Bytes written by this run that are still part of the file.
    retained_bytes: int = 0
    # Keep full replacements on the same filesystem for an atomic rename.
    replacement_dir: tempfile.TemporaryDirectory[str] | None = None

    def download_path(self, outfile: Path) -> Path:
        """Resume a pending replacement rather than the original file."""
        if self.replacement_dir is not None:
            return Path(self.replacement_dir.name) / outfile.name
        return outfile

    def remember_etag(self, response: niquests.Response) -> None:
        """Keep the last usable MD5 if a retry omits it or returns a multipart ETag."""
        etag = (response.headers.get("etag") or "").strip('"')
        if re.fullmatch(r"[0-9a-fA-F]{32}", etag):
            self.etag_md5 = etag.lower()


def _valid_content_range(value: str | None, *, offset: int, size: int) -> bool:
    """Whether a single range covers exactly the remaining bytes of the file."""
    match = re.fullmatch(
        r"bytes ([0-9]+)-([0-9]+)/([0-9]+|\*)", (value or "").strip(), re.I
    )
    if match is None:
        return False
    start, end, total = match.groups()
    return (
        int(start) == offset
        and int(end) == size - 1
        and (total == "*" or int(total) == size)
    )


def _range_rejected(
    response: niquests.AsyncResponse, *, offset: int, size: int
) -> bool:
    """Whether the server refused or mangled a request for the remaining bytes.

    A 200 is not a rejection: the full body simply replaces the partial file.
    """
    if response.status_code == 416:
        return True
    return response.status_code == 206 and not _valid_content_range(
        response.headers.get("Content-Range"), offset=offset, size=size
    )


class _DownloadError(Exception):
    """Terminal per-file download failure.

    Carries a short human-readable reason, the direct download URL (may be
    empty when no URL was available), and a dataset-level debug hint.
    """

    def __init__(self, reason: str, hint: str, url: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.hint = hint
        self.url = url


@dataclasses.dataclass(frozen=True)
class _FileInfo:
    """Per-file metadata collected in `_download_files` before task creation."""

    url: str
    size: int | None
    outfile: Path
    remote_path: str
    checksum: str | None = None
    checksum_algorithm: ChecksumAlgorithm | None = None


def _make_hasher(algorithm: ChecksumAlgorithm, *, size: int | None) -> "hashlib._Hash":
    r"""Create a fresh hasher for `algorithm`.

    A *factory* rather than a shared object because a download may hash the
    same file more than once (verifying an existing file, then re-hashing while
    resuming), and because the `"git"` algorithm needs its length prefix
    re-applied each time.

    `"git"` is a git *blob* hash: SHA-1 over ``b"blob <size>\0"`` followed by
    the contents, so the total size must be known before the first byte is fed
    in.
    """
    if algorithm == "md5":
        return hashlib.md5()
    if algorithm == "sha256":
        return hashlib.sha256()
    if algorithm == "git":
        if size is None:
            raise ValueError("A git blob hash requires the file size up front.")
        hasher = hashlib.sha1()
        hasher.update(b"blob %d\0" % size)
        return hasher
    raise ValueError(f"Unknown checksum algorithm: {algorithm!r}")


def _hash_local_file(
    path: Path, algorithm: ChecksumAlgorithm, *, size: int | None
) -> "hashlib._Hash":
    """Hash local bytes using the whole file's size for the Git blob header."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, lambda: _make_hasher(algorithm, size=size))


async def _hash_local_file_async(
    path: Path, algorithm: ChecksumAlgorithm, *, size: int | None
) -> "hashlib._Hash":
    """Keep the file and verification slot in use until the reader closes."""
    worker = asyncio.create_task(
        asyncio.to_thread(_hash_local_file, path, algorithm, size=size)
    )
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # Cancelling the await cannot stop the thread. Even repeated cancellation
        # must not let cleanup or replacement race the reader.
        while not worker.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({worker})
        if not worker.cancelled():
            worker.exception()  # Observe any read error; cancellation takes priority.
        raise


@dataclasses.dataclass
class _DownloadStats:
    """Running tallies of what was actually fetched over the network.

    Files that already exist locally with a matching size (and hash) are
    skipped, so these counts reflect only the data that was really downloaded.
    """

    n_files: int = 0
    n_bytes: int = 0


_MAX_CONCURRENT_HEAD_REQUESTS = 50
_MAX_CONCURRENT_FILE_VERIFICATIONS = 4

# GraphQL endpoint and queries.

_openneuro_host = "openneuro.org"
_openneuro_url_prefix = f"https://{_openneuro_host}/crn/"
gql_url = f"{_openneuro_url_prefix}graphql"

dataset_query_template = string.Template(
    """
    query {
        dataset(id: "$dataset_id") {
            latestSnapshot {
                id
                files(recursive: true) {
                    filename
                    urls
                    size
                    annexed
                    directory
                    id
                }
            }
        }
    }
"""
)

all_snapshots_query_template = string.Template(
    """
    query {
        dataset(id: "$dataset_id") {
            snapshots {
                id
            }
        }
    }
"""
)

snapshot_query_template = string.Template(
    """
    query {
        snapshot(datasetId: "$dataset_id", tag: "$tag") {
            id
            files(recursive: true) {
                filename
                urls
                size
                annexed
                directory
                id
            }
        }
    }
"""
)


_debug_hint_template = string.Template(
    "If this is unexpected:\n\n"
    f"1. Navigate to {gql_url}\n"
    "2. Enter and run the operation: `$query_str`\n"
    '3. In the Response, try to manually download the "urls" for the '
    "failing files listed above.\n\n"
    "If the download fails, open a GitHub issue like "
    "https://github.com/OpenNeuroOrg/openneuro/issues/3145"
)


def _make_nemar_debug_hint(dataset_id: str) -> str:
    """Build the dataset-level debug hint for a NEMAR download.

    The URL is spelled out rather than left as placeholders: NEMAR addresses
    this dataset by its own ID (`on…`, not the `ds…` the caller passed) and by
    its own version numbering (not the OpenNeuro tag), so a hint the reader has
    to fill in themselves would send them to a 404. Pointing at the dataset
    landing page also sidesteps the version entirely — it lists every version
    together with its `manifest_url`.
    """
    nemar_id = _nemar.to_nemar_id(dataset_id)
    return (
        "If this is unexpected:\n\n"
        f"1. Navigate to {_nemar.NEMAR_DATA_URL}/{nemar_id}/ — NEMAR mirrors "
        f"{dataset_id} as {nemar_id}, and this lists each version it holds "
        'along with a "manifest_url" (relative to '
        f"{_nemar.NEMAR_DATA_URL}).\n"
        '2. Open that manifest and try to manually download the "bytes_url" '
        "for the failing files listed above.\n\n"
        'You can also pass source="openneuro" to download the same data from '
        "OpenNeuro instead."
    )


# `DatasetDOI` as written by OpenNeuro, e.g. "10.18112/openneuro.ds000117.v1.1.0",
# and as rewritten by NEMAR, e.g. "10.82901/nemar.on000117" (optionally carrying
# NEMAR's own ".v1.0.0" suffix, which is deliberately not captured: it is NEMAR's
# numbering, not an OpenNeuro revision).
_OPENNEURO_DOI_RE = re.compile(
    r"^10\.18112/openneuro\.ds(?P<number>\d+)\.v(?P<version>.+)$"
)
_NEMAR_DOI_RE = re.compile(r"^10\.82901/nemar\.on(?P<number>\d+)(?:\.v.+)?$")

#: Size at or above which an OpenNeuro file is likely to have been uploaded to
#: S3 in multiple parts, making its `ETag` a digest-of-digests rather than an
#: MD5 of the contents — and so useless for verification.
#:
#: Only triggers a NEMAR lookup for files without a usable snapshot checksum.
#:
#: 1 GiB matches OpenNeuro's observed part size: across ds000117, ds000246,
#: ds002578, ds004317, and ds005398, the largest single-part file was 929.6 MB
#: and the smallest multipart one 1175.0 MB, with part counts (`-3` at ~2.7 GB,
#: `-4` at ~3.2 GB) consistent throughout.
_MULTIPART_THRESHOLD = 1024**3


def _auth_cookies(*, announce: bool = False) -> RequestsCookieJar:
    """Return the API-token cookie jar, or an empty jar when not logged in.

    The cookie is scoped to ``openneuro.org`` rather than left domain-less (as a
    plain ``dict`` of cookies would be), so that cookielib refuses to attach it
    to any other host. That matters because a file's ``urls`` may point at
    pre-signed ``s3.amazonaws.com`` links, and because the OpenNeuro endpoints
    are free to start redirecting elsewhere: the token must never ride along.
    """
    jar = RequestsCookieJar()
    try:
        token = get_token()
    except ValueError:
        return jar  # No login
    jar.set("accessToken", token, domain=_openneuro_host, path="/")
    if announce:
        cprint("🍪 Using API token to log in")
    return jar


def _safe_query(
    query: str, *, timeout: float | None = None
) -> tuple[dict[str, Any] | None, RetryReason | None]:
    """Run a GraphQL query, returning the JSON or why it is worth retrying."""
    cookies = _auth_cookies(announce=True)

    response, reason = request_metadata(
        lambda client: client.post(
            gql_url,
            json={"query": query},
            timeout=timeout,
            headers=user_agent_header,
            cookies=cookies,
            stream=True,
        )
    )
    if response is None:
        return None, reason

    try:
        response_json = response.json()
    except json.JSONDecodeError:
        raise RuntimeError(f"GraphQL request failed (HTTP {response.status_code})")

    return response_json, None


def _check_snapshot_exists(
    *, dataset_id: str, tag: str, max_retries: int, retry_backoff: float
) -> None:
    query = all_snapshots_query_template.substitute(dataset_id=dataset_id)
    response_json = _retry_request(
        query,
        what="fetching list of snapshots",
        timeout=60.0,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )

    raw_snapshots = response_json["data"]["dataset"]["snapshots"]
    tags = [s["id"].replace(f"{dataset_id}:", "") for s in raw_snapshots]

    if tag not in tags:
        raise RuntimeError(
            f'The requested snapshot with the tag "{tag}" '
            f"does not exist for dataset {dataset_id}. "
            f"Existing tags: {', '.join(tags)}"
        )


def _get_download_metadata(
    *,
    dataset_id: str,
    tag: str | None = None,
    source: Source = "openneuro",
    max_retries: int,
    retry_backoff: float = 0.5,
    metadata_timeout: float = 15.0,
) -> Snapshot:
    """Retrieve dataset metadata required for the download.

    Dispatches to whichever source was requested. Both return the same
    `Snapshot`, so the rest of the download is source-agnostic.
    """
    if source == "nemar":
        return _nemar.get_metadata(
            dataset_id=dataset_id,
            tag=tag,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            metadata_timeout=metadata_timeout,
        )
    return _get_openneuro_metadata(
        dataset_id=dataset_id,
        tag=tag,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        metadata_timeout=metadata_timeout,
    )


def _openneuro_checksum(file: DatasetFile) -> Checksum | None:
    """Interpret OpenNeuro's snapshot ID, not arbitrary DatasetFile IDs."""
    if file.directory is not False:
        return None
    if file.annexed is True:
        match = re.fullmatch(
            r"(MD5|SHA256)(E?)-s(0|[1-9][0-9]*)--([0-9a-fA-F]+)"
            r"((?:\.[a-zA-Z0-9_+-]+)*)",
            file.id,
        )
        if not match:
            return None
        backend, extended, size, digest, suffix = match.groups()
        if suffix and not extended:
            return None
        if file.size is not None and size != str(file.size):
            return None
        if backend == "MD5" and len(digest) == 32:
            return digest.lower(), "md5"
        if backend == "SHA256" and len(digest) == 64:
            return digest.lower(), "sha256"
    elif file.annexed is False and file.size is not None and file.size >= 0:
        # OpenNeuro reports ordinary symlinks with the link blob's OID but
        # size zero. GraphQL exposes no symlink flag, so only accept the
        # canonical empty blob at that size.
        empty_blob = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
        if file.size == 0:
            return (file.id, "git") if file.id == empty_blob else None
        if file.id in (empty_blob, "0" * 40):
            return None
        if re.fullmatch(r"[0-9a-f]{40}", file.id):
            return file.id, "git"
    return None


def _get_openneuro_metadata(
    *,
    dataset_id: str,
    tag: str | None = None,
    max_retries: int,
    retry_backoff: float = 0.5,
    metadata_timeout: float = 15.0,
) -> Snapshot:
    """Retrieve dataset metadata from OpenNeuro's GraphQL API."""
    if tag is None:
        query = dataset_query_template.substitute(dataset_id=dataset_id)
    else:
        _check_snapshot_exists(
            dataset_id=dataset_id,
            tag=tag,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        query = snapshot_query_template.substitute(dataset_id=dataset_id, tag=tag)

    response_json = _retry_request(
        query,
        what=f"retrieving metadata for {dataset_id}",
        timeout=metadata_timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )
    if tag is None:
        raw = response_json["data"]["dataset"]["latestSnapshot"]
    else:
        raw = response_json["data"]["snapshot"]
    try:
        snapshot = Snapshot.model_validate(raw)
    except ValidationError as e:
        sanitized_details = json.dumps(
            e.errors(include_input=False), indent=2, default=str
        )
        raise RuntimeError(
            "The OpenNeuro API returned an unexpected response. "
            "Please open an issue at "
            "https://github.com/openneuro-py/openneuro-py/issues\n\n"
            f"Validation details: {sanitized_details}"
        ) from e

    for file in snapshot.files:
        if checksum := _openneuro_checksum(file):
            file.checksum, file.checksum_algorithm = checksum
    return snapshot


def _retry_request(
    query: str, *, what: str, timeout: float, max_retries: int, retry_backoff: float
) -> dict[str, Any]:
    def attempt() -> tuple[dict[str, Any] | None, RetryReason | None]:
        response_json, retry_reason = _safe_query(query, timeout=timeout)
        # Sometimes we do get a response, but it contains a gateway timeout error
        # message (504 or 502 status code)
        if response_json is not None and "errors" in response_json:
            error_message = response_json["errors"][0]["message"]
            if (
                error_message.startswith(("504", "502", "connect ECONNREFUSED"))
                or error_message.endswith("due to timeout")
                or error_message == "fetch failed"
            ):
                return None, RetryReason(reason=f"Server error ({error_message})")
        return response_json, retry_reason

    response_json = retry_sync(
        attempt, what=what, max_retries=max_retries, retry_backoff=retry_backoff
    )
    if response_json is None:
        raise RuntimeError(f"Error when {what}.")
    assert isinstance(response_json, dict)
    if "errors" in response_json:
        error_message = response_json["errors"][0]["message"]
        if error_message == "You do not have access to read this dataset.":
            try:
                # Do we have an API token?
                get_token()
                raise RuntimeError(
                    "We were not permitted to download "
                    f"this dataset ({what}). Perhaps your user "
                    "does not have access to it, or "
                    "your API token is wrong."
                )
            except ValueError as e:
                # We don't have an API token.
                raise RuntimeError(
                    "It seems that this is a restricted "
                    f"dataset ({what}). However, your API token is "
                    "not configured properly, so we could "
                    f"not log you in. {e}"
                )
        else:
            raise RuntimeError(f'Query failed when {what}: "{error_message}"')
    return response_json


def _resolve_hint(*, query_str: str, debug_hint: str | None) -> str:
    """Return the dataset-level debug hint shown alongside failures.

    NEMAR downloads pass their own hint; OpenNeuro downloads build one that
    walks the user through re-running the GraphQL query by hand.
    """
    if debug_hint is not None:
        return debug_hint
    return _debug_hint_template.substitute(query_str=query_str)


async def _download_file(
    *,
    client: niquests.AsyncSession,
    url: str,
    remote_file_size: int | None,
    outfile: Path,
    remote_path: str,
    verify_hash: bool,
    verify_size: bool,
    max_retries: int,
    retry_backoff: float,
    semaphore: asyncio.Semaphore,
    head_semaphore: asyncio.Semaphore,
    verification_semaphore: asyncio.Semaphore,
    cooldown: _HostCooldown,
    query_str: str,
    progress: Progress,
    overall_task: TaskID,
    stats: _DownloadStats,
    checksum: str | None = None,
    checksum_algorithm: ChecksumAlgorithm | None = None,
    debug_hint: str | None = None,
) -> None:
    """Download an individual file, retrying on transient errors."""
    resume = _ResumeState()
    try:
        for attempt in range(max_retries + 1):
            try:
                num_bytes = await _attempt_download(
                    client=client,
                    url=url,
                    remote_file_size=remote_file_size,
                    outfile=resume.download_path(outfile),
                    remote_path=remote_path,
                    verify_hash=verify_hash,
                    verify_size=verify_size,
                    semaphore=semaphore,
                    head_semaphore=head_semaphore,
                    verification_semaphore=verification_semaphore,
                    cooldown=cooldown,
                    retry_backoff=retry_backoff,
                    query_str=query_str,
                    progress=progress,
                    overall_task=overall_task,
                    is_retry=attempt > 0,
                    resume=resume,
                    checksum=checksum,
                    checksum_algorithm=checksum_algorithm,
                    debug_hint=debug_hint,
                )
                if resume.replacement_dir is not None:
                    resume.download_path(outfile).replace(outfile)
                    resume.retained_bytes = 0
                if num_bytes is not None:
                    stats.n_files += 1
                    stats.n_bytes += num_bytes
                return
            except _RetryableError as err:
                retry_reason = err.retry_reason
                delay = retry_reason.delay(retry_backoff)
                if attempt < max_retries:
                    _write_retry(
                        what=f"downloading {remote_path}",
                        reason=retry_reason.reason,
                        retry=max_retries - attempt,
                        backoff=delay,
                    )
                    await asyncio.sleep(delay)
                    retry_backoff *= 2
                else:
                    raise _DownloadError(
                        reason=retry_reason.reason + failed_after(max_retries),
                        hint=_resolve_hint(query_str=query_str, debug_hint=debug_hint),
                        url=url,
                    ) from (err.__cause__ or err)
    except _DownloadError as exc:
        # Report as soon as it is terminal: the end-of-run summary can be
        # hours away on a large dataset.
        cprint(
            _unicode(
                f"Failed to download {remote_path}: {exc.reason}", emoji="❌", end=""
            ),
            level=logging.WARNING,
        )
        raise
    finally:
        if resume.replacement_dir is not None:
            # A failed replacement leaves no resumable bytes on disk.
            if resume.retained_bytes:
                progress.update(overall_task, advance=-resume.retained_bytes)
            resume.replacement_dir.cleanup()


async def _attempt_download(
    *,
    client: niquests.AsyncSession,
    url: str,
    remote_file_size: int | None,
    outfile: Path,
    remote_path: str,
    verify_hash: bool,
    verify_size: bool,
    semaphore: asyncio.Semaphore,
    head_semaphore: asyncio.Semaphore,
    verification_semaphore: asyncio.Semaphore,
    cooldown: _HostCooldown,
    retry_backoff: float,
    query_str: str,
    progress: Progress,
    overall_task: TaskID,
    is_retry: bool,
    resume: _ResumeState,
    checksum: str | None = None,
    checksum_algorithm: ChecksumAlgorithm | None = None,
    debug_hint: str | None = None,
) -> int | None:
    """Return bytes downloaded across attempts, or None for a local skip."""
    hint = _resolve_hint(query_str=query_str, debug_hint=debug_hint)
    exists = outfile.exists()
    local_file_size = outfile.stat().st_size if exists else 0
    complete = exists and local_file_size == remote_file_size
    partial = remote_file_size is not None and 0 < local_file_size < remote_file_size
    if partial and not is_retry:
        progress.update(overall_task, advance=local_file_size)
    # For debugging purposes, if there is a problem with a specific file, lines like
    # this can help (used for https://github.com/OpenNeuroOrg/openneuro/issues/3665):
    #
    # cprint(f"Downloading: {outfile.name} from {url}")
    # cprint(f"Query:       {query_str}")
    # if outfile.name == "lh.sphere":
    #     raise RuntimeError(query_str)

    # The OpenNeuro servers are sometimes very slow to respond, so use a
    # gigantic timeout for those. niquests applies the timeout to connecting
    # and reading only; tasks may legitimately wait a long time for a
    # connection from the shared session's pool, and the semaphores are the
    # sole concurrency throttle.
    if url.startswith((_openneuro_url_prefix, _nemar.NEMAR_DATA_URL)):
        timeout = 60
    else:
        timeout = 5

    def retry_error(response: niquests.Response) -> _RetryableError | None:
        if response.status_code not in allowed_retry_codes:
            return None
        reason = retry_reason_for_status(response.status_code, response.headers)
        # Pause peers before closing the response can yield to another task,
        # even if this file is out of retries. Use our own backoff only when
        # the server didn't specify a wait.
        if reason.throttled:
            cooldown.extend(
                response.url or url,
                retry_backoff if reason.retry_after is None else reason.retry_after,
            )
        return _RetryableError(retry_reason=reason)

    async def get(headers: dict[str, str]) -> niquests.AsyncResponse:
        # Since niquests 3.18.8, pre_request also runs on automatic redirects.
        response = await client.get(
            url,
            headers=headers,
            timeout=timeout,
            stream=True,
            hooks={"pre_request": [before_request]},
        )
        if error := retry_error(response):
            # A network error during cleanup must not mask the server's reply.
            with contextlib.suppress(*allowed_retry_exceptions):
                await response.close()
            raise error
        return response

    # Git blob hashing needs the size for its length prefix.
    if (
        checksum is None
        or checksum_algorithm is None
        or (checksum_algorithm == "git" and remote_file_size is None)
    ):
        checksum = None
        checksum_algorithm = "md5"
    use_etag = verify_hash and checksum is None

    # Probe only when an ETag could let us skip a GET. Otherwise the data
    # response itself supplies the ETag, including on retries and resumes.
    if complete and use_etag and resume.etag_md5 is None:
        try:
            async with cooldown.slot(url, head_semaphore) as before_request:
                if resume.probe_method == "head":
                    response = await client.head(
                        url, headers=user_agent_header, timeout=timeout
                    )
                    if error := retry_error(response):
                        raise error
                    if response.status_code == 403:
                        # S3 pre-signed GET URLs may reject HEAD (gh-385).
                        resume.probe_method = "range"
                if resume.probe_method == "range":
                    # A one-byte GET returns the same headers, including the ETag.
                    response = await get({**user_agent_header, "Range": "bytes=0-0"})
                    if response.status_code == 416:
                        # An empty object has no satisfiable byte range.
                        resume.probe_method = "get"
                    await response.close()
                if resume.probe_method == "get":
                    response = await get(user_agent_header)
                    await response.close()
                if not response.ok:
                    raise _DownloadError(
                        reason=f"HEAD request failed with HTTP {response.status_code}",
                        hint=hint,
                        url=url,
                    )
                resume.remember_etag(response)
        except allowed_retry_exceptions as exc:
            raise _RetryableError(retry_reason=retry_reason_for_exception(exc)) from exc

    request_headers: dict[str, str] = user_agent_header.copy()
    request_headers["Accept-Encoding"] = ""  # Disable compression

    mode: Literal["ab", "wb"] = "wb"
    if complete:
        remote_file_hash = resume.etag_md5 if use_etag else checksum
        mismatch = False
        if verify_hash and remote_file_hash is not None:
            async with verification_semaphore:
                hash_ = await _hash_local_file_async(
                    outfile, checksum_algorithm, size=remote_file_size
                )
            mismatch = hash_.hexdigest() != remote_file_hash

        if mismatch:
            desc = f"Re-downloading {outfile.name}: file hash mismatch."
        else:
            if resume.retained_bytes:
                # A previous GET wrote the entire file before a network error.
                return resume.retained_bytes
            progress.update(overall_task, advance=local_file_size)
            return None
    elif partial:
        desc = f"Resuming {outfile.name}"
        if not resume.require_full_get:
            request_headers["Range"] = f"bytes={local_file_size}-"
    elif exists and remote_file_size is not None and local_file_size > remote_file_size:
        # Local file is larger than remote – overwrite.
        desc = f"Re-downloading {outfile.name}: file size mismatch."
    elif exists and remote_file_size is None:
        # Remote size unknown – re-download to be safe.
        desc = f"Re-downloading {outfile.name}: remote file size unknown."
    else:
        # File doesn't exist locally, download entirely.
        desc = outfile.name

    if exists and not partial and resume.retained_bytes:
        # Only discard bytes written and counted by this run.
        progress.update(overall_task, advance=-local_file_size)
        outfile.unlink()
        resume.retained_bytes = 0
        local_file_size = 0

    # Download under the network limit, separate from local verification.
    try:
        async with cooldown.slot(url, semaphore) as before_request:
            response = await get(request_headers)
            if "Range" in request_headers:
                assert remote_file_size is not None
                if _range_rejected(
                    response, offset=local_file_size, size=remote_file_size
                ):
                    # The server will not serve this range, and asking again
                    # will not change that, so fall back to a full GET right
                    # away rather than spending a retry on it.
                    resume.require_full_get = True
                    await response.close()
                    # Copy: the rejected request may still reference the dict.
                    request_headers = request_headers.copy()
                    del request_headers["Range"]
                    response = await get(request_headers)
            # Explicitly close for niquests < 3.19, where AsyncResponse
            # isn't an async context manager yet.
            try:
                if not response.ok:
                    raise _DownloadError(
                        reason=f"HTTP {response.status_code} when trying to download",
                        hint=hint,
                        url=url,
                    )

                if partial:
                    if response.status_code == 200:
                        desc = f"Restarting {outfile.name}"
                    elif response.status_code == 206 and "Range" in request_headers:
                        # The Content-Range was validated right after the GET.
                        mode = "ab"
                    else:
                        # E.g. a 206 to the fallback GET, which had no Range.
                        resume.require_full_get = True
                        raise _RetryableError(
                            f"Invalid Content-Range when resuming {remote_path}: "
                            f"{response.headers.get('Content-Range')!r} "
                            f"(HTTP {response.status_code})"
                        )
                elif local_file_size > 0 and resume.replacement_dir is None:
                    # Protect existing bytes, not empty placeholders left by a timeout.
                    resume.replacement_dir = tempfile.TemporaryDirectory(
                        dir=outfile.parent
                    )
                    outfile = resume.download_path(outfile)
                    local_file_size = 0

                return await _retrieve_and_write_to_disk(
                    response=response,
                    outfile=outfile,
                    remote_path=remote_path,
                    mode=mode,
                    resume=resume,
                    desc=desc,
                    local_file_size=local_file_size,
                    remote_file_size=remote_file_size,
                    remote_file_hash=checksum,
                    verify_hash=verify_hash,
                    verify_size=verify_size,
                    progress=progress,
                    overall_task=overall_task,
                    hash_algorithm=checksum_algorithm,
                )
            finally:
                await response.close()
    except allowed_retry_exceptions as exc:
        raise _RetryableError(retry_reason=retry_reason_for_exception(exc)) from exc


_JSON_ERROR_LIMIT = 200


def _check_json_error(data: bytes, remote_path: str) -> None:
    """Reject OpenNeuro's small JSON error responses."""
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return
    if isinstance(payload, dict) and list(payload) == ["error"]:
        raise _JSONErrorResponse(
            f"Error downloading {remote_path}: got JSON error response: {payload}"
        )


async def _read_restart_prefix(
    chunks: AsyncIterator[bytes], *, remote_path: str, expected_size: int | None
) -> bytes:
    """Keep the old file until a restart outgrows a JSON error or is complete."""
    pending = b""
    try:
        async for chunk in chunks:
            pending += chunk
            if len(pending) >= _JSON_ERROR_LIMIT:
                return pending
    except allowed_retry_exceptions:
        # Report a complete error even if the stream subsequently timed out.
        if expected_size is not None:
            _check_json_error(pending, remote_path)
        raise
    if not pending:
        raise _RetryableError(f"Empty response when restarting {remote_path}")
    # Like for fresh downloads, the JSON error check is tied to size
    # verification: a real file such as {"error": 0.1} looks the same, so with
    # verify_size=False the body is accepted (verify_hash can still catch it).
    if expected_size is not None:
        _check_json_error(pending, remote_path)
        if len(pending) != expected_size:
            raise _RetryableError(
                f"Size mismatch for {remote_path}: expected {expected_size} bytes, "
                f"but downloaded {len(pending)} bytes"
            )
    return pending


async def _retrieve_and_write_to_disk(
    *,
    response: niquests.AsyncResponse,
    outfile: Path,
    remote_path: str,
    mode: Literal["ab", "wb"],
    resume: _ResumeState,
    desc: str,
    local_file_size: int,
    remote_file_size: int | None,
    remote_file_hash: str | None,
    verify_hash: bool,
    verify_size: bool,
    progress: Progress,
    overall_task: TaskID,
    hash_algorithm: ChecksumAlgorithm = "md5",
) -> int:
    """Return bytes retained from this and earlier attempts of the same run."""
    restarting = mode == "wb" and local_file_size > 0
    chunks = aiter(await response.iter_content())
    prefix = b""
    if restarting:
        prefix = await _read_restart_prefix(
            chunks,
            remote_path=remote_path,
            expected_size=remote_file_size if verify_size else None,
        )

    # A rejected restart must not change the checksum of the retained prefix.
    previous_etag = resume.etag_md5
    if verify_hash and remote_file_hash is None:
        resume.remember_etag(response)
        remote_file_hash = resume.etag_md5

    hash = None
    if verify_hash and remote_file_hash is not None:
        if mode == "ab":
            hash = await _hash_local_file_async(
                outfile, hash_algorithm, size=remote_file_size
            )
        else:
            hash = _make_hasher(hash_algorithm, size=remote_file_size)

    stream_error = None
    async with aiofiles.open(outfile, mode=mode) as f:
        if mode == "wb":
            resume.retained_bytes = 0
        if restarting:
            await f.write(prefix)
            resume.retained_bytes = len(prefix)
            resume.require_full_get = False
            progress.update(overall_task, advance=len(prefix) - local_file_size)
            local_file_size = len(prefix)
            if hash is not None:
                hash.update(prefix)
        # A transient per-file task that is removed once the file is done, so
        # completed downloads leave no leftover bars behind (gh-323).
        file_task = progress.add_task(
            escape(desc),
            total=remote_file_size,
            completed=local_file_size,
        )
        try:
            # The default chunk_size=-1 yields data as it arrives off the
            # socket (as httpx's aiter_bytes did), which niquests recommends
            # for performance. Compression is disabled (Accept-Encoding: ""),
            # so each chunk's length is the number of raw bytes downloaded.
            async for chunk in chunks:
                await f.write(chunk)
                progress.update(file_task, advance=len(chunk))
                progress.update(overall_task, advance=len(chunk))
                resume.retained_bytes += len(chunk)
                if hash is not None:
                    hash.update(chunk)
        except allowed_retry_exceptions as exc:
            # Flush and check for a JSON error before a retry can reuse these bytes.
            stream_error = exc
        finally:
            progress.remove_task(file_task)

    def discard_response() -> None:
        resume.retained_bytes = 0
        progress.update(overall_task, advance=-outfile.stat().st_size)
        outfile.unlink()

    if verify_size:
        local_file_size = outfile.stat().st_size
        if not restarting and local_file_size < _JSON_ERROR_LIMIT:
            try:
                _check_json_error(outfile.read_bytes(), remote_path)
            except OSError:
                pass
            except _JSONErrorResponse:
                # The ETag describes the error payload, not the file.
                resume.etag_md5 = previous_etag
                discard_response()
                raise

    if stream_error is not None:
        raise stream_error

    if (
        resume.replacement_dir is not None
        and not resume.retained_bytes
        and remote_file_size is None
        and hash is None
    ):
        # Without a size or checksum, an empty body cannot confirm a replacement.
        discard_response()
        raise _RetryableError(f"Empty response when replacing {remote_path}")

    if (
        verify_size
        and remote_file_size is not None
        and local_file_size != remote_file_size
    ):
        # Only a nonempty prefix can be resumed.
        if local_file_size == 0 or local_file_size > remote_file_size:
            discard_response()
        raise _RetryableError(
            f"Size mismatch for {remote_path}: expected "
            f"{remote_file_size} bytes, but downloaded "
            f"{local_file_size} bytes"
        )

    if hash is not None:
        got = hash.hexdigest()
        if got != remote_file_hash:
            # Discard rejected bytes even on the last attempt. Otherwise a
            # later run without a checksum could accept them by size alone.
            discard_response()
            raise _RetryableError(
                f"Hash mismatch for {remote_path}: "
                f"expected {remote_file_hash}, got {got}"
            )

    return resume.retained_bytes


async def _refresh_progress(progress: Progress, interval: float = 0.1) -> None:
    """Refresh *progress* roughly 10x/second from the event loop.

    rich runs a background thread to auto-refresh progress bars in a terminal,
    but disables it in Jupyter notebooks. Driving `refresh` ourselves on the
    download's own event loop keeps the bars live there. Runs until cancelled.
    """
    while True:
        await asyncio.sleep(interval)
        progress.refresh()


def _make_progress() -> Progress:
    """Create the progress display shown while downloading files.

    A single `rich` progress display drives both the persistent "Overall"
    byte-progress bar and the transient per-file bars, which are removed as
    each file finishes. This avoids the blank lines that per-file `tqdm` bars
    left behind on completion (gh-323). It shares the module-level `console`
    so status messages printed with `cprint` interleave cleanly above it.
    """
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
    )


def _validated_outfile(filename: str, *, target_dir: Path, dataset_id: str) -> Path:
    """Join a remote-supplied dataset path onto `target_dir`, refusing escapes.

    `filename` comes from remote metadata (NEMAR's manifest, or OpenNeuro's
    GraphQL API), so an absolute path, a Windows drive or UNC prefix, or a
    `..` component would let that metadata overwrite files anywhere on disk.
    The Windows rules are applied on every OS so a manifest is accepted or
    rejected identically everywhere.
    """

    def _reject(why: str) -> RuntimeError:
        return RuntimeError(
            f"The file list for {dataset_id} contains the unusable path "
            f"{filename!r} ({why}), which would be written outside the "
            f"download directory {target_dir}. Please open an issue at "
            "https://github.com/openneuro-py/openneuro-py/issues"
        )

    if not filename:
        raise _reject("it is empty")
    windows, posix = PureWindowsPath(filename), PurePosixPath(filename)
    # `is_absolute()` misses drive-relative `C:x` and rooted `\\foo`; `anchor` doesn't
    if windows.anchor or posix.anchor:
        raise _reject("it is absolute")
    if ".." in (*windows.parts, *posix.parts):
        raise _reject('it contains a ".." component')

    outfile = target_dir / filename
    # `download()` hands us a resolved `target_dir`, but direct callers may not.
    if not outfile.resolve().is_relative_to(target_dir.resolve()):
        raise _reject("it does not stay inside the download directory")
    return outfile


async def _download_files(
    *,
    target_dir: Path,
    files: Iterable[DatasetFile],
    verify_hash: bool,
    verify_size: bool,
    max_retries: int,
    retry_backoff: float,
    max_concurrent_downloads: int,
    query_str: str,
    stats: _DownloadStats,
    dataset_id: str,
    debug_hint: str | None = None,
) -> list[tuple[str, _DownloadError]]:
    """Download files concurrently, returning a list of per-file failures."""
    # Semaphore (counter) to limit maximum number of concurrent download
    # coroutines.
    semaphore = asyncio.Semaphore(max_concurrent_downloads)
    # Fallback ETag probes have their own limit so they don't block downloads.
    head_semaphore = asyncio.Semaphore(_MAX_CONCURRENT_HEAD_REQUESTS)
    verification_semaphore = asyncio.Semaphore(_MAX_CONCURRENT_FILE_VERIFICATIONS)
    cooldown = _HostCooldown()
    normalized_query_str = " ".join(shlex.split(query_str, posix=False))

    # Collect file metadata before creating tasks so the overall progress
    # bar can be created first and passed to each coroutine.
    file_infos: list[_FileInfo] = []
    pre_failures: list[tuple[str, _DownloadError]] = []
    for file in files:
        outfile = _validated_outfile(
            file.filename, target_dir=target_dir, dataset_id=dataset_id
        )
        if not file.urls:
            pre_failures.append(
                (
                    file.filename,
                    _DownloadError(
                        reason=f"No download URLs for {file.filename}. "
                        "The file may have been removed from the dataset.",
                        hint="",
                    ),
                )
            )
            continue
        url = file.urls[0]

        outfile.parent.mkdir(parents=True, exist_ok=True)
        file_infos.append(
            _FileInfo(
                url=url,
                size=file.size,
                outfile=outfile,
                remote_path=file.filename,
                checksum=file.checksum,
                checksum_algorithm=file.checksum_algorithm,
            )
        )

    total_bytes = sum(fi.size or 0 for fi in file_infos)
    # A single session shared by all download tasks, so open connections are
    # bounded by the pool size instead of the file count. The pool is sized to
    # never throttle below the semaphores: it bounds sockets per host, while
    # the semaphores remain the sole queuing mechanism.
    connection_bound = max_concurrent_downloads + _MAX_CONCURRENT_HEAD_REQUESTS
    async with niquests.AsyncSession(
        pool_connections=connection_bound,
        pool_maxsize=connection_bound,
        # Race IPv6/IPv4 connections (RFC 8305) so a broken stack (e.g.,
        # non-working IPv6) does not stall or fail downloads.
        happy_eyeballs=True,
    ) as client:
        # Restricted datasets need the API token on the file requests too, not
        # just on the GraphQL query that hands out the URLs (gh-367): OpenNeuro
        # answers an unauthenticated HEAD of a restricted object with HTTP 403.
        # The jar is domain-scoped, so pre-signed S3 URLs never see the token.
        client.cookies.update(_auth_cookies())
        with _make_progress() as progress:
            overall_task = progress.add_task("Overall", total=total_bytes)
            download_tasks = [
                _download_file(
                    client=client,
                    url=fi.url,
                    remote_file_size=fi.size,
                    outfile=fi.outfile,
                    remote_path=fi.remote_path,
                    verify_hash=verify_hash,
                    verify_size=verify_size,
                    max_retries=max_retries,
                    retry_backoff=retry_backoff,
                    semaphore=semaphore,
                    head_semaphore=head_semaphore,
                    verification_semaphore=verification_semaphore,
                    cooldown=cooldown,
                    query_str=normalized_query_str,
                    progress=progress,
                    overall_task=overall_task,
                    stats=stats,
                    checksum=fi.checksum,
                    checksum_algorithm=fi.checksum_algorithm,
                    debug_hint=debug_hint,
                )
                for fi in file_infos
            ]
            remote_paths = [fi.remote_path for fi in file_infos]
            del file_infos
            # rich disables its background auto-refresh thread in Jupyter, so
            # drive refreshes ourselves on the download's event loop; otherwise
            # the bars would render once and then appear frozen (gh-323).
            refresher = (
                asyncio.ensure_future(_refresh_progress(progress))
                if console.is_jupyter
                else None
            )
            try:
                results = await asyncio.gather(*download_tasks, return_exceptions=True)
            finally:
                if refresher is not None:
                    refresher.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await refresher
                    progress.refresh()  # paint the final state

    failures: list[tuple[str, _DownloadError]] = list(pre_failures)
    for remote_path, result in zip(remote_paths, results):
        if isinstance(result, _DownloadError):
            failures.append((remote_path, result))
        elif isinstance(result, asyncio.CancelledError):
            raise result
        elif isinstance(result, BaseException):
            # Unexpected exception — wrap it so it ends up in the summary too.
            # Keep the type: these are bugs rather than download failures, and
            # a bare message like "'urls'" says nothing without its KeyError.
            detail = str(result)
            name = type(result).__name__
            failures.append(
                (
                    remote_path,
                    _DownloadError(
                        reason=f"{name}: {detail}" if detail else name, hint=""
                    ),
                )
            )
    return failures


def _apply_nemar_checksums(
    files: list[DatasetFile],
    *,
    dataset_id: str,
    tag: str,
    max_retries: int,
    retry_backoff: float,
    metadata_timeout: float,
    prefer_nemar: bool = False,
) -> list[DatasetFile]:
    """Attach NEMAR's checksums to OpenNeuro files, where they apply.

    Fill gaps by default. Only an explicit request selects NEMAR's checksum
    in preference to a usable snapshot checksum.

    Returns the list unchanged when NEMAR cannot vouch for this revision, so a
    download never fails merely because the mirror was unavailable.
    """
    checksums = _nemar.get_checksums(
        dataset_id=dataset_id,
        tag=tag,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        metadata_timeout=metadata_timeout,
    )
    if not checksums:
        return files

    updated: list[DatasetFile] = []
    n = 0
    for file in files:
        entry = checksums.get(file.filename)
        if entry is None or (file.checksum is not None and not prefer_nemar):
            updated.append(file)
            continue
        checksum, algorithm = entry
        if (
            (algorithm == "git" and file.size is None)
            or len(checksum) != {"md5": 32, "sha256": 64, "git": 40}[algorithm]
            or not re.fullmatch(r"[0-9a-fA-F]+", checksum)
        ):
            updated.append(file)
            continue
        n += 1
        updated.append(
            file.model_copy(
                update={"checksum": checksum.lower(), "checksum_algorithm": algorithm}
            )
        )

    msg = f"Using NEMAR checksums for {n} of {len(files)} files."
    if prefer_nemar and n < len(files):
        msg += " Falling back to OpenNeuro verification for the rest."
    cprint(_unicode(msg, emoji="🔎", end=""))
    return updated


def _source_dataset_tag(local_json: dict[str, Any]) -> str | None:
    """Recover the OpenNeuro revision a NEMAR mirror was made from.

    NEMAR replaces `DatasetDOI` with its own identifier but records the
    OpenNeuro DOI it copied under BIDS' `SourceDatasets`, so a directory filled
    from NEMAR can still report a meaningful OpenNeuro revision. Returns `None`
    when no such record is present.
    """
    for entry in local_json.get("SourceDatasets") or []:
        if not isinstance(entry, dict):
            continue
        doi = str(entry.get("DOI", "")).removeprefix("doi:")
        match = _OPENNEURO_DOI_RE.match(doi)
        if match is not None:
            return match["version"]
    return None


def _get_local_tag(*, dataset_id: str, dataset_dir: Path) -> str | None:
    """Get the local dataset revision."""
    local_json_path = dataset_dir / "dataset_description.json"
    if not local_json_path.exists():
        return None

    try:
        local_json_file_content = local_json_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # Damaged beyond recognition; treat the revision as unknown so the
        # download can replace the file rather than aborting on it.
        return None
    if not local_json_file_content:
        return None

    try:
        local_json = json.loads(local_json_file_content)
    except json.JSONDecodeError:
        # As above: a truncated or corrupt description should be re-downloaded,
        # not raised as a bare decode error the user cannot act on.
        return None
    if not isinstance(local_json, dict):
        return None

    if "DatasetDOI" not in local_json:
        raise RuntimeError(
            'Local "dataset_description.json" does not contain '
            '"DatasetDOI" field. Are you sure this is the '
            "correct directory?"
        )

    local_doi = local_json["DatasetDOI"]
    assert isinstance(local_doi, str)
    if local_doi.startswith("doi:"):
        # Remove the "protocol" prefix
        local_doi = local_doi[4:]

    openneuro_doi = _OPENNEURO_DOI_RE.match(local_doi)
    # NEMAR rewrites `DatasetDOI` to point at its own mirror, so a directory
    # previously filled from NEMAR carries a NEMAR DOI even though the bytes
    # are OpenNeuro's. Recognise both, and compare the dataset *number* so that
    # a directory populated from one source can be topped up from the other.
    nemar_doi = _NEMAR_DOI_RE.match(local_doi)
    match = openneuro_doi or nemar_doi
    if match is None or match["number"] != dataset_id.removeprefix("ds"):
        raise RuntimeError(
            f"The existing dataset in the target directory "
            f"appears to be different from the one you "
            f'requested to download. "DatasetDOI" field in '
            f'local "dataset_description.json": '
            f"{local_json['DatasetDOI']}. "
            f"Requested dataset: {dataset_id}"
        )

    if openneuro_doi is None:
        # NEMAR's own DOI carries its own version numbering, which says nothing
        # about the OpenNeuro revision. It does record the revision it mirrored
        # under "SourceDatasets", though, so prefer that over giving up.
        return _source_dataset_tag(local_json)
    return openneuro_doi["version"]


def _print_download_failures(failures: list[tuple[str, _DownloadError]]) -> None:
    """Print a summary of per-file download failures and raise RuntimeError."""
    n = len(failures)
    noun = "file" if n == 1 else "files"
    msg_fail = (
        f"❌ Failed to download {n} {noun}"
        if unicode_ok
        else f"Failed to download {n} {noun}"
    )
    arrow = "→" if unicode_ok else "->"
    lines = [f"\n{msg_fail}:\n"]
    for remote_path, exc in failures:
        lines.append(f"  {remote_path}")
        lines.append(f"    {arrow} {exc.reason}")
        if exc.url:
            lines.append(f"    {arrow} {exc.url}")
    # The debug hint is dataset-level — print once.
    hint = next((exc.hint for _, exc in failures if exc.hint), None)
    if hint:
        lines.append("")
        lines.append(hint)
    lines.append("")
    lines.append(
        "Re-run this command to retry; already-downloaded files will be skipped."
    )
    cprint("\n".join(lines), level=logging.WARNING)
    raise RuntimeError(
        f"Failed to download {n} {noun}. "
        "Re-run this command to retry; already-downloaded files will be skipped."
    )


def _format_size(num_bytes: int) -> str:
    """Return a human-readable size like `0 B`, `12.3 kB`, or `1.2 GB`."""
    size = float(num_bytes)
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if abs(size) < 1024 or unit == "TB":
            break
        size /= 1024
    return f"{num_bytes} {unit}" if unit == "B" else f"{size:.1f} {unit}"


def _run_coroutine_blocking(coroutine: Coroutine[Any, Any, _T]) -> _T:
    """Block until `coroutine` finishes, then return its result.

    When no event loop is running (the usual CLI/script case), we simply own one
    via `asyncio.run`. When a loop is *already* running on this thread — most
    commonly inside a Jupyter notebook — we cannot block it, and `asyncio.run`
    would raise `RuntimeError`. In that case we drive our own event loop in a
    worker thread and join it, so `download` stays synchronous: the files are on
    disk when it returns, the download stats are populated, and any error
    propagates to the caller instead of being swallowed by a fire-and-forget
    task (gh-329).
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # No loop is running, so it is safe to create and drive one here.
        return asyncio.run(coroutine)

    # A loop is already running on this thread; run ours in a separate thread
    # so we can block on it without touching the caller's loop.
    error: dict[str, BaseException] = {}
    result: dict[str, _T] = {}

    def _worker() -> None:
        try:
            result["value"] = asyncio.run(coroutine)
        except BaseException as exc:  # re-raised on the calling thread below
            error["exc"] = exc

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join()
    if "exc" in error:
        # `raise exc` preserves `exc.__traceback__`, so the caller still sees the
        # original worker-thread stack down to the real failure site.
        raise error["exc"]
    return result["value"]


_ESSENTIAL_FILES = {
    "dataset_description.json",
    "participants.tsv",
    "participants.json",
    "samples.tsv",
    "samples.json",
    "README",
    "README.md",
    "README.rst",
    "README.txt",
    "LICENSE",
    "LICENSE.md",
    "LICENSE.rst",
    "LICENSE.txt",
    "CITATION.cff",
    "CHANGES",
    ".bidsignore",
}


def _summary_files(*, selected: set[str], available: set[str]) -> set[str]:
    """Find scans and sessions tables and their dictionaries for a BIDS subset."""
    # Only raw, top-level subject directories count, not e.g. derivatives/sub-01.
    tables = set()
    for path in selected:
        subject, sep, rest = path.partition("/")
        if not sep or not subject.startswith("sub-"):
            continue
        tables.add(f"{subject}/{subject}_sessions.tsv")
        session, sep, _ = rest.partition("/")
        if sep and session.startswith("ses-"):
            tables.add(f"{subject}/{session}/{subject}_{session}_scans.tsv")
        else:
            tables.add(f"{subject}/{subject}_scans.tsv")

    # A column dictionary can be shared across sessions or the entire dataset.
    # Don't fetch one if the corresponding table doesn't exist.
    summaries = tables & available
    dictionaries = set()
    for table in summaries:
        dictionaries.add(table.removesuffix(".tsv") + ".json")
        if table.endswith("_sessions.tsv"):
            dictionaries.add("sessions.json")
        else:
            parts = table.split("/")
            subject = parts[0]
            dictionaries.add(f"{subject}/{subject}_scans.json")
            dictionaries.add("scans.json")
            if len(parts) == 3:  # sub-<label>/ses-<label>/..._scans.tsv
                dictionaries.add(f"{parts[1]}_scans.json")
    return summaries | (dictionaries & available)


def download(
    *,
    dataset: str,
    tag: str | None = None,
    target_dir: Path | str | None = None,
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    verify_hash: bool | Literal["auto", "nemar"] = "auto",
    verify_size: bool = True,
    max_retries: int = 5,
    max_concurrent_downloads: int = 5,
    metadata_timeout: float = 15.0,
    source: Source | None = None,
) -> None:
    """Download datasets from OpenNeuro.

    Parameters
    ----------
    dataset
        The dataset to retrieve, for example `ds000248`.
    tag
        The tag (revision) of the dataset to retrieve. This always refers to an
        **OpenNeuro** revision, including when `source="nemar"`: NEMAR numbers
        its mirrors independently, so its own version numbers are never
        accepted here.

        > **Note:** NEMAR mirrors only a single snapshot per dataset, so
        > requesting any revision other than the one it currently holds will
        > fail. Use `source="openneuro"` to fetch an older revision.
    target_dir
        The directory in which to store the downloaded data. If `None`,
        create a subdirectory with the dataset name in the current working
        directory.
    include
        Files and directories to download in addition to the essential metadata
        listed under `exclude`. Uses glob-style matching: `*` matches any characters
        except `/`, `**` matches across directory boundaries, and `?`
        matches a single non-`/` character. Patterns without a `/` also
        match as directory prefixes (e.g., `'sub-01'` includes all files
        under `sub-01/`, and `'sub-0*'` includes all files under every
        matching directory). Use a leading `/` to restrict to the dataset
        root (e.g., `'/*.json'`). As an example, if you would like to
        download only subject '1' and run '01' files, you can do so via:
        `'sub-1/**/*run-01*'`.

        > **Note:** Consistent with `.gitignore` semantics, `*` and `**` do
        > **not** match dot-prefixed (hidden) filenames. To include such files,
        > use an explicit pattern like `'**/.*'`. The BIDS specification reserves
        > dotfiles for system use, so they are rarely needed.
    exclude
        Files and directories to exclude from downloading.
        Uses the same glob-style matching as `include`.

        > **Note:** Filters never remove essential dataset metadata:
        > `dataset_description.json`, participant and sample tables and their
        > JSON dictionaries, `README` and `LICENSE` (including `.md`, `.rst` and
        > `.txt` variants), `CITATION.cff`, `CHANGES` and `.bidsignore`.
        > Files selected under `sub-*/` also bring along the corresponding
        > `*_sessions.tsv` and `*_scans.tsv` tables and their JSON dictionaries,
        > even if explicitly excluded. Recording-specific sidecars still
        > follow the filters.
    verify_hash
        Whether to calculate and verify a hash of each downloaded file.

        OpenNeuro downloads use snapshot checksums (git-annex MD5 or SHA-256,
        or Git blob SHA-1), including for multipart uploads. If no usable
        checksum is available, a single-part S3 MD5 `ETag` is the fallback.
        Without either, only the optional size check remains.

        - `"auto"` (default) consults NEMAR only when a selected file of at
          least 1 GiB lacks a usable snapshot checksum. Its manifest fills
          gaps without replacing snapshot checksums.
        - `True` uses only the selected source.
        - `"nemar"` always consults NEMAR for OpenNeuro downloads. Use its
          checksum instead of the snapshot checksum wherever available.
        - `False` disables hash checking.

        NEMAR checksums apply only to matching paths at the same revision,
        excluding the rewritten `dataset_description.json`. If unavailable,
        verification continues as for `True`. A hash mismatch never switches
        checksum sources. Direct NEMAR downloads use their own manifest
        for all modes except `False`.
    verify_size
        Whether to check if the downloaded file size matches what the server
        announced.
    max_retries
        How many times to retry a request that failed transiently (timeouts,
        connection errors, server errors, rate limiting) before giving up.
    max_concurrent_downloads
        The maximum number of downloads to run in parallel.
    metadata_timeout
        Timeout in seconds for metadata queries.
    source
        Where to fetch the data from.

        - `"openneuro"` (the default) uses OpenNeuro itself, and is the only
          source that can serve restricted datasets, arbitrary revisions, and
          non-MEEG modalities.
        - `"nemar"` uses the NEMAR mirror at UC San Diego
          (<https://nemar.org>), which carries the EEG, MEG, and iEEG datasets
          published on OpenNeuro. Some dataset metadata differs.
          NEMAR publishes per-file checksums that are verified during the
          download.

        If `None`, the `OPENNEURO_SOURCE` environment variable is consulted,
        falling back to `"openneuro"`.

    """
    if max_retries < 0:
        raise ValueError("max_retries must be at least 0.")
    if max_concurrent_downloads < 1:
        raise ValueError("max_concurrent_downloads must be at least 1.")
    source = get_source(source)

    msg_problems = "problems 🤯" if unicode_ok else "problems"
    msg_bugs = "bugs 🪲" if unicode_ok else "bugs"
    msg_hello = "👋 Hello!" if unicode_ok else "Hello!"
    msg_great_to_see_you = "Great to see you!"
    if unicode_ok:
        msg_great_to_see_you += " 🤗"
    msg_please = "👉 Please" if unicode_ok else "   Please"

    msg = (
        f"\n{msg_hello} This is openneuro-py {__version__}. "
        f"{msg_great_to_see_you}\n\n"
        f"   {msg_please} report {msg_problems} and {msg_bugs} at\n"
        f"      https://github.com/openneuro-py/openneuro-py/issues\n"
    )
    cprint(msg, cli_only=True)
    where = f"{dataset} from NEMAR" if source == "nemar" else dataset
    cprint(_unicode(f"Preparing to download {where}", emoji="🌍"))

    if target_dir is None:
        target_dir = Path(dataset)
    else:
        target_dir = Path(target_dir)
    target_dir = target_dir.expanduser().resolve()

    include = [include] if isinstance(include, str) else include
    include = [] if include is None else list(include)

    exclude = [exclude] if isinstance(exclude, str) else exclude
    exclude = [] if exclude is None else list(exclude)

    retry_backoff = 0.5  # seconds
    metadata = _get_download_metadata(
        dataset_id=dataset,
        tag=tag,
        source=source,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        metadata_timeout=metadata_timeout,
    )
    del tag
    tag = metadata.id.replace(f"{dataset}:", "")
    if target_dir.exists():
        # Once we find the first child, we know the directory is not empty, so we can
        # stop iterating immediately.
        target_dir_empty = next(target_dir.iterdir(), None) is None

        if not target_dir_empty:
            local_tag = _get_local_tag(dataset_id=dataset, dataset_dir=target_dir)

            if local_tag is None and source == "nemar":
                # Expected, not a warning sign: NEMAR rewrites `DatasetDOI` to
                # its own identifier, which carries no OpenNeuro revision. The
                # per-file checksums still catch any stale or corrupt file.
                cprint(
                    "The existing files carry NEMAR's identifier rather than "
                    "an OpenNeuro revision, so the local revision cannot be "
                    "determined. Each file is verified individually regardless."
                )
            elif local_tag is None:
                cprint(
                    "Cannot determine local revision of the dataset, "
                    "and the target directory is not empty. If the "
                    "download fails, you may want to try again with a "
                    "fresh (empty) target directory."
                )
            elif local_tag != tag:
                raise FileExistsError(
                    f"You requested to download revision {tag}, but "
                    f"revision {local_tag} exists locally in the designated "
                    f"target directory. Please either remove this dataset or "
                    f"specify a different target directory, and try again."
                )

    all_files = metadata.files
    del metadata

    filenames = [f.filename for f in all_files]

    if include:
        included = _glob.glob_filter(filenames, include)
        included_set = {f for matches in included.values() for f in matches}
    else:
        included_set = {f for f in filenames if not _glob.is_dotfile(f)}

    if exclude:
        excluded = _glob.glob_filter(filenames, exclude)
        excluded_set = {f for matches in excluded.values() for f in matches}
    else:
        excluded_set = set()

    keep = included_set - excluded_set
    if include or exclude:
        keep |= _summary_files(selected=keep, available=set(filenames))
    keep |= _ESSENTIAL_FILES
    files: list[DatasetFile] = [f for f in all_files if f.filename in keep]

    if include:
        for pattern, matches in included.items():
            if not matches:
                has_glob = any(c in pattern for c in "*?[")
                maybe = [] if has_glob else get_close_matches(pattern, filenames)
                if maybe:
                    extra = (
                        "Perhaps you mean one of these paths:\n- "
                        + "\n- ".join(maybe)
                        + "\n"
                    )
                else:
                    extra = "There were no similar filenames found in the metadata. "
                raise RuntimeError(
                    f"Could not find path in the dataset:\n- {pattern}\n{extra}"
                    "Please check your includes."
                )

    # Only an explicit request gives NEMAR priority over snapshot checksums.
    if source == "openneuro" and (
        verify_hash == "nemar"
        or (
            verify_hash == "auto"
            and any(
                (f.size or 0) >= _MULTIPART_THRESHOLD and f.checksum is None
                for f in files
            )
        )
    ):
        files = _apply_nemar_checksums(
            files,
            prefer_nemar=verify_hash == "nemar",
            dataset_id=dataset,
            tag=tag,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            metadata_timeout=metadata_timeout,
        )

    msg = (
        f"Checking {len(files)} files, downloading as needed "
        f"({max_concurrent_downloads} concurrent downloads)."
    )
    cprint(_unicode(msg, emoji="📥", end=""))
    if not console.is_jupyter:
        cprint("")  # Blank line before the progress bars (terminal only)

    query_str = snapshot_query_template.safe_substitute(
        tag=tag or "null",
        dataset_id=dataset,
    )
    stats = _DownloadStats()
    coroutine = _download_files(
        target_dir=target_dir,
        files=files,
        # "nemar" has done its work above, by attaching checksums to the files;
        # from here on it simply means "verify".
        verify_hash=bool(verify_hash),
        verify_size=verify_size,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        max_concurrent_downloads=max_concurrent_downloads,
        query_str=query_str,
        stats=stats,
        dataset_id=dataset,
        debug_hint=_make_nemar_debug_hint(dataset) if source == "nemar" else None,
    )

    # Block until the download actually finishes, even when a loop is already
    # running (e.g. in Jupyter), so failures surface and the summary below
    # reports the real stats rather than an empty tally (gh-329).
    failures = _run_coroutine_blocking(coroutine)

    if failures:
        _print_download_failures(failures)

    n_files = stats.n_files
    plural = "file" if n_files == 1 else "files"
    summary = (
        f"Finished downloading {dataset} "
        f"(downloaded {n_files} {plural} and {_format_size(stats.n_bytes)}).\n"
    )
    cprint(_unicode(summary, emoji="✅", end=""))
    cprint(_unicode("Please enjoy your brains.\n", emoji="🧠", end=""), cli_only=True)
