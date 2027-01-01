"""Openneuro download module.

The flow is roughly:

download
  _metadata.get_snapshot
  _get_local_tag
  _planning.select_files
    _glob.glob_filter
    _summary_files
  _apply_nemar_checksums        (if needed)
  _download_files
    _download_file
      _attempt_download
        _retrieve_and_write_to_disk
"""

import asyncio
import contextlib
import dataclasses
import errno
import json
import logging
import math
import re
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
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit

import aiofiles
import niquests
from niquests.cookies import RequestsCookieJar
from rich import filesize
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

from openneuro import __version__, _metadata, _nemar, _planning, _verification
from openneuro._config import Source, get_source, init_config
from openneuro._console import _probe_unicode as _probe_unicode
from openneuro._console import _unicode, _write_retry, console, cprint
from openneuro._console import unicode_ok as unicode_ok
from openneuro._errors import UserError
from openneuro._http import (
    OPENNEURO_URL_PREFIX,
    RetryReason,
    allowed_retry_codes,
    allowed_retry_exceptions,
    auth_cookies,
    failed_after,
    retry_reason_for_exception,
    retry_reason_for_status,
)
from openneuro._http import user_agent_header as user_agent_header
from openneuro._models import Checksum, ChecksumAlgorithm, DatasetFile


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
    # Bytes written by this run that are still part of the file.
    retained_bytes: int = 0
    # Keep full replacements on the same filesystem for an atomic rename.
    replacement_dir: tempfile.TemporaryDirectory[str] | None = None

    def download_path(self, outfile: Path) -> Path:
        """Resume a pending replacement rather than the original file."""
        if self.replacement_dir is not None:
            return Path(self.replacement_dir.name) / outfile.name
        return outfile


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
    """Terminal per-file failure with a reason, optional host and dataset hint."""

    def __init__(self, reason: str, hint: str, url: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.hint = hint
        # Direct URLs can be presigned. Never fall back to the raw URL, even
        # when the failure was caused by a malformed address.
        self.host = None
        with contextlib.suppress(ValueError):
            parts = urlsplit(url)
            # Port validation is lazy. A slash in userinfo can otherwise
            # leave a username masquerading as the host in "user:pass".
            _ = parts.port
            self.host = parts.hostname


def _unexpected_failure_reason(exc: BaseException) -> str:
    """Keep useful structured details without echoing arbitrary request text."""
    name = type(exc).__name__
    if isinstance(exc, KeyError) and len(exc.args) == 1:
        key = exc.args[0]
        if isinstance(key, str) and key.isidentifier():
            return f"{name}: {key!r}"
    if isinstance(exc, niquests.HTTPError) and exc.response is not None:
        return f"{name}: HTTP {exc.response.status_code}"
    if isinstance(exc, OSError) and isinstance(exc.errno, int):
        return f"{name}: {errno.errorcode.get(exc.errno, exc.errno)}"
    return name


@dataclasses.dataclass(frozen=True)
class _FileInfo:
    """Per-file metadata collected in `_download_files` before task creation."""

    url: str
    size: int | None
    outfile: Path
    remote_path: str
    checksum: str | None = None
    checksum_algorithm: ChecksumAlgorithm | None = None


@dataclasses.dataclass
class _DownloadStats:
    """Running tallies of what was actually fetched over the network.

    Files that already exist locally with a matching size (and hash) are
    skipped, so these counts reflect only the data that was really downloaded.
    """

    n_files: int = 0
    n_bytes: int = 0


@dataclasses.dataclass(frozen=True)
class _DownloadContext:
    """Resources and settings shared by all files in one download."""

    client: niquests.AsyncSession
    semaphore: asyncio.Semaphore
    verification_semaphore: asyncio.Semaphore
    cooldown: _HostCooldown
    progress: Progress
    overall_task: TaskID
    verify_hash: bool
    verify_size: bool
    max_retries: int
    retry_backoff: float
    stats: _DownloadStats
    debug_hint: str


_MAX_CONCURRENT_FILE_VERIFICATIONS = 4


# `DatasetDOI` as written by OpenNeuro, e.g. "10.18112/openneuro.ds000117.v1.1.0",
# and as rewritten by NEMAR, e.g. "10.82901/nemar.on000117" (optionally carrying
# NEMAR's own ".v1.0.0" suffix, which is deliberately not captured: it is NEMAR's
# numbering, not an OpenNeuro revision).
_OPENNEURO_DOI_RE = re.compile(
    r"^10\.18112/openneuro\.ds(?P<number>\d+)\.v(?P<version>.+)$"
)
_NEMAR_DOI_RE = re.compile(r"^10\.82901/nemar\.on(?P<number>\d+)(?:\.v.+)?$")

#: Minimum size for triggering an automatic NEMAR lookup when a file
#: lacks a usable snapshot checksum.
#:
#: 1 GiB matches OpenNeuro's observed part size: across ds000117, ds000246,
#: ds002578, ds004317, and ds005398, the largest single-part file was 929.6 MB
#: and the smallest multipart one 1175.0 MB, with part counts (`-3` at ~2.7 GB,
#: `-4` at ~3.2 GB) consistent throughout.
_MULTIPART_THRESHOLD = 1024**3


async def _download_file(*, info: _FileInfo, context: _DownloadContext) -> None:
    """Download an individual file, retrying on transient errors."""
    # Use the same checksum on every attempt.
    expected_checksum = None
    if context.verify_hash:
        expected_checksum = _verification.usable_checksum(
            info.checksum, info.checksum_algorithm, size=info.size
        )
    retry_backoff = context.retry_backoff
    resume = _ResumeState()
    try:
        for attempt in range(context.max_retries + 1):
            try:
                num_bytes = await _attempt_download(
                    info=info,
                    context=context,
                    expected_checksum=expected_checksum,
                    retry_backoff=retry_backoff,
                    is_retry=attempt > 0,
                    resume=resume,
                )
                if resume.replacement_dir is not None:
                    resume.download_path(info.outfile).replace(info.outfile)
                    resume.retained_bytes = 0
                if num_bytes is not None:
                    context.stats.n_files += 1
                    context.stats.n_bytes += num_bytes
                if context.verify_hash and expected_checksum is None:
                    if num_bytes is None:
                        detail = "Skipped existing file based on size alone."
                    elif context.verify_size and info.size is not None:
                        detail = "Only the file size was verified."
                    else:
                        detail = "Neither the file size nor the contents were verified."
                    cprint(
                        f"No usable checksum for {info.remote_path}. {detail}",
                        level=logging.WARNING,
                    )
                return
            except _RetryableError as err:
                retry_reason = err.retry_reason
                delay = retry_reason.delay(retry_backoff)
                if attempt < context.max_retries:
                    _write_retry(
                        what=f"downloading {info.remote_path}",
                        reason=retry_reason.reason,
                        retry=context.max_retries - attempt,
                        backoff=delay,
                    )
                    await asyncio.sleep(delay)
                    retry_backoff *= 2
                else:
                    raise _DownloadError(
                        reason=retry_reason.reason + failed_after(context.max_retries),
                        hint=context.debug_hint,
                        url=info.url,
                    ) from (err.__cause__ or err)
    except _DownloadError as exc:
        # Report as soon as it is terminal: the end-of-run summary can be
        # hours away on a large dataset.
        cprint(
            _unicode(
                f"Failed to download {info.remote_path}: {exc.reason}",
                emoji="❌",
                end="",
            ),
            level=logging.WARNING,
        )
        raise
    finally:
        if resume.replacement_dir is not None:
            # A failed replacement leaves no resumable bytes on disk.
            if resume.retained_bytes:
                context.progress.update(
                    context.overall_task, advance=-resume.retained_bytes
                )
            resume.replacement_dir.cleanup()


async def _attempt_download(
    *,
    info: _FileInfo,
    context: _DownloadContext,
    expected_checksum: Checksum | None,
    retry_backoff: float,
    is_retry: bool,
    resume: _ResumeState,
) -> int | None:
    """Return bytes downloaded across attempts, or None for a local skip."""
    outfile = resume.download_path(info.outfile)
    exists = outfile.exists()
    local_file_size = outfile.stat().st_size if exists else 0
    complete = exists and local_file_size == info.size
    partial = info.size is not None and 0 < local_file_size < info.size
    if partial and not is_retry:
        context.progress.update(context.overall_task, advance=local_file_size)

    # The OpenNeuro servers are sometimes very slow to respond, so use a
    # gigantic timeout for those. niquests applies the timeout to connecting
    # and reading only; tasks may legitimately wait a long time for a
    # connection from the shared session's pool.
    if info.url.startswith((OPENNEURO_URL_PREFIX, _nemar.NEMAR_DATA_URL)):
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
            context.cooldown.extend(
                response.url or info.url,
                retry_backoff if reason.retry_after is None else reason.retry_after,
            )
        return _RetryableError(retry_reason=reason)

    async def get(headers: dict[str, str]) -> niquests.AsyncResponse:
        # Since niquests 3.18.8, pre_request also runs on automatic redirects.
        response = await context.client.get(
            info.url,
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

    request_headers: dict[str, str] = user_agent_header.copy()
    request_headers["Accept-Encoding"] = ""  # Disable compression

    mode: Literal["ab", "wb"] = "wb"
    if complete:
        mismatch = False
        if expected_checksum is not None:
            remote_file_hash, checksum_algorithm = expected_checksum
            async with context.verification_semaphore:
                hash_ = await _verification.hash_local_file_async(
                    outfile, checksum_algorithm, size=info.size
                )
            mismatch = hash_.hexdigest() != remote_file_hash

        if mismatch:
            desc = f"Re-downloading {outfile.name}: file hash mismatch."
        else:
            if resume.retained_bytes:
                # A previous GET wrote the entire file before a network error.
                return resume.retained_bytes
            context.progress.update(context.overall_task, advance=local_file_size)
            return None
    elif partial:
        desc = f"Resuming {outfile.name}"
        if not resume.require_full_get:
            request_headers["Range"] = f"bytes={local_file_size}-"
    elif exists and info.size is not None and local_file_size > info.size:
        # Local file is larger than remote – overwrite.
        desc = f"Re-downloading {outfile.name}: file size mismatch."
    elif exists and info.size is None:
        # Remote size unknown – re-download to be safe.
        desc = f"Re-downloading {outfile.name}: remote file size unknown."
    else:
        # File doesn't exist locally, download entirely.
        desc = outfile.name

    if exists and not partial and resume.retained_bytes:
        # Only discard bytes written and counted by this run.
        context.progress.update(context.overall_task, advance=-local_file_size)
        outfile.unlink()
        resume.retained_bytes = 0
        local_file_size = 0

    # Download under the network limit, separate from local verification.
    try:
        async with context.cooldown.slot(info.url, context.semaphore) as before_request:
            response = await get(request_headers)
            if "Range" in request_headers:
                assert info.size is not None
                if _range_rejected(response, offset=local_file_size, size=info.size):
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
                        hint=context.debug_hint,
                        url=info.url,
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
                            f"Invalid Content-Range when resuming {info.remote_path} "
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
                    remote_path=info.remote_path,
                    mode=mode,
                    resume=resume,
                    desc=desc,
                    local_file_size=local_file_size,
                    remote_file_size=info.size,
                    expected_checksum=expected_checksum,
                    verify_size=context.verify_size,
                    progress=context.progress,
                    overall_task=context.overall_task,
                )
            finally:
                await response.close()
    except allowed_retry_exceptions as exc:
        raise _RetryableError(retry_reason=retry_reason_for_exception(exc)) from exc


_JSON_ERROR_LIMIT = 200
_JSON_ERROR_REASONS = {
    "busy": "Server busy",
    "server busy": "Server busy",
    "permission denied": "Permission denied",
    "access denied": "Access denied",
    "not found": "Not found",
}


def _check_json_error(data: bytes, remote_path: str) -> None:
    """Reject OpenNeuro's small JSON error responses."""
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return
    if isinstance(payload, dict) and list(payload) == ["error"]:
        # Even an unsigned URL may redirect to a signed one. Report only
        # known categories, never the server's original text.
        reason = f"Error downloading {remote_path}: got JSON error response"
        error = payload["error"]
        if isinstance(error, str):
            category = _JSON_ERROR_REASONS.get(error.strip().casefold())
            if category:
                reason += f": {category}"
        raise _JSONErrorResponse(reason)


async def _read_restart_prefix(
    chunks: AsyncIterator[bytes], *, remote_path: str
) -> tuple[bytes, Exception | None]:
    """Buffer a possible JSON error along with any subsequent stream failure."""
    pending = b""
    try:
        async for chunk in chunks:
            pending += chunk
            if len(pending) >= _JSON_ERROR_LIMIT:
                break
    except allowed_retry_exceptions as exc:
        return pending, exc
    if not pending:
        raise _RetryableError(f"Empty response when restarting {remote_path}")
    return pending, None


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
    expected_checksum: Checksum | None,
    verify_size: bool,
    progress: Progress,
    overall_task: TaskID,
) -> int:
    """Return bytes retained from this and earlier attempts of the same run."""
    restarting = mode == "wb" and local_file_size > 0
    chunks = aiter(await response.iter_content())
    hash = None
    if expected_checksum is not None:
        remote_file_hash, hash_algorithm = expected_checksum
        if mode == "ab":
            hash = await _verification.hash_local_file_async(
                outfile, hash_algorithm, size=remote_file_size
            )
        else:
            hash = _verification.make_hasher(hash_algorithm, size=remote_file_size)

    def needs_json_check(size: int) -> bool:
        # A verified file can itself look like an error, e.g. {"error": 0.1}.
        if not verify_size or size >= _JSON_ERROR_LIMIT:
            return False
        return (
            hash is None
            or (remote_file_size is not None and size != remote_file_size)
            or hash.hexdigest() != remote_file_hash
        )

    def hash_mismatch() -> _RetryableError | None:
        if hash is None or (got := hash.hexdigest()) == remote_file_hash:
            return None
        return _RetryableError(
            f"Hash mismatch for {remote_path}: expected {remote_file_hash}, got {got}"
        )

    prefix = b""
    if restarting:
        prefix, restart_error = await _read_restart_prefix(
            chunks, remote_path=remote_path
        )
        if hash is not None:
            hash.update(prefix)
        if needs_json_check(len(prefix)):
            _check_json_error(prefix, remote_path)
        if restart_error is not None:
            raise restart_error
        if len(prefix) < _JSON_ERROR_LIMIT:
            # We reached EOF. Validate the entire replacement before truncating
            # the partial file; larger responses continue streaming as usual.
            if verify_size and len(prefix) != remote_file_size:
                raise _RetryableError(
                    f"Size mismatch for {remote_path}: expected {remote_file_size} "
                    f"bytes, but downloaded {len(prefix)} bytes"
                )
            if error := hash_mismatch():
                raise error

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
        if not restarting and needs_json_check(local_file_size):
            try:
                _check_json_error(outfile.read_bytes(), remote_path)
            except OSError:
                pass
            except _JSONErrorResponse:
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

    if error := hash_mismatch():
        # Discard rejected bytes even on the last attempt. Otherwise a
        # later run without a checksum could accept them by size alone.
        discard_response()
        raise error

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


def _make_progress(*, enabled: bool) -> Progress:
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
        disable=not enabled,
    )


def _invalid_path_reason(filename: str) -> str | None:
    """Check a dataset-relative path on all platforms without touching disk."""
    if not filename:
        return "it is empty"
    windows, posix = PureWindowsPath(filename), PurePosixPath(filename)
    # Anchors also catch drive-relative and rooted Windows paths.
    if windows.anchor or posix.anchor:
        return "it is absolute"
    if ".." in (*windows.parts, *posix.parts):
        return 'it contains a ".." component'
    return None


def _validated_outfile(filename: str, *, target_dir: Path, dataset_id: str) -> Path:
    """Join a remote-supplied dataset path onto `target_dir`, refusing escapes.

    `filename` comes from remote metadata (NEMAR's manifest, or OpenNeuro's
    GraphQL API), so an absolute path, a Windows drive or UNC prefix, or a
    `..` component would let that metadata overwrite files anywhere on disk.
    The Windows rules are applied on every OS so a manifest is accepted or
    rejected identically everywhere.
    """

    def _reject(why: str) -> RuntimeError:
        return UserError(
            f"The file list for {dataset_id} contains the unusable path "
            f"{filename!r} ({why}), which would be written outside the "
            f"download directory {target_dir}. Please open an issue at "
            "https://github.com/openneuro-py/openneuro-py/issues"
        )

    if reason := _invalid_path_reason(filename):
        raise _reject(reason)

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
    stats: _DownloadStats,
    dataset_id: str,
    debug_hint: str,
    cookies: RequestsCookieJar | None = None,
    show_progress: bool = True,
) -> list[tuple[str, _DownloadError]]:
    """Download files concurrently, returning a list of per-file failures."""
    # Semaphore (counter) to limit maximum number of concurrent download
    # coroutines.
    semaphore = asyncio.Semaphore(max_concurrent_downloads)
    verification_semaphore = asyncio.Semaphore(_MAX_CONCURRENT_FILE_VERIFICATIONS)
    cooldown = _HostCooldown()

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

    total_bytes = _total_size(file_infos)
    # Cache both the redirecting origin and its destination even when
    # downloading one file at a time. pool_maxsize applies per origin.
    async with niquests.AsyncSession(
        pool_connections=max(2, max_concurrent_downloads),
        pool_maxsize=max_concurrent_downloads,
        # Race IPv6/IPv4 connections (RFC 8305) so a broken stack (e.g.,
        # non-working IPv6) does not stall or fail downloads.
        happy_eyeballs=True,
    ) as client:
        # Restricted datasets need the API token on the file requests too, not
        # just on the GraphQL query that hands out the URLs (gh-367).
        # The jar is domain-scoped, so pre-signed S3 URLs never see the token.
        if cookies:
            client.cookies.update(cookies)
        with _make_progress(enabled=show_progress) as progress:
            overall_task = progress.add_task("Overall", total=total_bytes)
            context = _DownloadContext(
                client=client,
                semaphore=semaphore,
                verification_semaphore=verification_semaphore,
                cooldown=cooldown,
                progress=progress,
                overall_task=overall_task,
                verify_hash=verify_hash,
                verify_size=verify_size,
                max_retries=max_retries,
                retry_backoff=retry_backoff,
                stats=stats,
                debug_hint=debug_hint,
            )
            download_tasks = [
                _download_file(info=fi, context=context) for fi in file_infos
            ]
            # rich disables its background auto-refresh thread in Jupyter, so
            # drive refreshes ourselves on the download's event loop; otherwise
            # the bars would render once and then appear frozen (gh-323).
            refresher = (
                asyncio.ensure_future(_refresh_progress(progress))
                if show_progress and console.is_jupyter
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
    for info, result in zip(file_infos, results):
        if isinstance(result, _DownloadError):
            failures.append((info.remote_path, result))
        elif isinstance(result, asyncio.CancelledError):
            raise result
        elif isinstance(result, BaseException):
            error = _DownloadError(
                reason=_unexpected_failure_reason(result), hint="", url=info.url
            )
            failures.append((info.remote_path, error))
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
        raise UserError(
            'Local "dataset_description.json" does not contain '
            '"DatasetDOI". Check the target directory.'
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
        message = (
            f"The existing dataset in the target directory appears to be different "
            f"from {dataset_id}."
        )
        raise UserError(
            f"{message} Local DatasetDOI: {local_doi}",
            cli_message=f"{message} Choose a different target directory.",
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
        if exc.host:
            lines.append(f"    {arrow} Host: {exc.host}")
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
    cprint(
        "If the problem persists, please report it at\n"
        "https://github.com/openneuro-py/openneuro-py/issues",
        cli_only=True,
    )
    raise UserError(
        f"Failed to download {n} {noun}. "
        "Re-run this command to retry; already-downloaded files will be skipped.",
        cli_message="",
    )


def _total_size(files: Iterable[DatasetFile | _FileInfo]) -> int | None:
    """Return the total only if every file has a known size."""
    total = 0
    for file in files:
        if file.size is None:
            return None
        total += file.size
    return total


def _file_count(count: int) -> str:
    return f"{count} file" if count == 1 else f"{count} files"


def _format_size(num_bytes: int) -> str:
    """Use Rich's decimal units, keeping the compact B suffix for bytes."""
    return f"{num_bytes} B" if num_bytes < 1000 else filesize.decimal(num_bytes)


def _download_summary(*, selected: int, stats: _DownloadStats) -> str:
    """Summarize a successful download, including files skipped locally."""
    if not selected:
        return "No files selected."
    if not stats.n_files:
        if selected == 1:
            return "The file is already present."
        return f"All {selected} files are already present."

    size = _format_size(stats.n_bytes)
    summary = f"Downloaded {_file_count(stats.n_files)} ({size})."
    already_present = selected - stats.n_files
    if already_present:
        summary += f" {_file_count(already_present)} already present."
    return summary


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


def _is_valid_metadata_timeout(timeout: float) -> bool:
    return timeout > 0 and math.isfinite(timeout)


def _validate_metadata_options(
    *, max_retries: int, metadata_timeout: float, source: Source | None
) -> Source:
    if max_retries < 0:
        raise ValueError("max_retries must be at least 0.")
    if not _is_valid_metadata_timeout(metadata_timeout):
        raise ValueError("metadata_timeout must be positive and finite.")
    return get_source(source)


def list_files(
    *,
    dataset: str,
    tag: str | None = None,
    max_retries: int = 5,
    metadata_timeout: float = 15.0,
    source: Source | None = None,
) -> list[str]:
    """List all files in a dataset snapshot without downloading their contents.

    Parameters
    ----------
    dataset
        OpenNeuro dataset ID, for example `ds000246`.
    tag
        OpenNeuro revision to list. If omitted, use the latest snapshot
        available from the selected source. NEMAR only serves the revision
        it currently mirrors.
    max_retries
        Number of retries for transient metadata request failures.
    metadata_timeout
        Timeout in seconds for each metadata request.
    source
        Either `"openneuro"` or `"nemar"`. If omitted, use `OPENNEURO_SOURCE`,
        falling back to `"openneuro"`.

    Returns
    -------
    Dataset-relative file paths in snapshot order, including hidden files
    and files without download URLs. Directory entries are omitted.

    """
    source = _validate_metadata_options(
        max_retries=max_retries, metadata_timeout=metadata_timeout, source=source
    )
    snapshot = _metadata.get_snapshot(
        dataset_id=dataset,
        tag=tag,
        source=source,
        max_retries=max_retries,
        metadata_timeout=metadata_timeout,
    )
    paths = []
    for file in snapshot.files:
        if file.directory:
            continue
        if reason := _invalid_path_reason(file.filename):
            raise UserError(
                f"The file list for {dataset} contains an unusable path ({reason})."
            )
        paths.append(file.filename)
    return paths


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
    progress: bool = True,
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
        checksum is available, the downloader warns and can only verify
        the size when it is known and size checking is enabled.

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
    progress
        Show download progress bars by default. Set to `False` to hide them
        without changing logging, warnings, or the download summary.

    """
    if max_concurrent_downloads < 1:
        raise ValueError("max_concurrent_downloads must be at least 1.")
    source = _validate_metadata_options(
        max_retries=max_retries, metadata_timeout=metadata_timeout, source=source
    )

    greeting = _unicode(
        f"Hello! This is openneuro-py {__version__}.", emoji="👋", end=""
    )
    cprint(f"\n{greeting}\n", cli_only=True)
    provider = "NEMAR" if source == "nemar" else "OpenNeuro"
    cprint(_unicode(f"Fetching metadata for {dataset} from {provider}", emoji="🌍"))

    if target_dir is None:
        target_dir = Path(dataset)
    else:
        target_dir = Path(target_dir)
    target_dir = target_dir.expanduser().resolve()

    retry_backoff = 0.5  # seconds
    # Keep one identity across snapshot queries, retries, and file transfers.
    cookies = auth_cookies() if source == "openneuro" else None
    metadata = _metadata.get_snapshot(
        cookies=cookies,
        dataset_id=dataset,
        tag=tag,
        source=source,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        metadata_timeout=metadata_timeout,
    )
    tag = metadata.id.removeprefix(f"{dataset}:")
    # Without provenance, NEMAR reports its own version instead of an OpenNeuro tag.
    label = "Snapshot" if source == "nemar" else "Revision"
    cprint(_unicode(f"{label}: {tag}", end=""))
    cprint(_unicode(f"Destination: {target_dir}", end=""))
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
                    "determined."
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
                    f"You requested {label.lower()} {tag}, but revision {local_tag} "
                    "exists locally. Choose a different target directory."
                )

    files = _planning.select_files(metadata.files, include=include, exclude=exclude)
    del metadata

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

    total = _total_size(files)
    size = "total size unknown" if total is None else f"{_format_size(total)} total"
    msg = f"Selected {_file_count(len(files))} ({size}). Downloading as needed."
    cprint(_unicode(msg, emoji="📥", end=""))
    if progress and not console.is_jupyter:
        cprint("")  # Blank line before the progress bars (terminal only)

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
        stats=stats,
        dataset_id=dataset,
        cookies=cookies,
        debug_hint=_metadata.debug_hint(dataset_id=dataset, tag=tag, source=source),
        show_progress=progress,
    )

    # Block until the download actually finishes, even when a loop is already
    # running (e.g. in Jupyter), so failures surface and the summary below
    # reports the real stats rather than an empty tally (gh-329).
    failures = _run_coroutine_blocking(coroutine)

    if failures:
        _print_download_failures(failures)

    summary = _download_summary(selected=len(files), stats=stats)
    cprint(_unicode(summary + "\n", emoji="✅", end=""))
    cprint(_unicode("Please enjoy your brains.\n", emoji="🧠", end=""), cli_only=True)
