"""HTTP constants and retry helpers shared by the metadata and download paths.

Metadata requests and file transfers share the same domain-scoped cookies.

niquests verifies TLS certificates against the operating system's native trust
store by default (via wassima), which covers users in enterprise environments
with custom CAs. No explicit SSL context is required, and the same verification
applies across the sync and async sessions used throughout the package.
"""

import contextlib
import dataclasses
import datetime
import email.utils
import math
import time
from collections.abc import Callable, Mapping
from typing import TypeVar

import niquests
from niquests.cookies import RequestsCookieJar

from openneuro import __version__, _config
from openneuro._console import _write_retry, cprint
from openneuro._errors import UserError, UserInputError

_T = TypeVar("_T")

_OPENNEURO_HOST = "openneuro.org"
OPENNEURO_URL_PREFIX = f"https://{_OPENNEURO_HOST}/crn/"
user_agent_header: dict[str, str] = {"user-agent": f"openneuro-py/{__version__}"}

# HTTP server responses that indicate hopefully intermittent errors that
# warrant a retry. 429 means we are being rate limited (gh-312).
allowed_retry_codes = (408, 429, 500, 502, 503, 504, 522, 524)

#: Upper bound (in seconds) on how long a server's `Retry-After` can make us
#: wait before a single retry, so a bogus or huge value cannot stall a run.
MAX_RETRY_AFTER = 120.0

allowed_retry_exceptions = (
    # Connection errors (refused/reset/aborted) and DNS failures
    # ("[Errno -3] Temporary failure in name resolution"). Connect timeouts land
    # here too, since ``ConnectTimeout`` is itself a ``ConnectionError``.
    niquests.ConnectionError,
    # Read timeouts are a ``Timeout``, not a ``ConnectionError``, so list them
    # separately.
    niquests.ReadTimeout,
    # Incomplete chunked reads: "peer closed connection without sending
    # complete message body".
    niquests.exceptions.ChunkedEncodingError,
)


def auth_cookies(*, announce: bool = False) -> RequestsCookieJar:
    """Return the API-token cookie jar, or an empty jar when not logged in.

    The cookie is scoped to ``openneuro.org`` rather than left domain-less (as a
    plain ``dict`` of cookies would be), so that cookielib refuses to attach it
    to any other host. That matters because a file's ``urls`` may point at
    pre-signed ``s3.amazonaws.com`` links, and because the OpenNeuro endpoints
    are free to start redirecting elsewhere: the token must never ride along.
    """
    jar = RequestsCookieJar()
    try:
        token = _config.get_token()
    except UserInputError:
        raise
    except ValueError:
        return jar  # No login
    jar.set("accessToken", token, domain=_OPENNEURO_HOST, path="/")
    if announce:
        cprint("🍪 Using API token to log in")
    return jar


@dataclasses.dataclass(frozen=True)
class RetryReason:
    """Why a request is worth retrying, as reported to the user.

    `retry_after` is the (capped) wait the server asked for, if any.
    `throttled` marks responses that concern the whole host rather than just
    this request (rate limiting, or an explicit `Retry-After`), so concurrent
    requests to that host should back off too.
    """

    reason: str
    retry_after: float | None = None
    throttled: bool = False

    def delay(self, backoff: float) -> float:
        """Seconds to wait: our own backoff, unless the server asked for more."""
        if self.retry_after is None:
            return backoff
        return max(backoff, self.retry_after)


def parse_retry_after(value: str | None, *, now: float | None = None) -> float | None:
    """Parse a `Retry-After` header into a wait in seconds, capped.

    Accepts both forms allowed by RFC 9110: a number of seconds, or an
    HTTP-date. Returns `None` for a missing or malformed value.
    """
    if value is None:
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            date = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if date.tzinfo is None:  # HTTP-dates are always GMT
            date = date.replace(tzinfo=datetime.UTC)
        seconds = date.timestamp() - (time.time() if now is None else now)
    if not math.isfinite(seconds):
        return None
    return min(max(seconds, 0.0), MAX_RETRY_AFTER)


def retry_reason_for_status(
    status_code: int, headers: Mapping[str, str]
) -> RetryReason:
    """Describe a retryable HTTP status, honouring any `Retry-After`."""
    retry_after = parse_retry_after(headers.get("Retry-After"))
    if status_code == 429:
        reason = "Rate limited (HTTP 429)"
    else:
        reason = f"HTTP {status_code}"
    return RetryReason(
        reason=reason,
        retry_after=retry_after,
        throttled=status_code == 429 or retry_after is not None,
    )


def _chunked_error_reason(exc: niquests.exceptions.ChunkedEncodingError) -> str:
    """Describe a broken response without echoing a potential redirect URL."""
    # niquests can wrap an IncompleteRead with integer byte counts.
    cause = exc.args[0] if exc.args else None
    read = getattr(cause, "partial", None)
    remaining = getattr(cause, "expected", None)
    if isinstance(read, int) and isinstance(remaining, int):
        return (
            f"Response ended prematurely ({read} bytes read, {remaining} more expected)"
        )
    if isinstance(cause, str) and cause.startswith("Response ended prematurely"):
        return "Response ended prematurely"
    return "Incomplete or invalid response (ChunkedEncodingError)"


def retry_reason_for_exception(exc: BaseException) -> RetryReason:
    """Describe one of the `allowed_retry_exceptions`."""
    # Check `Timeout` first: `ConnectTimeout` is a `ConnectionError` too.
    if isinstance(exc, niquests.Timeout):
        reason = "Request timed out"
    elif isinstance(exc, niquests.ConnectionError):
        reason = "Could not connect (DNS or network error)"
    elif isinstance(exc, niquests.exceptions.ChunkedEncodingError):
        reason = _chunked_error_reason(exc)
    else:
        # Transport exception messages can include a signed request URL.
        reason = type(exc).__name__
    return RetryReason(reason=reason)


def request_metadata(
    send: Callable[[niquests.Session], niquests.Response],
) -> tuple[niquests.Response | None, RetryReason | None]:
    """Inspect streamed metadata headers before reading a possibly broken body."""
    try:
        # Race IPv6/IPv4 connections so a broken stack cannot stall a lookup.
        with niquests.Session(happy_eyeballs=True) as client:
            with contextlib.closing(send(client)) as response:
                if response.status_code in allowed_retry_codes:
                    return None, retry_reason_for_status(
                        response.status_code, response.headers
                    )
                # Buffer before closing, while read failures are still retryable.
                _ = response.content
                return response, None
    except allowed_retry_exceptions as exc:
        return None, retry_reason_for_exception(exc)


def failed_after(max_retries: int) -> str:
    """Suffix noting how many retries were spent, or nothing if none were."""
    if max_retries == 0:
        return ""
    retries = "1 retry" if max_retries == 1 else f"{max_retries} retries"
    return f" (failed after {retries})"


def retry_sync(
    attempt: Callable[[], tuple[_T, RetryReason | None]],
    *,
    what: str,
    max_retries: int,
    retry_backoff: float,
) -> _T:
    """Call `attempt` until it succeeds, backing off between tries.

    `attempt` returns its result, plus a `RetryReason` if it is worth retrying.
    A capped `Retry-After` can extend the exponential backoff.
    Raises `RuntimeError` once all retries are spent.
    """
    retries_left = max_retries
    while True:
        result, retry_reason = attempt()
        if retry_reason is None:
            return result
        if retries_left <= 0:
            raise UserError(
                f"{retry_reason.reason} when {what}{failed_after(max_retries)}."
            )
        delay = retry_reason.delay(retry_backoff)
        _write_retry(
            what=what, reason=retry_reason.reason, retry=retries_left, backoff=delay
        )
        time.sleep(delay)
        retry_backoff *= 2
        retries_left -= 1
