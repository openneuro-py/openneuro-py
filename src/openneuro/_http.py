"""HTTP constants shared by the metadata and download paths.

These live in their own module so that `_download` and `_nemar` can both use
them without importing one another.

niquests verifies TLS certificates against the operating system's native trust
store by default (via wassima), which covers users in enterprise environments
with custom CAs. No explicit SSL context is required, and the same verification
applies across the sync and async sessions used throughout the package.
"""

import dataclasses
import datetime
import email.utils
import math
import time
from collections.abc import Mapping

import niquests

from openneuro import __version__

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


def retry_reason_for_exception(exc: BaseException) -> RetryReason:
    """Describe one of the `allowed_retry_exceptions`."""
    # Check `Timeout` first: `ConnectTimeout` is a `ConnectionError` too.
    if isinstance(exc, niquests.Timeout):
        reason = "Request timed out"
    elif isinstance(exc, niquests.ConnectionError):
        reason = "Could not connect (DNS or network error)"
    else:
        reason = str(exc) or type(exc).__name__
    return RetryReason(reason=reason)


def gave_up_message(*, reason: str, what: str, max_retries: int) -> str:
    """Build the final error message once all retries are exhausted."""
    if max_retries == 0:
        return f"{reason} when {what}."
    retries = "1 retry" if max_retries == 1 else f"{max_retries} retries"
    return f"{reason} when {what} (failed after {retries})."
