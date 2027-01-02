"""Retrieve and validate dataset snapshots from OpenNeuro or NEMAR."""

import json
import re
import shlex
import string
from typing import Any

from niquests.cookies import RequestsCookieJar
from pydantic import ValidationError

from openneuro import _nemar
from openneuro._config import Source
from openneuro._errors import UserError
from openneuro._http import (
    OPENNEURO_URL_PREFIX,
    RetryReason,
    request_metadata,
    retry_sync,
    user_agent_header,
)
from openneuro._models import Checksum, DatasetFile, Snapshot

gql_url = f"{OPENNEURO_URL_PREFIX}graphql"
_ACCESS_HINT = (
    "Check your permissions and OPENNEURO_API_KEY, or run 'openneuro-py login' "
    "if the variable is unset."
)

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


def debug_hint(*, dataset_id: str, tag: str, source: Source) -> str:
    """Show how to locate failing files in the resolved snapshot."""
    if source == "nemar":
        return _make_nemar_debug_hint(dataset_id)
    query = snapshot_query_template.safe_substitute(
        dataset_id=dataset_id, tag=tag or "null"
    )
    return _debug_hint_template.substitute(
        query_str=" ".join(shlex.split(query, posix=False))
    )


def _safe_query(
    query: str,
    *,
    timeout: float | None = None,
    cookies: RequestsCookieJar | None = None,
) -> tuple[dict[str, Any] | None, RetryReason | None]:
    """Run a GraphQL query, returning the JSON or why it is worth retrying."""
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

    if response.status_code in (401, 403):
        raise UserError(
            f"OpenNeuro denied access (HTTP {response.status_code}). {_ACCESS_HINT}"
        )
    try:
        response_json = response.json()
    except json.JSONDecodeError as exc:
        raise UserError(
            f"GraphQL request failed (HTTP {response.status_code})"
        ) from exc

    return response_json, None


def _check_snapshot_exists(
    *,
    cookies: RequestsCookieJar | None,
    dataset_id: str,
    tag: str,
    max_retries: int,
    retry_backoff: float,
    metadata_timeout: float,
) -> None:
    query = all_snapshots_query_template.substitute(dataset_id=dataset_id)
    response_json = _retry_request(
        query,
        what=f"listing snapshots for {dataset_id}",
        cookies=cookies,
        timeout=metadata_timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )

    raw_snapshots = response_json["data"]["dataset"]["snapshots"]
    tags = [s["id"].replace(f"{dataset_id}:", "") for s in raw_snapshots]

    if not tags:
        raise UserError(f"No snapshots available for {dataset_id}.")
    if tag not in tags:
        raise UserError(
            f'The snapshot "{tag}" does not exist for {dataset_id}. '
            f"Existing tags: {', '.join(tags)}"
        )


def get_snapshot(
    *,
    dataset_id: str,
    tag: str | None = None,
    source: Source = "openneuro",
    cookies: RequestsCookieJar | None = None,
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
        cookies=cookies,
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
    cookies: RequestsCookieJar | None,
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
            cookies=cookies,
            dataset_id=dataset_id,
            tag=tag,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            metadata_timeout=metadata_timeout,
        )
        query = snapshot_query_template.substitute(dataset_id=dataset_id, tag=tag)

    response_json = _retry_request(
        query,
        what=f"retrieving metadata for {dataset_id}",
        cookies=cookies,
        timeout=metadata_timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )
    if tag is None:
        raw = response_json["data"]["dataset"]["latestSnapshot"]
    else:
        raw = response_json["data"]["snapshot"]
    if raw is None:
        raise UserError(
            f"No snapshot available for {dataset_id}. "
            "Check the dataset ID and requested revision."
        )
    try:
        snapshot = Snapshot.model_validate(raw)
    except ValidationError as e:
        sanitized_details = json.dumps(
            e.errors(include_input=False), indent=2, default=str
        )
        message = (
            "The OpenNeuro API returned an unexpected response. "
            "Please open an issue at "
            "https://github.com/openneuro-py/openneuro-py/issues"
        )
        raise UserError(
            f"{message}\n\nValidation details: {sanitized_details}", cli_message=message
        ) from e

    for file in snapshot.files:
        if checksum := _openneuro_checksum(file):
            file.checksum, file.checksum_algorithm = checksum
    return snapshot


def _retry_request(
    query: str,
    *,
    what: str,
    timeout: float,
    max_retries: int,
    retry_backoff: float,
    cookies: RequestsCookieJar | None = None,
) -> dict[str, Any]:
    def attempt() -> tuple[dict[str, Any] | None, RetryReason | None]:
        response_json, retry_reason = _safe_query(
            query, timeout=timeout, cookies=cookies
        )
        # Sometimes we do get a response, but it contains a gateway timeout error
        # message (504 or 502 status code)
        if response_json is not None and "errors" in response_json:
            error_message = response_json["errors"][0]["message"]
            if (
                error_message.startswith(("504", "502", "connect ECONNREFUSED"))
                or error_message.endswith("due to timeout")
                or error_message == "fetch failed"
            ):
                # Server messages may contain signed URLs, even on retries.
                return None, RetryReason(reason="OpenNeuro server error")
        return response_json, retry_reason

    response_json = retry_sync(
        attempt, what=what, max_retries=max_retries, retry_backoff=retry_backoff
    )
    if response_json is None:
        raise UserError(f"Error when {what}.")
    assert isinstance(response_json, dict)
    if "errors" in response_json:
        error_message = response_json["errors"][0]["message"]
        if error_message == "You do not have access to read this dataset.":
            raise UserError(f"OpenNeuro denied access when {what}. {_ACCESS_HINT}")
        raise UserError(
            f'Query failed when {what}: "{error_message}"',
            cli_message=f"OpenNeuro returned an error while {what}. Try again later.",
        )
    data = response_json["data"]
    if data is None or ("dataset" in data and data["dataset"] is None):
        raise UserError("Dataset not found. Check the dataset ID and your access.")
    return response_json
