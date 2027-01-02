"""Tests for snapshot retrieval, validation, and metadata retries."""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TypedDict
from unittest.mock import MagicMock, patch

import pytest

from openneuro import _http, _metadata, _nemar
from openneuro._errors import UserError
from openneuro._models import DatasetFile

_MD5 = hashlib.md5(b"hello").hexdigest()
_SHA256 = hashlib.sha256(b"hello").hexdigest()
_BLOB = hashlib.sha1(b"blob 5\0hello").hexdigest()
_EMPTY_BLOB = hashlib.sha1(b"blob 0\0").hexdigest()


class _FileFlags(TypedDict, total=False):
    annexed: bool
    directory: bool | None


class _RequestOptions(TypedDict):
    what: str
    timeout: float
    max_retries: int
    retry_backoff: float


@pytest.mark.parametrize(
    ("key", "flags", "size", "expected"),
    [
        (f"MD5-s5--{_MD5}", {"annexed": True}, 5, (_MD5, "md5")),
        (f"SHA256E-s5--{_SHA256}", {"annexed": True}, None, (_SHA256, "sha256")),
        (f"MD5E-s6--{_MD5}", {"annexed": True}, 5, None),
        (f"MD5-s5--{_MD5}.txt", {"annexed": True}, 5, None),
        (f"MD5E-s5--{_MD5}.", {"annexed": True}, 5, None),
        (f"MD5E-s5--{_MD5}.txt/x", {"annexed": True}, 5, None),
        (f"MD5E-s5--{_MD5}a", {"annexed": True}, 5, None),
        (f"MD5E-s5--{_MD5[1:]}z", {"annexed": True}, 5, None),
        (f"SHA256E-s5--{_MD5}", {"annexed": True}, 5, None),
        (f"SHA1E-s5--{_BLOB}", {"annexed": True}, 5, None),
        (f"MD5E-s5--{_MD5}", {"annexed": False}, 5, None),
        (f"MD5E-s5--{_MD5}", {}, 5, None),
        (_BLOB, {"annexed": True}, 5, None),
        (_BLOB, {}, 5, None),
        (_BLOB, {"annexed": False, "directory": None}, 5, None),
        (_BLOB, {"annexed": False, "directory": True}, 5, None),
        (_BLOB, {"annexed": False}, None, None),
        (_BLOB, {"annexed": False}, 0, None),  # Ordinary symlink
        (_EMPTY_BLOB, {"annexed": False}, 0, (_EMPTY_BLOB, "git")),
        (_EMPTY_BLOB, {"annexed": False}, 5, None),
        ("0" * 40, {"annexed": False}, 5, None),
        ("z" * 40, {"annexed": False}, 5, None),
        ("ds000246:" + _BLOB, {"annexed": False}, 5, None),
    ],
)
def test_snapshot_checksum_shapes(key, flags: _FileFlags, size, expected):
    """Only unambiguous file IDs yield native checksums."""
    flags = {"directory": False, **flags}
    file = DatasetFile(filename="file", id=key, size=size, **flags)
    assert file.checksum is None  # The shared model never interprets IDs.
    assert _metadata._openneuro_checksum(file) == expected


@pytest.fixture
def _mock_gql_response(request):
    """Patch niquests.Session to return a mock response from _safe_query.

    Use `@pytest.mark.parametrize("_mock_gql_response", [...], indirect=True)`
    to set `status_code` and, optionally, `json_data` or `json_error`.
    """
    params = request.param
    mock_response = MagicMock()
    mock_response.status_code = params["status_code"]
    mock_response.headers = params.get("headers", {})
    if "json_error" in params:
        mock_response.json.side_effect = params["json_error"]
    else:
        mock_response.json.return_value = params.get("json_data")

    mock_client = MagicMock()
    mock_client.post.return_value = mock_response
    mock_client.__enter__ = MagicMock(return_value=mock_client)
    mock_client.__exit__ = MagicMock(return_value=False)

    with patch("openneuro._http.niquests.Session", return_value=mock_client):
        yield mock_client


@pytest.mark.parametrize(
    "_mock_gql_response",
    [{"status_code": 200, "json_data": {"data": {"dataset": {}}}}],
    indirect=True,
)
def test_safe_query_posts_json_payload(_mock_gql_response):
    """Test that _safe_query sends a correct JSON POST to the GraphQL endpoint."""
    result, retry_reason = _metadata._safe_query("query { test }")

    assert result == {"data": {"dataset": {}}}
    assert retry_reason is None
    _mock_gql_response.post.assert_called_once_with(
        _metadata.gql_url,
        json={"query": "query { test }"},
        timeout=None,
        headers=_http.user_agent_header,
        cookies=None,
        stream=True,
    )


@pytest.mark.parametrize(
    ("_mock_gql_response", "expected"),
    [
        pytest.param(
            {"status_code": 502},
            _http.RetryReason(reason="HTTP 502"),
            id="502",
        ),
        pytest.param(
            {"status_code": 429, "headers": {"Retry-After": "7"}},
            _http.RetryReason(
                reason="Rate limited (HTTP 429)", retry_after=7.0, throttled=True
            ),
            id="429",
        ),
    ],
    indirect=["_mock_gql_response"],
)
@pytest.mark.usefixtures("_mock_gql_response")
def test_safe_query_retries_on_retryable_status(expected: _http.RetryReason):
    """_safe_query reports why a retryable HTTP status is worth retrying."""
    result, retry_reason = _metadata._safe_query("query { test }")

    assert result is None
    assert retry_reason == expected


@pytest.mark.parametrize("source", ["openneuro", "nemar"])
def test_truncated_metadata_responses(source, capsys):
    """Keep a truncated 429's headers and retry a truncated 200's body."""
    replies = iter([(429, True), (200, True), (200, False)])

    class Handler(BaseHTTPRequestHandler):
        """Serve the same sequence for GraphQL POSTs and NEMAR GETs."""

        def do_GET(self):
            """Truncate the first two responses."""
            status, truncate = next(replies)
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = b'{"data": {}}'
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if status == 429:
                self.send_header("Retry-After", "4")
            self.end_headers()
            self.wfile.write(body[:2] if truncate else body)

        do_POST = do_GET

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/"
        kwargs = _RequestOptions(
            what="testing", timeout=2, max_retries=2, retry_backoff=0.5
        )
        try:
            with patch.object(_http.time, "sleep") as sleep:
                if source == "nemar":
                    result = _nemar._get_json(url, **kwargs)
                else:
                    with patch.object(_metadata, "gql_url", url):
                        result = _metadata._retry_request("query {}", **kwargs)
        finally:
            server.shutdown()
            thread.join()
    assert result == {"data": {}}
    assert [call.args[0] for call in sleep.call_args_list] == [4.0, 1.0]
    output = " ".join(capsys.readouterr().err.split())
    assert "Response ended prematurely (2 bytes read, 10 more expected)" in output


def test_retry_request_honours_retry_after():
    """GraphQL retries wait as long as `Retry-After` asks, if that is longer."""
    rate_limited = _http.RetryReason(
        reason="Rate limited (HTTP 429)", retry_after=5.0, throttled=True
    )
    with (
        patch.object(
            _metadata,
            "_safe_query",
            side_effect=[(None, rate_limited), ({"data": {}}, None)],
        ),
        patch.object(_http.time, "sleep") as sleep,
    ):
        result = _metadata._retry_request(
            "query {}", what="testing", timeout=1.0, max_retries=1, retry_backoff=0.5
        )

    assert result == {"data": {}}
    sleep.assert_called_once_with(5.0)


@pytest.mark.parametrize(
    ("_mock_gql_response", "expected"),
    [
        (
            {"status_code": 400, "json_error": json.JSONDecodeError("", "", 0)},
            "HTTP 400",
        ),
        ({"status_code": 401}, "HTTP 401.*openneuro-py login"),
        ({"status_code": 403}, "HTTP 403.*openneuro-py login"),
    ],
    indirect=["_mock_gql_response"],
)
@pytest.mark.usefixtures("_mock_gql_response")
def test_safe_query_non_retryable_error(expected):
    """Keep the HTTP status and suggest login only for access failures."""
    with pytest.raises(RuntimeError, match=expected):
        _metadata._safe_query("query { test }")


@pytest.mark.parametrize(
    ("kwargs", "expected"), [({}, 15.0), ({"metadata_timeout": 2}, 2)]
)
def test_pinned_snapshot_timeout(kwargs, expected):
    """Listing tags and retrieving the pinned snapshot use the same timeout."""
    snapshot = {"id": "ds000117:1.1.0", "files": []}
    listing = {"dataset": {"snapshots": [{"id": snapshot["id"]}]}}
    with patch.object(
        _metadata,
        "_safe_query",
        side_effect=[
            ({"data": listing}, None),
            ({"data": {"snapshot": snapshot}}, None),
        ],
    ) as query:
        _metadata.get_snapshot(
            dataset_id="ds000117", tag="1.1.0", max_retries=0, **kwargs
        )
    assert [call.kwargs["timeout"] for call in query.call_args_list] == [
        expected,
        expected,
    ]


def test_unknown_tag():
    """Reject an unknown tag before requesting any files."""
    data = {"dataset": {"snapshots": [{"id": "ds000117:1.1.0"}]}}
    with (
        patch.object(
            _metadata, "_safe_query", return_value=({"data": data}, None)
        ) as query,
        pytest.raises(UserError, match=r"does not exist.*Existing tags: 1\.1\.0"),
    ):
        _metadata.get_snapshot(dataset_id="ds000117", tag="missing", max_retries=0)
    query.assert_called_once()
    assert query.call_args.kwargs["timeout"] == 15.0


def test_snapshot_retry_and_validation():
    """Retry a transient GraphQL error but sanitize invalid snapshot details."""
    transient = {"errors": [{"message": "fetch failed"}]}
    invalid = {"data": {"dataset": {"latestSnapshot": {"files": "private input"}}}}
    with (
        patch.object(
            _metadata, "_safe_query", side_effect=[(transient, None), (invalid, None)]
        ) as query,
        patch.object(_http.time, "sleep") as sleep,
        pytest.raises(RuntimeError, match="Validation details") as error,
    ):
        _metadata.get_snapshot(
            dataset_id="ds000117", max_retries=1, retry_backoff=0.25, metadata_timeout=8
        )
    sleep.assert_called_once_with(0.25)
    assert [call.kwargs["timeout"] for call in query.call_args_list] == [8, 8]
    assert "private input" not in str(error.value)


@pytest.mark.parametrize(
    ("dataset", "tag", "message"),
    [
        (None, None, "Dataset not found"),
        (None, "missing", "Dataset not found"),
        ({"latestSnapshot": None}, None, "No snapshot"),
        ({"snapshots": []}, "missing", "No snapshots"),
    ],
)
def test_missing_snapshot(dataset, tag, message):
    """Report a missing dataset or snapshot for both latest and pinned queries."""
    response = {"data": {"dataset": dataset}}
    with (
        patch.object(_metadata, "_safe_query", return_value=(response, None)),
        pytest.raises(UserError, match=message),
    ):
        _metadata.get_snapshot(dataset_id="ds000117", tag=tag, max_retries=0)
