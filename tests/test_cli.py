"""Offline tests for the command-line interface."""

import os
import subprocess
import sys
from unittest.mock import patch

import niquests
import pytest
from niquests.cookies import RequestsCookieJar
from typer.testing import CliRunner

from openneuro import _cli, _config, _metadata, _nemar

_URL = "https://storage.invalid/private?token=secret"
_SNAPSHOT = {
    "id": "ds000117:1.1.0",
    "files": [{"filename": "participants.tsv", "id": "file", "urls": [_URL]}],
}


@pytest.fixture
def download_args(tmp_path):
    """Use a private download destination."""
    return [
        "download",
        "--dataset=ds000117",
        f"--target-dir={tmp_path}",
        "--no-progress",
    ]


@pytest.fixture
def snapshot():
    """Return a single remote file without contacting OpenNeuro."""
    data = {"dataset": {"latestSnapshot": _SNAPSHOT}}
    with patch.object(_metadata, "_safe_query", return_value=({"data": data}, None)):
        yield


def _failure(args):
    result = CliRunner().invoke(_cli.app, args, catch_exceptions=False)
    assert result.exit_code == 1
    assert not result.stdout
    assert "Traceback" not in result.stderr
    assert "secret" not in result.stderr
    return result.stderr


def test_list_files():
    """Print one plain path per line, in snapshot order."""
    args = ["list-files", "--dataset=ds000117", "--tag=1.1.0"]
    with patch.object(
        _cli, "list_files", return_value=["sub-01/a [1].tsv", ".bidsignore"]
    ):
        result = CliRunner().invoke(_cli.app, args, catch_exceptions=False)
    assert result.exit_code == 0
    assert result.stdout == "sub-01/a [1].tsv\n.bidsignore\n"


def test_list_files_failure():
    """Keep metadata errors off stdout and hide sensitive details."""
    error = _cli.UserError(_URL, cli_message="Could not list files.")
    with patch.object(_cli, "list_files", side_effect=error):
        err = _failure(["list-files", "--dataset=ds000117"])
    assert "Error: Could not list files." in err


def test_invalid_source(download_args):
    """Exercise Typer's real exception handling, not just CliRunner's capture."""
    result = subprocess.run(
        [sys.executable, "-m", "openneuro", *download_args],
        env={**os.environ, "OPENNEURO_SOURCE": "bad"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert not result.stdout
    assert "OPENNEURO_SOURCE" in result.stderr
    assert "Traceback" not in result.stderr


def test_env_auth(download_args, monkeypatch):
    """Send the environment key to OpenNeuro without printing or saving it."""
    monkeypatch.setenv("OPENNEURO_API_KEY", "cli-secret")
    with patch("niquests.Session.post") as post:
        post.return_value.status_code = 403
        err = _failure(download_args)
    assert "HTTP 403" in err
    assert post.call_args.kwargs["cookies"]["accessToken"] == "cli-secret"
    assert not _config.CONFIG_PATH.exists()


@pytest.mark.parametrize("invalid", ["\n", "\r", "\t", "\x1b", "\x7f", "—", "”"])
def test_invalid_env_key(download_args, monkeypatch, invalid):
    """Reject malformed keys before sending a request or revealing either part."""
    monkeypatch.setenv("OPENNEURO_API_KEY", f"first-part{invalid}last-part")
    with patch("niquests.Session.post") as post:
        post.return_value.status_code = 403
        err = _failure(download_args)
    post.assert_not_called()
    assert "OPENNEURO_API_KEY" in err
    assert "first-part" not in err
    assert "last-part" not in err


def test_unmatched_include(download_args, snapshot):
    """Show the original pattern and suggested path once, as plain text."""
    err = _failure([*download_args, "--include=participant.tsv"])
    assert err.count("Error: No files matched 'participant.tsv'.") == 1
    assert "Did you mean 'participants.tsv'?" in err


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("You do not have access to read this dataset.", "openneuro-py login"),
        (
            f"Internal server error: {_URL}",
            "OpenNeuro returned an error while retrieving metadata for ds000117. "
            "Try again later.",
        ),
        (f"502 {_URL}", "server error"),
    ],
)
def test_metadata_failure(download_args, message, expected):
    """Expected GraphQL failures are actionable without echoing server details."""
    response = {"errors": [{"message": message}]}
    with patch.object(_metadata, "_safe_query", return_value=(response, None)):
        err = _failure([*download_args, "--max-retries=0"])
    assert err.count("Error: ") == 1
    assert expected in err


def test_local_conflict(tmp_path, download_args, snapshot):
    """A different local revision must not be overwritten."""
    (tmp_path / "dataset_description.json").write_text(
        '{"DatasetDOI": "10.18112/openneuro.ds000117.v1.0.0"}', encoding="utf-8"
    )
    err = _failure(download_args)
    assert "revision 1.0.0 exists" in err and "different target directory" in err


def test_download_retries(download_args, snapshot):
    """Keep the per-file report and just one summary, without the signed URL."""
    with patch("niquests.AsyncSession") as session, patch("asyncio.sleep"):
        client = session.return_value.__aenter__.return_value
        client.cookies = RequestsCookieJar()
        client.get.side_effect = niquests.ConnectionError(_URL)
        err = _failure([*download_args, "--max-retries=1"])
    assert client.get.await_count == 2
    err = " ".join(err.split())
    assert "failed after 1 retry" in err
    assert err.count("Failed to download 1 file") == 1
    assert err.count("Re-run this command") == 1


def test_nemar_missing(download_args):
    """Suggest OpenNeuro when NEMAR has no mirror."""
    with patch.object(_nemar, "_get_json", side_effect=_nemar._NotFound(_URL)):
        err = _failure([*download_args, "--source=nemar"])
    assert "not available from NEMAR" in err
    assert "--source openneuro" in err


def test_login_failure():
    """Report an unwritable configuration without leaking credentials."""
    with (
        patch("getpass.getpass", return_value="secret"),
        patch("os.replace", side_effect=PermissionError("Permission denied")),
    ):
        assert "Permission denied" in _failure(["login"])


@pytest.mark.parametrize("error", [RuntimeError, ValueError, KeyError])
def test_unexpected_error(download_args, error):
    """Bugs still escape Typer so the console can display the traceback."""
    with (
        patch.object(_cli, "download", side_effect=error("bug")),
        pytest.raises(error, match="bug"),
    ):
        CliRunner().invoke(_cli.app, download_args, catch_exceptions=False)
