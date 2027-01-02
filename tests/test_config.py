"""Test the openneuro-py configuration file."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

import openneuro
import openneuro._config
from openneuro._config import (
    SOURCE_ENV_VAR,
    Config,
    Source,
    get_source,
    get_token,
    load_config,
)


def test_import_without_config(tmp_path: Path):
    """Importing openneuro must not create the configuration directory."""
    config_dir = tmp_path / "openneuro-py"
    code = """
import sys
from unittest.mock import patch

with patch("platformdirs.user_config_dir", return_value=sys.argv[1]):
    import openneuro
    assert str(openneuro._config.CONFIG_PATH.parent) == sys.argv[1]
"""
    subprocess.run([sys.executable, "-c", code, str(config_dir)], check=True)
    assert not config_dir.exists()


def test_config(tmp_path: Path):
    """Only login creates the missing configuration directories and file."""
    path = tmp_path / "nested" / "openneuro-py" / "config.json"
    with mock.patch.object(openneuro._config, "CONFIG_PATH", path):
        assert get_token() is None
        assert not path.parent.exists()

        with mock.patch("getpass.getpass", lambda _: "test"):
            openneuro.login()

        expected_config = Config(endpoint="https://openneuro.org/", apikey="test")
        assert load_config() == expected_config
        assert get_token() == "test"


@pytest.mark.parametrize("contents", ["{}", "invalid JSON"])
def test_unusable_login(contents):
    """Keep anonymous access when the saved login cannot supply a key."""
    openneuro._config.CONFIG_PATH.write_text(contents, encoding="utf-8")
    assert get_token() is None


@pytest.mark.parametrize("blank", ["", "  \t"])
def test_env_api_key(monkeypatch, blank):
    """Environment auth bypasses disk and leaves interactive login independent."""
    monkeypatch.setenv("OPENNEURO_API_KEY", "  env-key\n")
    assert get_token() == "env-key"
    assert not openneuro._config.CONFIG_PATH.exists()

    with mock.patch("getpass.getpass", return_value="saved"):
        openneuro.login()
    with mock.patch("openneuro._config.load_config", side_effect=AssertionError):
        assert get_token() == "env-key"
    monkeypatch.setenv("OPENNEURO_API_KEY", blank)
    assert get_token() == "saved"


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX file modes")
@pytest.mark.parametrize("existing", [False, True])
def test_login_permissions(existing: bool):
    """Restrict access before writing the token, including on overwrite."""
    path = openneuro._config.CONFIG_PATH
    if existing:
        path.write_text('{"apikey": "old"}', encoding="utf-8")
        path.chmod(0o644)

    dump = json.dump

    def check_and_dump(config, file, **kwargs):
        assert stat.S_IMODE(os.fstat(file.fileno()).st_mode) == 0o600
        dump(config, file, **kwargs)

    with (
        mock.patch("getpass.getpass", return_value="new"),
        mock.patch("json.dump", check_and_dump),
    ):
        openneuro.login()
        assert get_token() == "new"
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("failure", ["pathlib.Path.chmod", "json.dump", "os.replace"])
def test_failed_login_preserves_config(failure: str):
    """Keep the original credentials and remove any temporary file on failure."""
    path = openneuro._config.CONFIG_PATH
    original = b'{"endpoint": "https://openneuro.org/", "apikey": "old"}'
    path.write_bytes(original)

    with (
        mock.patch("getpass.getpass", return_value="new"),
        mock.patch(failure, side_effect=PermissionError),
        pytest.raises(PermissionError),
    ):
        openneuro.login()

    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize(
    ("explicit", "env", "expected"),
    [
        # Nothing set anywhere.
        (None, None, "openneuro"),
        # The environment variable supplies the default...
        (None, "nemar", "nemar"),
        (None, "openneuro", "openneuro"),
        # ...but an explicit argument always wins over it.
        ("openneuro", "nemar", "openneuro"),
        ("nemar", "openneuro", "nemar"),
        # Blank/whitespace env vars are treated as unset.
        (None, "", "openneuro"),
        (None, "   ", "openneuro"),
    ],
)
def test_get_source(
    monkeypatch: pytest.MonkeyPatch,
    explicit: Source | None,
    env: str | None,
    expected: Source,
):
    """Resolve the download source from the argument, then the environment."""
    if env is None:
        monkeypatch.delenv(SOURCE_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(SOURCE_ENV_VAR, env)
    assert get_source(explicit) == expected


def test_get_source_rejects_unknown_argument(monkeypatch: pytest.MonkeyPatch):
    """An unknown explicit source names the valid choices."""
    monkeypatch.delenv(SOURCE_ENV_VAR, raising=False)
    with pytest.raises(ValueError, match="The requested source must be one of"):
        # Exercise runtime validation of a source outside the Source literal.
        get_source("s3")  # ty: ignore[invalid-argument-type]


def test_get_source_rejects_unknown_env_var(monkeypatch: pytest.MonkeyPatch):
    """An unknown environment value blames the environment, not the caller."""
    monkeypatch.setenv(SOURCE_ENV_VAR, "s3")
    with pytest.raises(ValueError, match=f"The {SOURCE_ENV_VAR} environment variable"):
        get_source()
