"""Shared pytest fixtures for openneuro tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest

import openneuro._config
import openneuro._console


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Limit tests without the network marker to loopback connections."""
    loopback = pytest.mark.allow_hosts(["localhost", "127.0.0.0/8", "::1"])
    for item in items:
        if item.get_closest_marker("network") is None:
            item.add_marker(loopback)


@pytest.fixture(autouse=True)
def restore_cli_flag() -> Iterator[None]:
    """Keep a test that runs the CLI in-process from leaking its mode."""
    original = openneuro._console._RUNNING_FROM_CLI
    yield
    openneuro._console._RUNNING_FROM_CLI = original


@pytest.fixture(autouse=True)
def isolate_config(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Ignore saved settings and allow the environment key only in restricted tests."""
    if request.node.get_closest_marker("restricted") is None:
        monkeypatch.delenv("OPENNEURO_API_KEY", raising=False)
    monkeypatch.delenv("OPENNEURO_SOURCE", raising=False)
    monkeypatch.setattr(openneuro._config, "CONFIG_PATH", tmp_path / "config.json")
