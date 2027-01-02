"""Shared pytest fixtures for openneuro tests."""

import errno
import socket
from collections.abc import Callable, Iterator
from ipaddress import ip_address
from pathlib import Path

import pytest
from pytest_socket import SocketBlockedError

import openneuro._config
import openneuro._console


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Limit tests without the network marker to loopback connections."""
    loopback = pytest.mark.allow_hosts(["localhost", "127.0.0.0/8", "::1"])
    for item in items:
        if item.get_closest_marker("network") is None:
            item.add_marker(loopback)


def _is_loopback(host: str | bytes) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    if host.lower() == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _local_resolver(resolve: Callable) -> Callable:
    def guarded(host, *args, **kwargs):
        if host is not None and not _is_loopback(host):
            raise SocketBlockedError("External hostname lookup in an offline test")
        return resolve(host, *args, **kwargs)

    return guarded


@pytest.fixture(autouse=True)
def isolate_network(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover DNS and connect_ex, which pytest-socket's allow_hosts leaves open."""
    if request.node.get_closest_marker("network") is not None:
        return

    for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex"):
        monkeypatch.setattr(socket, name, _local_resolver(getattr(socket, name)))

    connect_ex = socket.socket.connect_ex

    def local_connect_ex(sock: socket.socket, address) -> int:
        if isinstance(address, tuple) and not _is_loopback(address[0]):
            return errno.EACCES
        return connect_ex(sock, address)

    monkeypatch.setattr(socket.socket, "connect_ex", local_connect_ex)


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
