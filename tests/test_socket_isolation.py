"""Check the default network policy for offline tests."""

import _socket
import socket

import pytest
from pytest_socket import SocketBlockedError, SocketConnectBlockedError


def test_external_connection_blocked() -> None:
    """Reject non-loopback connections before reaching the operating system."""
    # A closed socket cannot send traffic even if the guard is missing.
    sock = socket.socket()
    sock.close()
    with pytest.warns(UserWarning), pytest.raises(SocketConnectBlockedError):
        sock.connect(("192.0.2.1", 443))


def test_external_dns_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject external names before create_connection reaches the OS resolver."""

    def unexpected_lookup(*args, **kwargs):
        pytest.fail("Reached the system resolver")

    monkeypatch.setattr(_socket, "getaddrinfo", unexpected_lookup)
    with pytest.warns(UserWarning), pytest.raises(SocketBlockedError):
        socket.create_connection(("example.invalid", 443))


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "::1"])
def test_loopback_resolution(host: str) -> None:
    """Keep local name and address lookups available to test servers."""
    assert socket.getaddrinfo(host, 80)
