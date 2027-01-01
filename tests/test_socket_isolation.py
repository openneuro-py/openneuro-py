"""Check the default network policy for offline tests."""

import socket

import pytest
from pytest_socket import SocketConnectBlockedError


def test_external_connection_blocked() -> None:
    """Reject non-loopback connections before reaching the operating system."""
    # A closed socket cannot send traffic even if the guard is missing.
    sock = socket.socket()
    sock.close()
    with pytest.warns(UserWarning), pytest.raises(SocketConnectBlockedError):
        sock.connect(("192.0.2.1", 443))
