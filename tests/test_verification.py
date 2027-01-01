"""Tests for checksum usability and file hashing."""

import asyncio
import hashlib
import threading
from unittest.mock import patch

import pytest

from openneuro import _verification


@pytest.mark.parametrize(
    ("checksum", "algorithm", "size", "expected"),
    [
        (None, "md5", 5, None),
        ("digest", None, 5, None),
        ("digest", "git", None, None),
        ("digest", "git", 0, ("digest", "git")),
        ("digest", "md5", None, ("digest", "md5")),
        ("digest", "sha256", None, ("digest", "sha256")),
    ],
)
def test_usable_checksum(checksum, algorithm, size, expected):
    """Only Git needs the total size, and zero is a known size."""
    assert _verification.usable_checksum(checksum, algorithm, size=size) == expected


def test_make_hasher_git_blob():
    """The "git" algorithm is a git blob hash, not a plain SHA-1."""
    content = b"hello world\n"
    hasher = _verification.make_hasher("git", size=len(content))
    hasher.update(content)
    expected = hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()

    assert hasher.hexdigest() == expected
    assert hasher.hexdigest() != hashlib.sha1(content).hexdigest()


def test_make_hasher_git_blob_requires_size():
    """Without the size the length prefix cannot be built."""
    with pytest.raises(ValueError, match="requires the file size"):
        _verification.make_hasher("git", size=None)


@pytest.mark.parametrize(
    ("algorithm", "reference"),
    [("md5", hashlib.md5), ("sha256", hashlib.sha256)],
)
def test_make_hasher_plain_algorithms(algorithm, reference):
    """md5 and sha256 hash the contents directly."""
    content = b"some bytes"
    hasher = _verification.make_hasher(algorithm, size=len(content))
    hasher.update(content)
    assert hasher.hexdigest() == reference(content).hexdigest()


def test_make_hasher_rejects_unknown():
    """An unrecognised algorithm is refused rather than silently ignored."""
    with pytest.raises(ValueError, match="Unknown checksum algorithm"):
        # Deliberately pass an unsupported algorithm to test runtime validation.
        _verification.make_hasher("crc32", size=1)  # ty: ignore[invalid-argument-type]


def test_resume_git_blob(tmp_path):
    """The local prefix and streamed suffix share one full-size Git header."""
    path = tmp_path / "file"
    path.write_bytes(b"he")
    hasher = asyncio.run(_verification.hash_local_file_async(path, "git", size=5))
    hasher.update(b"llo")
    assert hasher.digest() == hashlib.sha1(b"blob 5\0hello").digest()


def test_local_hash_cancellation_waits_for_close(tmp_path):
    """Cancellation must not return control to cleanup with an open reader."""
    path = tmp_path / "file"
    path.write_bytes(b"hello")
    release = threading.Event()
    file_digest = hashlib.file_digest

    async def run():
        loop = asyncio.get_running_loop()
        opened = loop.create_future()

        def blocked_digest(stream, digest):
            loop.call_soon_threadsafe(opened.set_result, stream)
            assert release.wait(timeout=5)
            return file_digest(stream, digest)

        with patch.object(hashlib, "file_digest", blocked_digest):
            task = asyncio.create_task(
                _verification.hash_local_file_async(path, "md5", size=5)
            )
            try:
                stream = await asyncio.wait_for(opened, timeout=5)
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert stream.closed

    asyncio.run(run())
