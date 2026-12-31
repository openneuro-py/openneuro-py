"""Hash local and streamed file contents against supplied checksums."""

import asyncio
import contextlib
import hashlib
from pathlib import Path

from openneuro._models import Checksum, ChecksumAlgorithm


def usable_checksum(
    checksum: str | None, algorithm: ChecksumAlgorithm | None, *, size: int | None
) -> Checksum | None:
    """Return the supplied checksum if we can compute its digest."""
    if checksum is None or algorithm is None:
        return None
    if algorithm == "git" and size is None:
        return None
    return checksum, algorithm


def make_hasher(algorithm: ChecksumAlgorithm, *, size: int | None) -> "hashlib._Hash":
    r"""Create a fresh hasher, including the Git blob header if needed.

    Git hashes start with ``b"blob <size>\0"``, where size is the full file
    length even when the local file contains only a prefix.
    """
    if algorithm == "md5":
        return hashlib.md5()
    if algorithm == "sha256":
        return hashlib.sha256()
    if algorithm == "git":
        if size is None:
            raise ValueError("A git blob hash requires the file size up front.")
        hasher = hashlib.sha1()
        hasher.update(b"blob %d\0" % size)
        return hasher
    raise ValueError(f"Unknown checksum algorithm: {algorithm!r}")


def _hash_local_file(
    path: Path, algorithm: ChecksumAlgorithm, *, size: int | None
) -> "hashlib._Hash":
    """Return a live hasher that can continue with any remaining bytes."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, lambda: make_hasher(algorithm, size=size))


async def hash_local_file_async(
    path: Path, algorithm: ChecksumAlgorithm, *, size: int | None
) -> "hashlib._Hash":
    """Hash off the event loop, waiting for the reader to close even on cancellation."""
    worker = asyncio.create_task(
        asyncio.to_thread(_hash_local_file, path, algorithm, size=size)
    )
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # Cancelling the await cannot stop the thread. Even repeated cancellation
        # must not let cleanup or replacement race the reader.
        while not worker.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({worker})
        if not worker.cancelled():
            worker.exception()  # Observe any read error; cancellation takes priority.
        raise
