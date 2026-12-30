"""Pydantic models for validating dataset metadata responses.

Only the inner payload objects (snapshots, files) are modeled here.
The outer GraphQL response envelope (`{"data": {"dataset": ...}}`) is
traversed with plain dict access in the download module.

OpenNeuro snapshot file IDs and NEMAR manifests can both provide checksums.
"""

from typing import Literal

from pydantic import BaseModel, StrictBool

#: Supported snapshot and manifest checksum algorithms.
#:
#: `"git"` is a git *blob* hash: SHA-1 over ``b"blob <size>\0"`` followed by
#: the file contents, not a plain SHA-1 of the contents.
ChecksumAlgorithm = Literal["md5", "sha256", "git"]
Checksum = tuple[str, ChecksumAlgorithm]


class DatasetFile(BaseModel):
    """Metadata for a single file in a dataset snapshot."""

    filename: str
    urls: list[str] | None = None
    size: int | None = None
    id: str
    checksum: str | None = None
    checksum_algorithm: ChecksumAlgorithm | None = None
    # Currently only provided by OpenNeuro.
    annexed: StrictBool | None = None
    directory: StrictBool | None = None


class Snapshot(BaseModel):
    """A dataset snapshot containing an ID and a list of files."""

    id: str
    files: list[DatasetFile]
