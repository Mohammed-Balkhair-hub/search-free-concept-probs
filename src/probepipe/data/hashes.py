"""Content hashes for raw sources and manifests (Section 3.2, Section 0.6)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import xxhash

UNKNOWN = "unknown"


class HashMismatchError(Exception):
    """Raised when a raw file's SHA-256 differs from the value in datasets.yaml."""

    def __init__(self, path: Path | str, expected: str, actual: str) -> None:
        self.path = str(path)
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"{self.path}: sha256 mismatch; "
            f"datasets.yaml records {expected}, the file on disk is {actual}"
        )


def sha256_file(path: Path | str, chunk_size: int) -> str:
    """Hex SHA-256 of a file, read in chunks so large sources stay out of memory."""
    return _digest(hashlib.sha256(), Path(path), chunk_size)


def xxhash_file(path: Path | str, chunk_size: int) -> str:
    """Hex xxhash64 of a file; used for manifest payload comparisons."""
    return _digest(xxhash.xxh64(), Path(path), chunk_size)


def verify_sha256(path: Path | str, expected: str | None, chunk_size: int) -> str:
    """Return the file's SHA-256, raising when it differs from a recorded value.

    A missing recorded value (first download) is accepted and the computed hash
    is returned so the caller can write it into the config.
    """
    actual = sha256_file(path, chunk_size)
    if expected not in (None, "", UNKNOWN) and expected != actual:
        raise HashMismatchError(path, str(expected), actual)
    return actual


def _digest(hasher, path: Path, chunk_size: int) -> str:
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()
