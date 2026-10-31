"""SHA-256 of LoRA files, streamed in chunks: a file is never loaded whole."""

import hashlib
from collections.abc import Iterable
from pathlib import Path

from anima_merger.core.blockmap.errors import BlockMapError
from anima_merger.core.jobs import CancelFn, Cancelled, ProgressFn
from anima_merger.core.messages import message

CHUNK_BYTES = 8 * 1024 * 1024


class HashError(BlockMapError):
    """A file could not be read to compute its hash."""


def sha256_of_file(path: Path) -> str:
    """The hex SHA-256 of the file, read `CHUNK_BYTES` at a time."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(CHUNK_BYTES):
                digest.update(chunk)
    except OSError as exc:
        raise HashError(
            message(
                path,
                f"the file could not be read to compute its hash ({exc.strerror or exc})",
                "Check that the file is still there and readable, or run without the file hashes",
            )
        ) from exc
    return digest.hexdigest()


def hash_files(
    paths: Iterable[Path], *, progress: ProgressFn | None = None, cancel: CancelFn | None = None
) -> dict[Path, str]:
    """The SHA-256 of every file, in the order given. `cancel()` is asked before each file."""
    items = list(paths)
    hashes: dict[Path, str] = {}
    for done, path in enumerate(items, start=1):
        if cancel is not None and cancel():
            raise Cancelled
        hashes[path] = sha256_of_file(path)
        if progress is not None:
            progress(done, len(items))
    return hashes
