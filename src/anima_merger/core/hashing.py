"""SHA-256 of files, streamed in chunks: a file is never loaded whole.

Shared by the block map (file tables) and by the recipes of merges (sources with hashes). It
imports no torch and no other package of the core, so a recipe can be written without them.
"""

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import SafetensorsHeaderError, open_regular
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.jobs import CancelFn, Cancelled, ProgressFn
from anima_merger.core.messages import message

CHUNK_BYTES = 8 * 1024 * 1024


class HashError(AnimaMergerError):
    """A file could not be read to compute its hash."""


def _hash_error(path: Path, problem: str) -> HashError:
    return HashError(
        message(
            path,
            f"the file could not be read to compute its hash ({problem})",
            "Check that the file is still there and readable, or run without the file hashes",
        )
    )


def sha256_of_file(
    path: Path,
    *,
    expected_size: int | None = None,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> str:
    """The hex SHA-256 of the file, read `CHUNK_BYTES` at a time from one handle.

    The file is opened as a regular file only (`core.io.open_regular`: a FIFO or a device is a
    `HashError` at once, it never blocks). With `expected_size`, a file of another size, or one
    that ends before or after it, raises `FileChanged`. `cancel()` is asked before each chunk
    (`Cancelled`) and `progress(bytes_done, total_bytes)` is called after each one.
    """
    digest = hashlib.sha256()
    try:
        handle, size = open_regular(path)
    except SafetensorsHeaderError as exc:
        raise _hash_error(path, "it is not a regular file") from exc
    except OSError as exc:
        raise _hash_error(path, exc.strerror or str(exc)) from exc
    with handle:
        if expected_size is not None and size != expected_size:
            raise FileChanged(path)
        done = 0
        try:
            while True:
                if cancel is not None and cancel():
                    raise Cancelled
                chunk = handle.read(CHUNK_BYTES)
                if not chunk:
                    break
                digest.update(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, size)
        except OSError as exc:
            raise _hash_error(path, exc.strerror or str(exc)) from exc
    if expected_size is not None and done != expected_size:
        raise FileChanged(path)
    return digest.hexdigest()


def hash_files(
    paths: Iterable[Path],
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    byte_progress: ProgressFn | None = None,
    expected_sizes: Mapping[Path, int] | None = None,
) -> dict[Path, str]:
    """The SHA-256 of every file, in the order given. `cancel()` is asked before each file and
    before each chunk.

    `progress(files_done, files_total)` is called after each file. `expected_sizes` gives the
    size each file must have (`FileChanged` otherwise). `byte_progress(bytes_done, bytes_total)`
    counts the bytes of all the files together after each chunk, never goes back, and needs
    `expected_sizes` for every path (its sizes are the total).
    """
    items = list(paths)
    sizes = expected_sizes or {}
    total = sum(sizes[path] for path in items) if byte_progress is not None else 0
    hashes: dict[Path, str] = {}
    before = 0
    for done, path in enumerate(items, start=1):
        if cancel is not None and cancel():
            raise Cancelled
        start = before

        def chunk_done(file_done: int, _size: int, start: int = start) -> None:
            if byte_progress is not None:
                byte_progress(start + file_done, total)

        hashes[path] = sha256_of_file(
            path, expected_size=sizes.get(path), progress=chunk_done, cancel=cancel
        )
        before += sizes.get(path, 0)
        if progress is not None:
            progress(done, len(items))
    return hashes
