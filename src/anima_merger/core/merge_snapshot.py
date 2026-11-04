"""The identity of the source files of a merge, taken before it starts and checked before the
output is published.

The recipe stores the hash of each source, taken once; the files are opened again later for the
passes. This check makes sure it is still the same file: its device, inode, size and modification
time (`os.stat`, links followed like the readers do) must be as they were. It is a check of file
identity and time, not a new hash: a rewrite that keeps the size and restores the time cannot be
seen. Done with the hashes turned off too.
"""

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.io_tensor import FileChanged


@dataclass(frozen=True)
class FileStamp:
    """What `os.stat` says about a source file."""

    path: Path
    device: int
    inode: int
    size: int
    mtime_ns: int


def _stamp(path: Path) -> FileStamp:
    info = os.stat(path)
    return FileStamp(path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def take_stamps(paths: Iterable[Path]) -> tuple[FileStamp, ...]:
    """The stamp of each file; OSError propagates (the file was readable a moment ago)."""
    return tuple(_stamp(path) for path in paths)


def verify_stamps(stamps: Sequence[FileStamp]) -> None:
    """Raise FileChanged for the first source that is not the file it was (or is gone)."""
    for before in stamps:
        try:
            now = _stamp(before.path)
        except OSError as error:
            raise FileChanged(before.path) from error
        if now != before:
            raise FileChanged(before.path)
