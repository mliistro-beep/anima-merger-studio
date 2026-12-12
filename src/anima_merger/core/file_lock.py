"""The lock held around every change of a file that several runs of the app may change together:
the History (`history.jsonl`) and the Library (`library.json`). Standard library only.

Two runs may change the same file at once (the window, its queue and a terminal). Without a lock
the last one to write wins and the change of the other is lost. The lock is an empty file next
to the file (`history.jsonl.lock`), private, never opened through a link, held while the file is
read, changed and written; a run waits for the other one. Reading alone needs no lock (the files
are replaced by a rename). The system frees the lock when the process ends, however it ends. It
is not reentrant: taking it twice in one thread waits for ever. Like the setup lock
(`bootstrap/lock.py`), it is not taken on Windows, which has no flock.
"""

import contextlib
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Final

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl: the lock is not taken there
    fcntl = None  # type: ignore[assignment]

LOCK_SUFFIX: Final = ".lock"
_FILE_MODE: Final = 0o600


def lock_file(path: Path) -> Path:
    """The lock file of the file `path`."""
    return path.with_name(path.name + LOCK_SUFFIX)


@contextlib.contextmanager
def locked(path: Path) -> Iterator[None]:
    """Hold the lock of `path` while the block runs, waiting while another run holds it.
    OSError when the lock file cannot be opened (a link is refused)."""
    lock = lock_file(path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(lock, flags, _FILE_MODE)
    try:
        if fcntl is not None:  # pragma: no branch - None only on Windows
            fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)  # closing frees the lock
