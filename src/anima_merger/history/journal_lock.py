"""The lock held around every change of `history.jsonl`. Standard library only.

Two runs may end together (the window's queue and a terminal): each one appends, and the one that
finds the journal too long rewrites it. Without a lock, an entry appended while the other run
renames the rewritten file lands in the old file and is lost, and so can a removal. The lock is
an empty file next to the journal (`history.jsonl.lock`), private, never opened through a link,
held for the whole append-and-maybe-rewrite; a run waits for the other one. Reading needs no
lock (the rewrite is a rename). The system frees the lock when the process ends, however it
ends. Like the setup lock (`bootstrap/lock.py`), it is not taken on Windows, which has no flock.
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


def lock_file(journal: Path) -> Path:
    """The lock file of the journal `journal`."""
    return journal.with_name(journal.name + LOCK_SUFFIX)


@contextlib.contextmanager
def locked(journal: Path) -> Iterator[None]:
    """Hold the lock of `journal` while the block runs, waiting while another run holds it.
    OSError when the lock file cannot be opened (a link is refused)."""
    path = lock_file(journal)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, _FILE_MODE)
    try:
        if fcntl is not None:  # pragma: no branch - None only on Windows
            fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)  # closing frees the lock
