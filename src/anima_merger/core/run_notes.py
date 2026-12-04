"""The notes of one run of a command: the files it published and the errors it printed.

The History (`history/`) records them after the run, so it learns what every command wrote
without each command telling it: `atomic_file.write_atomic` (models, CSV, JSON), the blocks
files and the images the generation script announces call `note_written`, and the CLI's error
printer calls `note_error`. Outside `collecting()` both do nothing.

A collector is the one mutable object here, like an event sink: it fills while the run goes on.
Notes may come from other threads, so it takes a lock. Standard library only, no Qt.
"""

import contextlib
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Final

MAX_NOTES: Final = 10_000  # per kind: a grid writes a few hundred files at most


class RunNotes:
    """What one run wrote and the errors it printed, in order; a file is kept once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._written: dict[Path, None] = {}
        self._errors: list[str] = []
        self._written_dropped = 0

    @property
    def written(self) -> tuple[Path, ...]:
        with self._lock:
            return tuple(self._written)

    @property
    def errors(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._errors)

    @property
    def written_dropped(self) -> int:
        """How many more files were written than the notes keep."""
        with self._lock:
            return self._written_dropped

    def add_written(self, path: Path) -> None:
        with self._lock:
            if path in self._written:
                return
            if len(self._written) >= MAX_NOTES:
                self._written_dropped += 1
                return
            self._written[path] = None

    def add_error(self, text: str) -> None:
        with self._lock:
            if len(self._errors) < MAX_NOTES:
                self._errors.append(text)


_active: list[RunNotes] = []
_active_lock = threading.Lock()


@contextlib.contextmanager
def collecting() -> Iterator[RunNotes]:
    """Collect the notes of the code run inside; an outer collection sees them too."""
    notes = RunNotes()
    with _active_lock:
        _active.append(notes)
    try:
        yield notes
    finally:
        with _active_lock:
            _active.remove(notes)


def _collectors() -> tuple[RunNotes, ...]:
    with _active_lock:
        return tuple(_active)


def note_written(path: str | os.PathLike[str]) -> None:
    """A file was published at `path` (made absolute and normalised). Never raises: it runs
    right after a file was published, and a note must not turn that into a failure. A relative
    path whose working folder is gone cannot be made full, and is not kept."""
    collectors = _collectors()
    if not collectors:
        return
    try:
        full = Path(os.path.normpath(os.path.abspath(path)))
    except (OSError, ValueError):
        return
    for notes in collectors:
        notes.add_written(full)


def note_error(text: str) -> None:
    """The command printed the error `text`."""
    for notes in _collectors():
        notes.add_error(text)
