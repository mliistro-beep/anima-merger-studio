"""The progress of a read that runs in a thread, and the request to stop it (no Qt).

The core reports progress through a `ProgressFn` and asks a `CancelFn` whether to stop; both are
called from the thread that does the work. `ProgressBox` is what they talk to: the thread writes
the counts and reads the stop flag, the window's thread reads the counts on a timer and sets the
flag when the user presses Cancel (or the page starts another read). It is mutable on purpose,
like a `TensorReader`: it is the one object two threads share, and a lock keeps each read of the
two counts consistent.
"""

import threading


class ProgressBox:
    """Counts written by the worker thread and a stop flag set by the window's thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._done = 0
        self._total = 0
        self._stop = threading.Event()

    def report(self, done: int, total: int) -> None:
        """The `ProgressFn` of the core: `done` of `total` units (bytes or items)."""
        with self._lock:
            self._done, self._total = max(0, done), max(0, total)

    def counts(self) -> tuple[int, int]:
        """The last counts reported: (done, total); (0, 0) before the first report."""
        with self._lock:
            return self._done, self._total

    def percent(self) -> int | None:
        """How far the read is, from 0 to 100, or None while the total is not known."""
        done, total = self.counts()
        if total <= 0:
            return None
        return min(100, done * 100 // total)

    def stop(self) -> None:
        """Ask the read to stop: the core raises `Cancelled` at its next check."""
        self._stop.set()

    def stopped(self) -> bool:
        """The `CancelFn` of the core: True once `stop` was called."""
        return self._stop.is_set()
