"""Collect Python garbage on the main thread only, while the window runs.

The automatic GC runs in whatever thread happens to allocate. When it frees a reference cycle
holding Qt objects inside a reader thread (the header reads of the model picker), Shiboken
defers the deletion to the main thread, where Qt may already have freed them: a crash seen in
M4.3b. The guard turns the automatic GC off and collects from a timer of the main thread (the
young generation every second, the older ones by their thresholds), so cycles are still freed,
only in the right thread.
"""

import gc

from PySide6.QtCore import QTimer

GC_CHECK_MS = 1000


class MainThreadGc:
    """The running guard; `stop()` turns the automatic GC back on (it may be called twice)."""

    def __init__(self, interval_ms: int) -> None:
        self._was_enabled = gc.isenabled()
        gc.disable()
        self._timer = QTimer()
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._collect)
        self._timer.start()
        self._stopped = False

    def _collect(self) -> None:
        # The young generation every tick: it holds only what was made since the last tick, so
        # it is cheap, and a cycle never waits for a count that may drop back under the
        # threshold. The older ones when their own threshold is passed, as the GC would do.
        counts = gc.get_count()
        thresholds = gc.get_threshold()
        older = max((index for index in (1, 2) if counts[index] > thresholds[index] > 0), default=0)
        gc.collect(older)

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._timer.stop()
        if self._was_enabled:
            gc.enable()


def install_main_thread_gc(interval_ms: int = GC_CHECK_MS) -> MainThreadGc:
    """Start the guard. The caller keeps the returned object alive and stops it at the end."""
    return MainThreadGc(interval_ms)
