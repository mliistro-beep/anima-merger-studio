"""Runs one blocking call off the window's thread and hands its result back to it.

The one helper of the app for work that may be slow (a header read, a file-system check, a
hash): a daemon thread of its own runs the call and fills a plain Python object (it touches
nothing of Qt), and a timer of the window's thread looks at that object. Only the latest call of
a `BackgroundCall` counts: starting another, or `forget()`, drops the answer of the older one. A
call that fails, whatever it raises, gives the exception as the result, never a lost thread. A
daemon thread does not keep the interpreter alive at exit, and one stuck on a dead disk costs one
idle thread, not a place in a shared pool. `wait_for_calls` is for tests and for closing, with a
bound: a call stuck on a hung disk is never waited for forever.
"""

import threading
import time
from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer, Signal

_POLL_MS = 25
_RUNNING: list[threading.Thread] = []  # touched by the window's thread only


def wait_for_calls(timeout_ms: int) -> bool:
    """Wait until no background call runs; False when one still runs after `timeout_ms`."""
    deadline = time.monotonic() + timeout_ms / 1000
    for thread in tuple(_RUNNING):
        thread.join(max(0.0, deadline - time.monotonic()))
    _RUNNING[:] = [thread for thread in _RUNNING if thread.is_alive()]
    return not _RUNNING


class _Call:
    def __init__(self, function: Callable[[], object]) -> None:
        self._function = function
        self.finished = threading.Event()
        self.result: object = None

    def run(self) -> None:
        try:
            self.result = self._function()
        except BaseException as failure:  # noqa: BLE001 - handed to the window as the result
            self.result = failure
        finally:
            self.finished.set()


class BackgroundCall(QObject):
    """`done(result)` once per call that is still the latest; the result may be an exception."""

    done = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._call: _Call | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)

    def is_running(self) -> bool:
        """Whether the latest call has not given its answer yet."""
        return self._call is not None

    def start(self, function: Callable[[], object]) -> None:
        call = _Call(function)
        self._call = call
        _RUNNING[:] = [thread for thread in _RUNNING if thread.is_alive()]
        thread = threading.Thread(target=call.run, name="anima-background-call", daemon=True)
        _RUNNING.append(thread)
        thread.start()
        self._timer.start()

    def forget(self) -> None:
        """Drop the answer of the call that runs: nobody wants it any more."""
        self._call = None
        self._timer.stop()

    def _poll(self) -> None:
        call = self._call
        if call is None or not call.finished.is_set():
            return
        self._timer.stop()
        self._call = None
        self.done.emit(call.result)
