"""A check of a form that waits for the typing to stop and runs off the window's thread.

A page tells `invalidate()` that something changed. The check starts when nothing changed for
`delay_ms` (so typing a path does not look at the disk at every key). It computes its answer from
a snapshot of the form (anything that compares with `==`) in a `BackgroundCall`, because it may
look at the file system. The answer is used only if the form still equals that snapshot:
otherwise it is dropped and a new check is already on its way. Until an answer is valid,
`ready()` is False and a page keeps its buttons off.
"""

from collections.abc import Callable, Hashable

from PySide6.QtCore import QObject, QTimer, Signal

from anima_merger.ui.background_call import BackgroundCall

DEFAULT_DELAY_MS = 250


class DebouncedCheck(QObject):
    """`answered(answer)` when a check ended for the form as it is now; `failed(problem)` when
    the computation raised."""

    answered = Signal(object)
    failed = Signal(object)
    invalidated = Signal()

    def __init__(
        self,
        snapshot: Callable[[], Hashable],
        compute: Callable[[Hashable], object],
        parent: QObject | None = None,
        *,
        delay_ms: int = DEFAULT_DELAY_MS,
    ) -> None:
        super().__init__(parent)
        self._snapshot = snapshot
        self._compute = compute
        self._taken: Hashable | None = None
        self._ready = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(delay_ms)
        self._timer.timeout.connect(self._start)
        self._call = BackgroundCall(self)
        self._call.done.connect(self._on_done)

    def ready(self) -> bool:
        """Whether the last answer is for the form as it is now."""
        return self._ready

    def is_idle(self) -> bool:
        """Whether nothing is waiting or running (an answer, or a failure, is in)."""
        return not self._timer.isActive() and not self._call.is_running()

    def invalidate(self) -> None:
        """Something changed: the answer is not valid until a new check has ended."""
        self._ready = False
        self._call.forget()
        self._timer.start()
        self.invalidated.emit()

    def _start(self) -> None:
        taken = self._snapshot()
        self._taken = taken
        self._call.start(lambda: self._compute(taken))

    def _on_done(self, result: object) -> None:
        if self._snapshot() != self._taken:
            self.invalidate()  # the form moved without a word: look again
            return
        if isinstance(result, BaseException):
            self.failed.emit(result)
            return
        self._ready = True
        self.answered.emit(result)
