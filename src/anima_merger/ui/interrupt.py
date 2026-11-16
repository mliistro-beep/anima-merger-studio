"""Ctrl+C in the terminal that started the app quits it cleanly (the jobs are stopped on quit).

Python runs its signal handlers only while Python code runs, and Qt's event loop does not run
any: a short timer wakes Python up so that the handler can be called.
"""

import signal
from collections.abc import Callable
from types import FrameType

from PySide6.QtCore import QTimer

INTERRUPT_CHECK_MS = 200


def _nothing() -> None:
    """The timer's job is only to give Python the control."""


def install_interrupt_handler(quit_app: Callable[[], None]) -> QTimer:
    """Call `quit_app` on SIGINT. Returns the timer, which the caller must keep alive."""

    def on_interrupt(signum: int, frame: FrameType | None) -> None:
        quit_app()

    signal.signal(signal.SIGINT, on_interrupt)
    timer = QTimer()
    timer.setInterval(INTERRUPT_CHECK_MS)
    timer.timeout.connect(_nothing)
    timer.start()
    return timer
