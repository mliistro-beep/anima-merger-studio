"""Small helpers of the widget tests."""

import time
from collections.abc import Callable

from PySide6.QtWidgets import QApplication, QLabel, QWidget

TIMEOUT_S = 10.0


def wait_until(condition: Callable[[], bool], timeout_s: float = TIMEOUT_S) -> None:
    """Wait for a condition while a Python worker thread runs: `QTest.qWait` would keep the GIL,
    so this loop processes events and sleeps."""
    app = QApplication.instance()
    assert app is not None
    deadline = time.monotonic() + timeout_s
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    assert condition(), "the condition was not met in time"


def label_texts(widget: QWidget) -> list[str]:
    return [label.text() for label in widget.findChildren(QLabel)]
