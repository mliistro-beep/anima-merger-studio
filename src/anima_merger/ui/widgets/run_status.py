"""The short line next to the run buttons of a page: why they are off, or nothing.

The text comes from `viewmodel/run_status.py`; this label only shows it, and hides itself when
there is nothing to say, so the row of buttons keeps its place when the form is ready.
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from anima_merger.viewmodel.run_status import run_status_text


class RunStatus(QLabel):
    """Why the run buttons next to it are off; wrapped, so a long reason never widens the window."""

    def __init__(self) -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setVisible(False)

    def show_state(self, *, busy: bool, blocker: str | None, problem_count: int) -> None:
        """Say why the buttons are off (see `run_status_text`), or hide the line."""
        text = run_status_text(busy=busy, blocker=blocker, problem_count=problem_count)
        self.setText(text)
        self.setVisible(bool(text))
