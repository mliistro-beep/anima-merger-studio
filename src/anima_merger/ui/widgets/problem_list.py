"""The list of what is still to fix before a page can run: a heading and one line each."""

from collections.abc import Iterable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from anima_merger.i18n import N_, t

TODO_HEADING = N_("Before you can check or start:")


class ProblemList(QLabel):
    """A label that shows `heading` (an already translated text; by default the usual one) and
    the problems, or nothing when there are none."""

    def __init__(self, heading: str | None = None) -> None:
        super().__init__()
        self._heading = t(TODO_HEADING) if heading is None else heading
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.PlainText)

    def set_problems(self, texts: Iterable[str]) -> None:
        lines = [f"- {text}" for text in texts]
        self.setText("\n".join([self._heading, *lines]) if lines else "")
