"""Read-only log text with a title, a Copy button and autoscroll (adapted from Lora Studio).

The view keeps at most `max_lines` lines: older ones scroll out for good (the log of the job in
the queue keeps the same number, so nothing grows without end).
"""

from collections.abc import Iterable

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from anima_merger.i18n import t
from anima_merger.ui.widgets.labels import plain_label

MAX_LOG_LINES = 5000


class LogView(QWidget):
    def __init__(
        self, title: str, max_lines: int = MAX_LOG_LINES, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.text_edit = QPlainTextEdit()
        self.text_edit.setReadOnly(True)
        self.text_edit.setMaximumBlockCount(max_lines)
        self.text_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.text_edit.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.text_edit.setAccessibleName(title)
        self.copy_button = QPushButton(t("Copy"))
        self.copy_button.setAccessibleName(t("Copy {title}", title=title))
        self.copy_button.setToolTip(t("Copy the whole log to the clipboard."))
        self.copy_button.clicked.connect(self.copy_to_clipboard)
        header = QHBoxLayout()
        header.addWidget(plain_label(title, bold=True))
        header.addStretch(1)
        header.addWidget(self.copy_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(header)
        layout.addWidget(self.text_edit, 1)

    def text(self) -> str:
        return self.text_edit.toPlainText()

    def clear(self) -> None:
        self.text_edit.clear()

    def set_lines(self, lines: Iterable[str]) -> None:
        """Replace the text with `lines` (shown scrolled to the end)."""
        self.text_edit.setPlainText("\n".join(lines))
        self._scroll_to_end()

    def append_lines(self, lines: Iterable[str]) -> None:
        """Add `lines` at the end; the view follows only if it was already at the end."""
        added = list(lines)
        if not added:
            return
        scrollbar = self.text_edit.verticalScrollBar()
        at_end = scrollbar.value() >= scrollbar.maximum()
        self.text_edit.appendPlainText("\n".join(added))
        if at_end:
            self._scroll_to_end()

    def copy_to_clipboard(self) -> None:
        QApplication.clipboard().setText(self.text())

    def _scroll_to_end(self) -> None:
        scrollbar = self.text_edit.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
