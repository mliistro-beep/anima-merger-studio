"""The command a job stands for, selectable, with a button that copies it."""

from collections.abc import Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from anima_merger.i18n import t
from anima_merger.jobs.spec import copyable_command, equivalent_command
from anima_merger.ui.widgets.labels import plain_label


class CommandView(QWidget):
    """Shows the equivalent command of a job; the button copies it when it can be pasted into a
    terminal as it is (`copyable_command`). Hidden until a command is shown."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.label = plain_label(wrap=True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.copy_button = QPushButton(t("Copy command"))
        self.copy_button.clicked.connect(self._copy)
        row = QHBoxLayout()
        row.addWidget(self.copy_button)
        row.addStretch(1)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.label)
        column.addLayout(row)
        self.clear()

    def show_command(self, args: Sequence[str]) -> None:
        self.label.setText(equivalent_command(tuple(args)))
        self.copy_button.setEnabled(copyable_command(tuple(args)) is not None)
        self.copy_button.setVisible(True)

    def clear(self) -> None:
        self.label.setText("")
        self.copy_button.setVisible(False)

    def text(self) -> str:
        return self.label.text()

    def _copy(self) -> None:
        QApplication.clipboard().setText(self.label.text())
