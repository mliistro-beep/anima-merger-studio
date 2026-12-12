"""The search and the filters of the History page: `changed` on any edit, `query()` to read.

The command list holds the commands the History has (`set_commands`); the choice made is kept
when the list is filled again, if that command is still there.
"""

from collections.abc import Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLineEdit, QWidget

from anima_merger.history.search import HistoryQuery
from anima_merger.i18n import t
from anima_merger.viewmodel.history_table import ORIGIN_CHOICES, OUTCOME_CHOICES


class HistoryFilterBar(QWidget):
    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(t("Search the command lines, paths, hashes and errors"))
        self.search_edit.setAccessibleName(t("Search"))
        self.search_edit.setClearButtonEnabled(True)
        self.outcome_combo = QComboBox()
        self.outcome_combo.setAccessibleName(t("Outcome"))
        for label, value in OUTCOME_CHOICES:
            self.outcome_combo.addItem(t(label), value)
        self.command_combo = QComboBox()
        self.command_combo.setAccessibleName(t("Command"))
        self.origin_combo = QComboBox()
        self.origin_combo.setAccessibleName(t("Origin"))
        self.origin_combo.setToolTip(
            t(
                "Ran: the operations the app ran. Added: the files added with Add files... "
                "Any origin: both."
            )
        )
        for label, origin in ORIGIN_CHOICES:
            self.origin_combo.addItem(t(label), origin)
        self.search_edit.textChanged.connect(lambda _text: self.changed.emit())
        for combo in (self.outcome_combo, self.command_combo, self.origin_combo):
            combo.currentIndexChanged.connect(lambda _index: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.search_edit, 2)
        layout.addWidget(self.outcome_combo)
        layout.addWidget(self.command_combo)
        layout.addWidget(self.origin_combo)

    def set_commands(self, choices: Sequence[tuple[str, str | None]]) -> None:
        """Fill the command list, keeping the choice when it is still there (no `changed`)."""
        kept = self.command_combo.currentData()
        self.command_combo.blockSignals(True)
        self.command_combo.clear()
        for label, value in choices:
            self.command_combo.addItem(label, value)
        self.command_combo.setCurrentIndex(max(0, self.command_combo.findData(kept)))
        self.command_combo.blockSignals(False)

    def query(self) -> HistoryQuery:
        return HistoryQuery(
            text=self.search_edit.text(),
            outcome=self.outcome_combo.currentData(),
            command=self.command_combo.currentData(),
            origin=self.origin_combo.currentData(),
        )
