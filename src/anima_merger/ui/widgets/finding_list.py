"""The list of what a check or a job found: one row per finding, with a ? that opens its card."""

from collections.abc import Callable, Sequence

from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from anima_merger.i18n import N_, t
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.finding_rows import FindingRow

HEADING = N_("Warnings and errors found")
_BUTTON_NAME = N_("Explain this warning or error")
_BUTTON_TIP = N_("Open the explanation of this warning or error: why it comes and what to do.")


class FindingList(QWidget):
    """A heading and the rows of `set_rows`; hidden while there is no row. `language` is asked at
    every click of a ?, as by `HelpButton`."""

    def __init__(self, language: Callable[[], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._language = language
        self._rows: tuple[FindingRow, ...] = ()
        self.buttons: list[HelpButton] = []
        self.setAccessibleName(t(HEADING))
        self._column = QVBoxLayout(self)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.addWidget(plain_label(t(HEADING), bold=True))
        self._body = QWidget()
        self._body_column = QVBoxLayout(self._body)
        self._body_column.setContentsMargins(0, 0, 0, 0)
        self._column.addWidget(self._body)
        self.setVisible(False)

    def rows(self) -> tuple[FindingRow, ...]:
        return self._rows

    def set_rows(self, rows: Sequence[FindingRow]) -> None:
        """Show these rows in place of the ones before (none: the list is hidden)."""
        self._rows = tuple(rows)
        old = self._body
        self._body = QWidget()
        self._body_column = QVBoxLayout(self._body)
        self._body_column.setContentsMargins(0, 0, 0, 0)
        self.buttons = []
        for row in self._rows:
            self._body_column.addWidget(self._row_widget(row))
        self._column.replaceWidget(old, self._body)
        old.hide()  # not shown beside the new rows until Qt deletes it
        old.setParent(None)
        old.deleteLater()
        self.setVisible(bool(self._rows))

    def clear(self) -> None:
        self.set_rows(())

    def _row_widget(self, row: FindingRow) -> QWidget:
        host = QWidget()
        line = QHBoxLayout(host)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(plain_label(row.text, wrap=True), 1)
        if row.card_key is not None:
            button = HelpButton(row.card_key, self._language)
            button.setAccessibleName(t(_BUTTON_NAME))
            button.setAccessibleDescription(row.text)  # a screen reader tells the rows apart
            button.setToolTip(t(_BUTTON_TIP))
            self.buttons.append(button)
            line.addWidget(button)
        return host
