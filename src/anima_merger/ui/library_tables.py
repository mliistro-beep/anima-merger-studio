"""The read-only tables of the Library detail (General, Training, Tags, Civitai): rows of
`viewmodel.library_detail.DetailRow`, put in table items, never read as HTML."""

from collections.abc import Sequence

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem

from anima_merger.ui.widgets.labels import plain_tooltip
from anima_merger.viewmodel.library_detail import DetailRow


def detail_table(headers: Sequence[str], stretch: int) -> QTableWidget:
    """A read-only table whose column `stretch` takes the room left: a long value (a path) is
    cut there, and the columns after it (the reliability) stay in view."""
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.verticalHeader().setVisible(False)
    table.setWordWrap(False)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    return table


def fill_rows(table: QTableWidget, rows: Sequence[DetailRow]) -> None:
    table.setRowCount(len(rows))
    for index, row in enumerate(rows):
        cells = (row.label, row.value, row.reliability)
        for column, text in enumerate(cells):
            item = QTableWidgetItem(text)
            if row.heading:
                font = QFont(item.font())
                font.setBold(True)
                item.setFont(font)
            if column == 1:
                item.setToolTip(plain_tooltip(text))  # the whole value, when the column cuts it
            table.setItem(index, column, item)
