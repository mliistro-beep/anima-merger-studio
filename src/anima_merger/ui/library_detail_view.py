"""The detail of the training selected on the Library page: its epochs, then General, Training,
Tags and Pictures for the selected epoch (the shown one at first).

Texts from the file are put in table items, never read as HTML. `file_selected(path)` follows
the epoch selected; `choose_clicked(path, chosen)` asks to make it the chosen epoch (True) or
to forget the choice (False): the page saves it.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from anima_merger.i18n import t
from anima_merger.library.model import FileFacts
from anima_merger.library.pictures_match import FoundPicture
from anima_merger.library.runs import Run
from anima_merger.ui.library_pictures_tab import LibraryPicturesTab
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.library_detail import (
    DetailRow,
    epoch_rows,
    general_rows,
    tag_rows,
    training_rows,
)

_PATH_ROLE = Qt.ItemDataRole.UserRole


def _table(headers: Sequence[str], stretch: int) -> QTableWidget:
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


def _fill(table: QTableWidget, rows: Sequence[DetailRow]) -> None:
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
                item.setToolTip(text)  # the whole value, when the column cuts it
            table.setItem(index, column, item)


class LibraryDetailView(QWidget):
    file_selected = Signal(object)  # Path
    choose_clicked = Signal(object, bool)  # Path, chosen

    def __init__(self, language: Callable[[], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.run: Run | None = None
        self._pictures: tuple[FoundPicture, ...] = ()
        self.title_label = plain_label(bold=True, wrap=True)
        self.epochs_table = _table((t("Epoch file"), t("Epoch"), t("Size"), t("Marks")), stretch=0)
        self.epochs_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.epochs_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.epochs_table.setMaximumHeight(170)
        self.epochs_table.itemSelectionChanged.connect(self._epoch_changed)
        self.choose_button = QPushButton(t("Use this epoch"))
        self.choose_button.setToolTip(
            t(
                "Make the selected epoch the chosen one of this training: the Library shows it "
                "and hands it to the other pages, instead of the last epoch."
            )
        )
        self.last_button = QPushButton(t("Show the last epoch"))
        self.last_button.setToolTip(t("Forget the chosen epoch: the last epoch is shown again."))
        self.choose_button.clicked.connect(lambda: self._choose(chosen=True))
        self.last_button.clicked.connect(lambda: self._choose(chosen=False))
        self.general_table = _table((t("What"), t("Value"), t("Reliability")), stretch=1)
        self.training_table = _table((t("Setting"), t("Value"), t("Reliability")), stretch=1)
        self.tags_table = _table((t("Tag"), t("Images"), t("Reliability")), stretch=0)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.general_table, t("General"))
        self.tabs.addTab(self.training_table, t("Training"))
        self.tabs.addTab(self.tags_table, t("Tags"))
        self.pictures_tab = LibraryPicturesTab(language)
        self.tabs.addTab(self.pictures_tab, t("Pictures"))
        epoch_buttons = QHBoxLayout()
        epoch_buttons.addWidget(self.choose_button)
        epoch_buttons.addWidget(self.last_button)
        epoch_buttons.addStretch(1)
        epoch_buttons.addWidget(HelpButton("library.limit.chosen", language))
        epoch_buttons.addWidget(HelpButton("library.limit.reliability", language))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title_label)
        layout.addWidget(self.epochs_table)
        layout.addLayout(epoch_buttons)
        layout.addWidget(self.tabs, 1)
        self.show_run(None)

    def selected_path(self) -> Path | None:
        items = self.epochs_table.selectedItems()
        path = items[0].data(_PATH_ROLE) if items else None  # every cell of a row has it
        return path if isinstance(path, Path) else None

    def selected_facts(self) -> FileFacts | None:
        path = self.selected_path()
        if self.run is None or path is None:
            return None
        return next((item for item in self.run.files if item.path == path), None)

    def show_run(
        self,
        run: Run | None,
        select: Path | None = None,
        pictures: tuple[FoundPicture, ...] = (),
    ) -> None:
        """Show `run` with the epoch `select` selected (else the shown one), and its pictures."""
        self.run, self._pictures = run, pictures
        self.epochs_table.blockSignals(True)
        self.epochs_table.setRowCount(0)
        if run is None:
            self.title_label.setText(t("Select a training in the table."))
            self.epochs_table.blockSignals(False)
            self._show_facts(None)
            return
        self.title_label.setText(
            t("Training {name} in {folder}", name=run.name, folder=str(run.folder))
        )
        rows = epoch_rows(run)
        self.epochs_table.setRowCount(len(rows))
        wanted = select if any(row.path == select for row in rows) else run.shown.path
        for index, row in enumerate(rows):
            for column, text in enumerate((row.name, row.epoch, row.size, ", ".join(row.marks))):
                item = QTableWidgetItem(text)
                item.setData(_PATH_ROLE, row.path)
                self.epochs_table.setItem(index, column, item)
            if row.path == wanted:
                self.epochs_table.selectRow(index)
        self.epochs_table.blockSignals(False)
        self._epoch_changed()

    def _epoch_changed(self) -> None:
        facts = self.selected_facts()
        self._show_facts(facts)
        if facts is not None:
            self.file_selected.emit(facts.path)

    def _show_facts(self, facts: FileFacts | None) -> None:
        _fill(self.general_table, () if facts is None else general_rows(facts))
        _fill(self.training_table, () if facts is None else training_rows(facts))
        _fill(self.tags_table, () if facts is None else tag_rows(facts))
        self.pictures_tab.show_pictures(self._pictures, None if facts is None else facts.path)
        chosen = None if self.run is None else self.run.chosen
        self.choose_button.setEnabled(facts is not None and facts != chosen)
        self.last_button.setEnabled(chosen is not None)

    def _choose(self, *, chosen: bool) -> None:
        path = self.selected_path()
        if path is not None:
            self.choose_clicked.emit(path, chosen)
