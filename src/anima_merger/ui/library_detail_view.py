"""The detail of the training selected on the Library page: its title, the epoch chosen in a
drop-down (Use this epoch, Show the last epoch), then the tabs General, Training, Epochs, Tags,
Pictures and Civitai for the selected epoch (the shown one at first; the page fills the Civitai
tab, puts Your data before General and its buttons above the tabs).

The drop-down and the table of the Epochs tab select the same epoch: either one moves the other.

Texts from the file are put in table items, never read as HTML. `file_selected(path)` follows
the epoch selected; `choose_clicked(path, chosen)` asks to make it the chosen epoch (True) or
to forget the choice (False): the page saves it.
"""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from anima_merger.i18n import t
from anima_merger.library.model import FileFacts
from anima_merger.library.pictures_match import FoundPicture
from anima_merger.library.runs import Run
from anima_merger.ui.library_civitai_tab import LibraryCivitaiTab
from anima_merger.ui.library_pictures_tab import LibraryPicturesTab
from anima_merger.ui.library_tables import detail_table, fill_rows
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.library_detail import (
    epoch_label,
    epoch_rows,
    general_rows,
    tag_rows,
    training_rows,
)

_PATH_ROLE = Qt.ItemDataRole.UserRole


class LibraryDetailView(QWidget):
    file_selected = Signal(object)  # Path
    choose_clicked = Signal(object, bool)  # Path, chosen

    def __init__(self, language: Callable[[], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.run: Run | None = None
        self._pictures: tuple[FoundPicture, ...] = ()
        self.title_label = plain_label(bold=True, wrap=True)
        # A long folder without spaces must not widen the detail: the label takes the width it
        # is given (the whole folder is in its tooltip).
        self.title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.epochs_table = detail_table(
            (t("Epoch file"), t("Epoch"), t("Size"), t("Marks")), stretch=0
        )
        self.epochs_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.epochs_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.epochs_table.itemSelectionChanged.connect(self._epoch_changed)
        self.epoch_combo = QComboBox()
        self.epoch_combo.setAccessibleName(t("Epoch"))
        self.epoch_combo.setToolTip(
            t("The epoch whose facts the tabs show and that the buttons act on.")
        )
        self.epoch_combo.currentIndexChanged.connect(self._combo_changed)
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
        self.general_table = detail_table((t("What"), t("Value"), t("Reliability")), stretch=1)
        self.training_table = detail_table((t("Setting"), t("Value"), t("Reliability")), stretch=1)
        self.tags_table = detail_table((t("Tag"), t("Images"), t("Reliability")), stretch=0)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.general_table, t("General"))
        self.tabs.addTab(self.training_table, t("Training"))
        self.tabs.addTab(self.epochs_table, t("Epochs"))
        self.tabs.addTab(self.tags_table, t("Tags"))
        self.pictures_tab = LibraryPicturesTab(language)
        self.tabs.addTab(self.pictures_tab, t("Pictures"))
        self.civitai_tab = LibraryCivitaiTab(language)
        self.tabs.addTab(self.civitai_tab, t("Civitai"))
        epoch_row = QHBoxLayout()
        epoch_row.addWidget(plain_label(t("Epoch")))
        epoch_row.addWidget(self.epoch_combo, 1)
        epoch_buttons = QHBoxLayout()
        epoch_buttons.addWidget(self.choose_button)
        epoch_buttons.addWidget(self.last_button)
        epoch_buttons.addStretch(1)
        epoch_buttons.addWidget(HelpButton("library.limit.chosen", language))
        epoch_buttons.addWidget(HelpButton("library.limit.reliability", language))
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.addWidget(self.title_label)
        self._layout.addLayout(epoch_row)
        self._layout.addLayout(epoch_buttons)
        self._layout.addWidget(self.tabs, 1)
        self.show_run(None)

    def add_above_tabs(self, widget: QWidget) -> None:
        """Put a part of the page (its buttons) between the epoch and the tabs."""
        self._layout.insertWidget(self._layout.indexOf(self.tabs), widget)

    def add_first_tab(self, widget: QWidget, title: str) -> None:
        """Put a tab before General (Your data), shown first."""
        self.tabs.insertTab(0, widget, title)
        self.show_first_tab()

    def show_first_tab(self) -> None:
        self.tabs.setCurrentIndex(0)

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
        self.epoch_combo.blockSignals(True)
        self.epoch_combo.clear()
        self.epoch_combo.setEnabled(run is not None)
        if run is None:
            self.title_label.setText(t("Select a training in the table."))
            self.title_label.setToolTip("")
            self.epochs_table.blockSignals(False)
            self.epoch_combo.blockSignals(False)
            self._show_facts(None)
            return
        self.title_label.setText(
            t("Training {name} in {folder}", name=run.name, folder=str(run.folder))
        )
        self.title_label.setToolTip(str(run.folder))
        rows = epoch_rows(run)
        self.epochs_table.setRowCount(len(rows))
        wanted = select if any(row.path == select for row in rows) else run.shown.path
        for index, row in enumerate(rows):
            for column, text in enumerate((row.name, row.epoch, row.size, ", ".join(row.marks))):
                item = QTableWidgetItem(text)
                item.setData(_PATH_ROLE, row.path)
                self.epochs_table.setItem(index, column, item)
            self.epoch_combo.addItem(epoch_label(row), row.path)
            if row.path == wanted:
                self.epochs_table.selectRow(index)
                self.epoch_combo.setCurrentIndex(index)
        self.epochs_table.blockSignals(False)
        self.epoch_combo.blockSignals(False)
        self._epoch_changed()

    def _combo_changed(self, index: int) -> None:
        """The drop-down chose an epoch: select its row, which shows it."""
        if 0 <= index < self.epochs_table.rowCount():
            self.epochs_table.selectRow(index)

    def _epoch_changed(self) -> None:
        rows = self.epochs_table.selectionModel().selectedRows()
        self.epoch_combo.blockSignals(True)
        self.epoch_combo.setCurrentIndex(rows[0].row() if rows else -1)  # -1: none selected
        self.epoch_combo.blockSignals(False)
        facts = self.selected_facts()
        self._show_facts(facts)
        if facts is not None:
            self.file_selected.emit(facts.path)

    def _show_facts(self, facts: FileFacts | None) -> None:
        fill_rows(self.general_table, () if facts is None else general_rows(facts))
        fill_rows(self.training_table, () if facts is None else training_rows(facts))
        fill_rows(self.tags_table, () if facts is None else tag_rows(facts))
        self.pictures_tab.show_pictures(self._pictures, None if facts is None else facts.path)
        chosen = None if self.run is None else self.run.chosen
        self.choose_button.setEnabled(facts is not None and facts != chosen)
        self.last_button.setEnabled(chosen is not None)

    def _choose(self, *, chosen: bool) -> None:
        path = self.selected_path()
        if path is not None:
            self.choose_clicked.emit(path, chosen)
