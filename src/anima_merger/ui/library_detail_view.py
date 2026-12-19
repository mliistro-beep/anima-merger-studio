"""The detail of the training selected on the Library page: its cover and title, the epoch chosen
in a drop-down (Use this epoch, Show the last epoch), then the tabs General, Training, Epochs, Tags,
Pictures and Civitai for the selected epoch (the shown one at first; the page fills the Civitai
tab, puts Your data before General and its buttons above the tabs).

The drop-down and the table of the Epochs tab select the same epoch: either one moves the other.
The cover (`library_cover`) is the user's picture or the best one found; its thumbnail is made on
the event loop after the training is shown, and a click on it opens the Pictures tab at it.

Texts from the file are put in table items, never read as HTML. `file_selected(path)` follows
the epoch selected; `choose_clicked(path, chosen)` asks to make it the chosen epoch (True) or
to forget the choice (False): the page saves it.
"""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from anima_merger.i18n import t
from anima_merger.library.copies import Copies
from anima_merger.library.model import FileFacts
from anima_merger.library.pictures_match import FoundPicture
from anima_merger.library.runs import Run
from anima_merger.ui.library_civitai_tab import LibraryCivitaiTab
from anima_merger.ui.library_pictures_tab import LibraryPicturesTab
from anima_merger.ui.library_tables import detail_table, fill_rows
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.thumbnail import thumbnail_image
from anima_merger.viewmodel.library_cover import cover_caption, cover_of
from anima_merger.viewmodel.library_detail import (
    DetailRow,
    epoch_label,
    epoch_rows,
    general_rows,
    tag_rows,
    training_rows,
)

_PATH_ROLE = Qt.ItemDataRole.UserRole
COVER_SIDE = 96  # the cover of a training, in pixels: small, beside the title


class _CoverLabel(QLabel):
    """The cover picture; a click says so (the detail opens the Pictures tab)."""

    clicked = Signal()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt's name
        inside = self.rect().contains(event.position().toPoint())
        if event.button() == Qt.MouseButton.LeftButton and inside:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class LibraryDetailView(QWidget):
    file_selected = Signal(object)  # Path
    choose_clicked = Signal(object, bool)  # Path, chosen

    def __init__(self, language: Callable[[], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.run: Run | None = None
        self.copies = Copies()  # identical copies in other folders, from the page
        self.open_url: Callable[[QUrl], object] = QDesktopServices.openUrl
        self._general: tuple[DetailRow, ...] = ()
        self._pictures: tuple[FoundPicture, ...] = ()
        self._cover: Path | None = None
        self._cover_loaded: Path | None = None  # the picture whose thumbnail is shown
        self.cover_label = _CoverLabel()
        self.cover_label.setTextFormat(Qt.TextFormat.PlainText)  # "(no preview)" only
        self.cover_label.setFixedSize(COVER_SIDE, COVER_SIDE)
        self.cover_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cover_label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cover_label.setAccessibleName(t("Cover"))
        self.cover_label.setToolTip(t("Show the pictures of this training."))
        self.cover_label.clicked.connect(self._open_cover)
        self.cover_caption = plain_label(wrap=True)
        self.cover_caption.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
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
        self.general_table.cellDoubleClicked.connect(self._open_copy_folder)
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
        heading = QVBoxLayout()
        heading.addWidget(self.title_label)
        heading.addWidget(self.cover_caption)
        heading.addStretch(1)
        top = QHBoxLayout()
        top.addWidget(self.cover_label, 0, Qt.AlignmentFlag.AlignTop)
        top.addLayout(heading, 1)
        self._layout.addLayout(top)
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
        self._show_cover(run)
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

    def _show_cover(self, run: Run | None) -> None:
        """The cover of `run` and its caption; the thumbnail is made right after."""
        cover = None if run is None else cover_of(run, self._pictures)
        picture = None if cover is None or cover.picture is None else cover.picture.picture.path
        self._cover = picture
        self.cover_caption.setText("" if cover is None else cover_caption(cover))
        self.cover_label.setVisible(picture is not None)
        chosen = cover is not None and cover.chosen
        # a choice that is gone can still be forgotten with Automatic cover
        saved = chosen or (cover is not None and cover.lost)
        self.pictures_tab.set_cover(picture, chosen=chosen, saved=saved)
        if picture is None or picture != self._cover_loaded:
            self.cover_label.clear()
            self._cover_loaded = None
        if picture is not None and picture != self._cover_loaded:
            QTimer.singleShot(0, lambda: self._load_cover(picture))

    def _load_cover(self, path: Path) -> None:
        if path != self._cover:  # another training is shown already
            return
        image = thumbnail_image(path, COVER_SIDE)
        if image is None:  # it cannot be read now: the next time the training is shown
            self.cover_label.setText(t("(no preview)"))
            return
        self.cover_label.setPixmap(QPixmap.fromImage(image))
        self._cover_loaded = path  # shown again after a save without reading it again

    def _open_cover(self) -> None:
        self.tabs.setCurrentWidget(self.pictures_tab)
        if self._cover is not None:
            self.pictures_tab.select_picture(self._cover)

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
        copies = () if facts is None else self.copies.others(facts.path)
        self._general = () if facts is None else general_rows(facts, copies)
        fill_rows(self.general_table, self._general)
        fill_rows(self.training_table, () if facts is None else training_rows(facts))
        fill_rows(self.tags_table, () if facts is None else tag_rows(facts))
        self.pictures_tab.show_pictures(self._pictures, None if facts is None else facts.path)
        chosen = None if self.run is None else self.run.chosen
        self.choose_button.setEnabled(facts is not None and facts != chosen)
        self.last_button.setEnabled(chosen is not None)

    def _open_copy_folder(self, row: int, _column: int) -> None:
        """A double-click on an identical copy opens its folder in the file manager."""
        folder = self._general[row].folder if 0 <= row < len(self._general) else None
        if folder is not None and folder.is_dir():
            self.open_url(QUrl.fromLocalFile(str(folder)))

    def _choose(self, *, chosen: bool) -> None:
        path = self.selected_path()
        if path is not None:
            self.choose_clicked.emit(path, chosen)
