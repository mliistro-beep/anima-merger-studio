"""What the Preview page shows when a grid or a block analysis ends: its sheet, and the way on.

The sheet is the one picture with every cell (`sheet.jpg`); a grid with a Z axis has one sheet
per Z value, chosen in a list. Buttons open the sheet shown and the folder of the run (the cells
are there, full size). "Resume" is offered when the run did not end with its sheets: the page
then queues the same job with the same folder, which makes only what is missing. A block
analysis adds a table: its groups ranked by the share of the effect of the LoRA.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

from PySide6.QtCore import QUrl, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from anima_merger.i18n import N_, t
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.image_view import ImageView
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.styles import ERROR_STYLE

type OpenUrl = Callable[[QUrl], object]
type RankRow = tuple[str, str, str, str]  # label, blocks, share of the effect, pixels changed

_RESUME: Final = {
    "grid": N_("Resume the grid"),
    "blocks": N_("Resume the analysis"),
    "explore": N_("Resume the exploration"),
}
_RANK_HEADERS: Final = (N_("Group"), N_("Blocks"), N_("Share of the effect"), N_("Pixels changed"))


class SheetResultBox(QWidget):
    """Qt state: the only mutable part. `command` (`grid`, `blocks`) names its cards."""

    resume_clicked = Signal()
    save_requested = Signal(int)  # the weight seed of the image chosen (an exploration)

    def __init__(
        self,
        open_url: OpenUrl,
        language: Callable[[], str],
        command: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.open_url = open_url
        self.folder: Path | None = None
        self._sheets: tuple[Path, ...] = ()
        self.sheet_combo = QComboBox()
        self.sheet_combo.setAccessibleName(t("Sheet shown"))
        self.sheet_combo.currentIndexChanged.connect(self._show_chosen)
        self.sheet_view = ImageView()
        self.open_sheet_button = QPushButton(t("Open the sheet"))
        self.open_sheet_button.clicked.connect(self.open_sheet)
        self.open_folder_button = QPushButton(t("Open the folder"))
        self.open_folder_button.setToolTip(t("The folder of the run, with each image full size."))
        self.open_folder_button.clicked.connect(self.open_folder)
        self.resume_button = QPushButton(t(_RESUME[command]))
        self.resume_button.clicked.connect(self.resume_clicked.emit)
        self.resume_help = HelpButton(f"{command}.limit.resume", language)
        self._build_ranking(command, language)
        self._build_choices(language)
        buttons = QHBoxLayout()
        buttons.addWidget(self.open_sheet_button)
        buttons.addWidget(self.open_folder_button)
        buttons.addWidget(HelpButton(f"{command}.limit.sheet", language))
        buttons.addWidget(self.resume_button)
        buttons.addWidget(self.resume_help)
        buttons.addStretch(1)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.sheet_combo)
        column.addWidget(self.ranking_box)
        column.addWidget(self.choice_box)
        column.addWidget(self.sheet_view)
        column.addLayout(buttons)
        self.show_result(None, (), resumable=False)

    def _build_ranking(self, command: str, language: Callable[[], str]) -> None:
        self.ranking_table = QTableWidget(0, len(_RANK_HEADERS))
        headers = [t(_RANK_HEADERS[column]) for column in range(len(_RANK_HEADERS))]
        self.ranking_table.setHorizontalHeaderLabels(headers)
        self.ranking_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.ranking_table.verticalHeader().setVisible(False)
        self.ranking_table.setAccessibleName(t("Groups ranked by the share of the effect"))
        self.ranking_label = plain_label(wrap=True)
        self.ranking_box = QWidget()
        column = QVBoxLayout(self.ranking_box)
        column.setContentsMargins(0, 0, 0, 0)
        title = QHBoxLayout()
        title.addWidget(plain_label(t("Which blocks matter"), bold=True))
        if command == "blocks":
            title.addWidget(HelpButton("blocks.limit.ranking", language))
        title.addStretch(1)
        column.addLayout(title)
        column.addWidget(self.ranking_table)
        column.addWidget(self.ranking_label)
        self.ranking_box.setVisible(False)

    def _build_choices(self, language: Callable[[], str]) -> None:
        self.choice_combo = QComboBox()
        self.choice_combo.setAccessibleName(t("Image to save"))
        self.save_button = QPushButton(t("Save this merge"))
        self.save_button.setToolTip(
            t("Open the Merge page with the merge of the image chosen, ready to be saved.")
        )
        self.save_button.clicked.connect(self._save)
        self.save_label = plain_label(wrap=True)
        self.choice_box = QWidget()
        row = QHBoxLayout(self.choice_box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.choice_combo, 1)
        row.addWidget(self.save_button)
        row.addWidget(HelpButton("explore.limit.save", language))
        row.addWidget(self.save_label, 1)
        self.choice_box.setVisible(False)

    def show_choices(self, choices: Sequence[tuple[str, int]]) -> None:
        """The images of an exploration, to save the merge of one (none: hidden)."""
        self.choice_combo.clear()
        for text, seed in choices:
            self.choice_combo.addItem(text, seed)
        self.show_save_message("")
        self.choice_box.setVisible(bool(choices))

    def show_save_message(self, text: str) -> None:
        self.save_label.setText(text)
        self.save_label.setStyleSheet(ERROR_STYLE if text else "")
        self.save_label.setVisible(bool(text))

    def _save(self) -> None:
        seed = self.choice_combo.currentData()
        if isinstance(seed, int):
            self.save_requested.emit(seed)

    def sheets(self) -> tuple[Path, ...]:
        return self._sheets

    def shown_sheet(self) -> Path | None:
        index = self.sheet_combo.currentIndex()
        return self._sheets[index] if 0 <= index < len(self._sheets) else None

    def show_result(self, folder: Path | None, sheets: Sequence[Path], *, resumable: bool) -> None:
        """Show the sheets of the run in `folder` (None: nothing to show)."""
        self.folder = folder
        self._sheets = tuple(sheets)
        self.sheet_combo.blockSignals(True)
        try:
            self.sheet_combo.clear()
            self.sheet_combo.addItems([sheet.name for sheet in self._sheets])
        finally:
            self.sheet_combo.blockSignals(False)
        self.sheet_combo.setVisible(len(self._sheets) > 1)
        self._show_chosen()
        self.open_sheet_button.setVisible(bool(self._sheets))
        self.open_folder_button.setVisible(folder is not None and folder.is_dir())
        self.resume_button.setVisible(resumable)
        self.resume_help.setVisible(resumable)
        self.show_ranking((), "")
        self.show_choices(())
        self.setVisible(folder is not None)

    def show_ranking(self, rows: Sequence[RankRow], problem: str) -> None:
        """The ranked groups of a block analysis, or why they cannot be shown."""
        self.ranking_table.setRowCount(len(rows))
        for number, row in enumerate(rows):
            for column, text in enumerate(row):
                self.ranking_table.setItem(number, column, QTableWidgetItem(text))
        self.ranking_table.resizeColumnsToContents()
        self.ranking_table.setVisible(bool(rows))
        self.ranking_label.setText(problem)
        self.ranking_label.setStyleSheet(ERROR_STYLE if problem else "")
        self.ranking_label.setVisible(bool(problem))
        self.ranking_box.setVisible(bool(rows) or bool(problem))

    def _show_chosen(self, *_unused: object) -> None:
        sheet = self.shown_sheet()
        self.sheet_view.show_image(sheet)
        self.sheet_view.setVisible(sheet is not None)

    def open_sheet(self) -> None:
        sheet = self.shown_sheet()
        if sheet is not None:
            self.open_url(QUrl.fromLocalFile(str(sheet)))

    def open_folder(self) -> None:
        if self.folder is not None:
            self.open_url(QUrl.fromLocalFile(str(self.folder)))
