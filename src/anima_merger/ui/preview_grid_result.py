"""What the Preview page shows when a grid ends: its sheet, and the way to go on.

The sheet is the one picture with every cell (`sheet.jpg`); a grid with a Z axis has one sheet
per Z value, chosen in a list. Buttons open the sheet shown and the folder of the grid (the cells
are there, full size). "Resume the grid" is offered when the grid did not end with its sheets:
the page then queues the same job with the same folder, which makes only what is missing.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import QUrl, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from anima_merger.i18n import t
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.image_view import ImageView

type OpenUrl = Callable[[QUrl], object]


class GridResultBox(QWidget):
    """Qt state: the only mutable part."""

    resume_clicked = Signal()

    def __init__(
        self, open_url: OpenUrl, language: Callable[[], str], parent: QWidget | None = None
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
        self.open_folder_button.setToolTip(t("The folder of the grid, with each image full size."))
        self.open_folder_button.clicked.connect(self.open_folder)
        self.resume_button = QPushButton(t("Resume the grid"))
        self.resume_button.clicked.connect(self.resume_clicked.emit)
        buttons = QHBoxLayout()
        buttons.addWidget(self.open_sheet_button)
        buttons.addWidget(self.open_folder_button)
        buttons.addWidget(HelpButton("grid.limit.sheet", language))
        buttons.addWidget(self.resume_button)
        self.resume_help = HelpButton("grid.limit.resume", language)
        buttons.addWidget(self.resume_help)
        buttons.addStretch(1)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.sheet_combo)
        column.addWidget(self.sheet_view)
        column.addLayout(buttons)
        self.show_result(None, (), resumable=False)

    def sheets(self) -> tuple[Path, ...]:
        return self._sheets

    def shown_sheet(self) -> Path | None:
        index = self.sheet_combo.currentIndex()
        return self._sheets[index] if 0 <= index < len(self._sheets) else None

    def show_result(self, folder: Path | None, sheets: Sequence[Path], *, resumable: bool) -> None:
        """Show the sheets of the grid in `folder` (None: nothing to show)."""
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
        self.setVisible(folder is not None)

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
