"""The Pictures tab of the Library detail: thumbnails of the pictures of the selected epoch (or
of the whole training), what each one is, a double click to open it with the system viewer,
Use in the Preview (a signal: the page fills the Preview with the settings of the picture), and
Use as cover / Automatic cover (a signal with the picture, or None: the page saves the choice).

Thumbnails are made one at a time on the event loop, after the list is shown: the page stays
responsive with many pictures. A picture that cannot be read now (being written, damaged) keeps
an empty icon and is read again the next time the list is shown; nothing is cached. Texts are
plain (items and plain labels), never HTML.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Final

from PySide6.QtCore import QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from anima_merger.i18n import t
from anima_merger.library.pictures_match import FoundPicture
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label, plain_tooltip
from anima_merger.ui.widgets.thumbnail import thumbnail_image
from anima_merger.viewmodel.library_pictures import picture_cards, pictures_for, pictures_note

THUMBNAIL: Final = 128
_PATH_ROLE: Final = Qt.ItemDataRole.UserRole
_DETAILS_ROLE: Final = Qt.ItemDataRole.UserRole + 1

type OpenUrl = Callable[[QUrl], object]


def thumbnail(path: Path) -> QIcon | None:
    """A small icon of the picture at `path`, or None when it cannot be read now (the tab makes
    thumbnails on the event loop, one per tick, within the limits of `thumbnail_image`)."""
    image = thumbnail_image(path, THUMBNAIL)
    return None if image is None else QIcon(QPixmap.fromImage(image))


class LibraryPicturesTab(QWidget):
    use_in_preview = Signal(Path)
    cover_chosen = Signal(object)  # Path, or None for the automatic cover

    def __init__(
        self,
        language: Callable[[], str],
        open_url: OpenUrl = QDesktopServices.openUrl,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._open_url = open_url
        self._found: tuple[FoundPicture, ...] = ()
        self._selected: Path | None = None
        self._waiting: list[int] = []
        self._cover: Path | None = None
        self._cover_chosen = False
        self._cover_saved = False
        self.all_check = QCheckBox(t("All epochs"))
        self.all_check.setToolTip(
            t("Show the pictures of every epoch of the training, not only of the selected one.")
        )
        self.all_check.toggled.connect(lambda _checked: self._refresh())
        self.note_label = plain_label(wrap=True)
        self.picture_list = QListWidget()
        self.picture_list.setViewMode(QListView.ViewMode.IconMode)
        self.picture_list.setIconSize(QSize(THUMBNAIL, THUMBNAIL))
        self.picture_list.setGridSize(QSize(THUMBNAIL + 40, THUMBNAIL + 48))
        self.picture_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.picture_list.setMovement(QListView.Movement.Static)
        self.picture_list.setWordWrap(True)
        self.picture_list.setMinimumHeight(60)
        self.picture_list.currentItemChanged.connect(self._show_details)
        self.picture_list.itemActivated.connect(self._open)
        self.details_label = plain_label(wrap=True)
        self.details_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.preview_button = QPushButton(t("Use in the Preview"))
        self.preview_button.setToolTip(
            t(
                "Fill the Preview page with the settings of the selected picture: prompt, "
                "models, size and the other values it holds. Nothing starts."
            )
        )
        self.preview_button.setEnabled(False)
        self.preview_button.clicked.connect(self._use_in_preview)
        self.cover_button = QPushButton(t("Use as cover"))
        self.cover_button.setToolTip(
            t("Show the selected picture as the cover of this training, above the tabs.")
        )
        self.cover_button.clicked.connect(self._use_as_cover)
        self.automatic_button = QPushButton(t("Automatic cover"))
        self.automatic_button.setToolTip(
            t("Forget the cover you chose: the best picture found is shown again.")
        )
        self.automatic_button.clicked.connect(lambda: self.cover_chosen.emit(None))
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self._load_next)
        top = QHBoxLayout()
        top.addWidget(self.all_check)
        top.addWidget(self.note_label, 1)
        top.addWidget(HelpButton("library.limit.pictures", language))
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.picture_list, 1)
        layout.addWidget(self.details_label)
        bottom = QHBoxLayout()
        bottom.addWidget(self.preview_button)
        bottom.addStretch(1)
        bottom.addWidget(HelpButton("generate.limit.from-png", language))
        layout.addLayout(bottom)
        cover = QHBoxLayout()
        cover.addWidget(self.cover_button)
        cover.addWidget(self.automatic_button)
        cover.addStretch(1)
        cover.addWidget(HelpButton("library.limit.cover", language))
        layout.addLayout(cover)
        self._show_cover_buttons()

    def show_pictures(self, found: tuple[FoundPicture, ...], selected: Path | None) -> None:
        """The pictures of a training (`pictures_of_run`) and its selected epoch; the list is
        made again (and its thumbnails) only when one of them changed."""
        if (found, selected) == (self._found, self._selected) and self.picture_list.count():
            return
        self._found, self._selected = found, selected
        self._refresh()

    def set_cover(self, path: Path | None, *, chosen: bool, saved: bool) -> None:
        """The cover shown for the training, for the buttons: `chosen`, it is the user's
        choice; `saved`, a choice is saved (even one that is gone: it can be forgotten)."""
        self._cover, self._cover_chosen, self._cover_saved = path, chosen, saved
        self._show_cover_buttons()

    def select_picture(self, path: Path) -> None:
        """Select the picture at `path`, showing every epoch when it is of another one."""
        if self._row_of(path) is None and not self.all_check.isChecked():
            self.all_check.setChecked(True)
        row = self._row_of(path)
        if row is not None:
            self.picture_list.setCurrentRow(row)

    def _row_of(self, path: Path) -> int | None:
        for row in range(self.picture_list.count()):
            item = self.picture_list.item(row)
            if item is not None and item.data(_PATH_ROLE) == path:
                return row
        return None

    def _show_cover_buttons(self) -> None:
        selected = self.selected_picture()
        self.cover_button.setEnabled(
            selected is not None and not (self._cover_chosen and selected == self._cover)
        )
        self.automatic_button.setEnabled(self._cover_saved)

    def _use_as_cover(self) -> None:
        path = self.selected_picture()
        if path is not None:
            self.cover_chosen.emit(path)

    def is_loading(self) -> bool:
        return bool(self._waiting)

    def _refresh(self) -> None:
        all_epochs = self.all_check.isChecked()
        matching = pictures_for(self._found, self._selected, all_epochs=all_epochs)
        cards = picture_cards(self._found, self._selected, all_epochs=all_epochs)
        self.note_label.setText(
            pictures_note(len(matching), len(self._found), all_epochs=all_epochs)
        )
        self.picture_list.clear()
        self.details_label.clear()
        self.preview_button.setEnabled(False)
        self._show_cover_buttons()
        for card in cards:
            item = QListWidgetItem(card.caption)
            item.setData(_PATH_ROLE, card.path)
            item.setData(_DETAILS_ROLE, card.details)
            item.setToolTip(plain_tooltip(card.details))
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
            self.picture_list.addItem(item)
        self._waiting = list(range(len(cards)))
        if self._waiting:
            self._timer.start()

    def _load_next(self) -> None:
        if not self._waiting:
            return
        item = self.picture_list.item(self._waiting.pop(0))
        path = None if item is None else item.data(_PATH_ROLE)
        icon = thumbnail(path) if isinstance(path, Path) else None
        if item is not None and icon is not None:
            item.setIcon(icon)
        if self._waiting:
            self._timer.start()

    def _show_details(self, item: QListWidgetItem | None) -> None:
        details = None if item is None else item.data(_DETAILS_ROLE)
        self.details_label.setText(details if isinstance(details, str) else "")
        self.preview_button.setEnabled(self.selected_picture() is not None)
        self._show_cover_buttons()

    def selected_picture(self) -> Path | None:
        item = self.picture_list.currentItem()
        path = None if item is None else item.data(_PATH_ROLE)
        return path if isinstance(path, Path) else None

    def _use_in_preview(self) -> None:
        path = self.selected_picture()
        if path is not None:
            self.use_in_preview.emit(path)

    def _open(self, item: QListWidgetItem) -> None:
        path = item.data(_PATH_ROLE)
        if not isinstance(path, Path):
            return
        if not path.is_file() or not self._open_url(QUrl.fromLocalFile(str(path))):
            self.details_label.setText(
                t(
                    "The picture could not be opened: {path}. It may have been moved or "
                    "deleted; press Scan to look for the pictures again.",
                    path=str(path),
                )
            )
