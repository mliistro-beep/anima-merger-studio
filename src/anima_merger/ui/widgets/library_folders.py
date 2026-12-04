"""The folders of the LoRA Library, in the Settings page: listed, added and removed.

A change is saved at once (`viewmodel.library_folders`) and said with `folders_saved`, so the
Library page reads its folders again; no LoRA file is touched. `choose_folder` asks for a folder
(the tests give their own); "" means none was chosen.
"""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.runtime.settings import Settings
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.library_folders import add_folder, remove_folder

type ChooseFolder = Callable[[], str]


class LibraryFoldersBox(QWidget):
    folders_saved = Signal(object)  # the Settings written

    def __init__(
        self,
        settings_path: Path,
        language: Callable[[], str],
        *,
        choose_folder: ChooseFolder | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings_path = settings_path
        self._choose_folder = choose_folder or self._ask_folder
        self.folder_list = QListWidget()
        self.folder_list.setAccessibleName(t("Folders of the LoRA Library"))
        self.folder_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.folder_list.setMinimumHeight(34)  # the Settings page must fit a small window
        self.folder_list.setMaximumHeight(110)
        self.add_button = QPushButton(t("Add folder..."))
        self.add_button.setToolTip(
            t(
                "Add a folder where you keep LoRA files; its sub-folders and the folders it links "
                "to are included. Nothing in it is changed."
            )
        )
        self.remove_button = QPushButton(t("Remove"))
        self.remove_button.setToolTip(
            t(
                "Take the selected folder out of the Library. No file is touched; your data on "
                "its LoRAs stay, waiting, until you scan it again or forget them."
            )
        )
        self.message_label = plain_label(wrap=True)
        self.message_label.hide()
        self.add_button.clicked.connect(self.add_clicked)
        self.remove_button.clicked.connect(self.remove_clicked)
        self.folder_list.itemSelectionChanged.connect(self._update_buttons)
        title = QHBoxLayout()
        title.addWidget(plain_label(t("Folders of the LoRA Library"), bold=True), 1)
        title.addWidget(self.add_button)
        title.addWidget(self.remove_button)
        title.addWidget(HelpButton("library.limit.folders", language))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(title)
        layout.addWidget(self.folder_list)
        layout.addWidget(self.message_label)

    def show_folders(self, folders: tuple[Path, ...]) -> None:
        self.folder_list.clear()
        for folder in folders:
            self.folder_list.addItem(str(folder))
        self._update_buttons()

    def set_enabled(self, enabled: bool) -> None:
        self.add_button.setEnabled(enabled)
        self.folder_list.setEnabled(enabled)
        self._update_buttons()

    def add_clicked(self) -> None:
        chosen = self._choose_folder()
        if chosen:
            self._apply(lambda: add_folder(self._settings_path, chosen), t("Folder added."))

    def remove_clicked(self) -> None:
        items = self.folder_list.selectedItems()
        if not items:
            return
        folder = Path(items[0].text())
        self._apply(lambda: remove_folder(self._settings_path, folder), t("Folder removed."))

    def _apply(self, change: Callable[[], Settings], done: str) -> None:
        try:
            settings = change()
        except AnimaMergerError as exc:
            self._say(str(exc), error=True)
            return
        self.show_folders(settings.library_dirs)
        self._say(done)
        self.folders_saved.emit(settings)

    def _update_buttons(self) -> None:
        selected = bool(self.folder_list.selectedItems())
        self.remove_button.setEnabled(self.add_button.isEnabled() and selected)

    def _say(self, text: str, *, error: bool = False) -> None:
        self.message_label.setText(text)
        self.message_label.setStyleSheet(ERROR_STYLE if error else "")
        self.message_label.setVisible(bool(text))

    def _ask_folder(self) -> str:
        return QFileDialog.getExistingDirectory(self, t("Add a folder to the LoRA Library"))
