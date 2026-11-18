"""A path text field with a Browse button for a folder or a file (adapted from Lora Studio)."""

from typing import Literal

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLineEdit, QPushButton, QWidget

from anima_merger.i18n import t

PickerMode = Literal["folder", "file", "save"]  # save: a file that does not exist yet


class PathPicker(QWidget):
    path_changed = Signal(str)  # after Browse or when editing finishes

    def __init__(
        self,
        label: str,
        mode: PickerMode,
        placeholder: str = "",
        file_filter: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._label = label
        self._mode = mode
        self._file_filter = file_filter
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.setAccessibleName(label)
        self.edit.editingFinished.connect(lambda: self.path_changed.emit(self.path()))
        self.browse_button = QPushButton(t("Browse..."))
        self.browse_button.setAccessibleName(t("Browse for {label}", label=label))
        self.browse_button.clicked.connect(self._browse)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.edit, 1)
        layout.addWidget(self.browse_button)

    def path(self) -> str:
        return self.edit.text()

    def set_path(self, path: str) -> None:
        self.edit.setText(path)

    def _browse(self) -> None:
        start = self.path().strip()
        if self._mode == "folder":
            chosen = QFileDialog.getExistingDirectory(self, self._label, start)
        elif self._mode == "save":
            # No "replace?" question: the app never overwrites a model, and says so when the
            # name is already taken.
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                self._label,
                start,
                self._file_filter,
                options=QFileDialog.Option.DontConfirmOverwrite,
            )
        else:
            chosen, _ = QFileDialog.getOpenFileName(self, self._label, start, self._file_filter)
        if chosen:
            self.set_path(chosen)
            self.path_changed.emit(chosen)
