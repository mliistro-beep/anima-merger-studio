"""A path text field with a Browse button for a folder or a file (adapted from Lora Studio).

A leading `~` stands for the home folder, as in a shell (`viewmodel.path_text.expand_home`):
`path()` gives the path with it expanded, and when editing finishes the field shows that path, so
what is seen is what the command gets. A name chosen in the save window without an ending gets the
one of the filter (`with_filter_ending`).
"""

from collections.abc import Callable
from typing import Literal

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLineEdit, QPushButton, QWidget

from anima_merger.i18n import t
from anima_merger.viewmodel.path_text import browse_start, expand_home, with_filter_ending

PickerMode = Literal["folder", "file", "save"]  # save: a file that does not exist yet


def _no_input() -> str:
    """No input file to open Browse beside: the window keeps its own last folder."""
    return ""


class PathPicker(QWidget):
    path_changed = Signal(str)  # after Browse or when editing finishes
    browsed = Signal(str)  # after Browse or `choose`: a whole path, chosen on purpose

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
        self._start_reference: Callable[[], str] = _no_input
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.setAccessibleName(label)
        self.edit.editingFinished.connect(self._on_editing_finished)
        self.browse_button = QPushButton(t("Browse..."))
        self.browse_button.setAccessibleName(t("Browse for {label}", label=label))
        self.browse_button.clicked.connect(self._browse)
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._row.addWidget(self.edit, 1)
        self._row.addWidget(self.browse_button)

    def path(self) -> str:
        """The text of the field, with a leading `~` turned into the home folder."""
        return expand_home(self.edit.text())

    def set_path(self, path: str) -> None:
        """Show `path`, with a leading `~` turned into the home folder."""
        self.edit.setText(expand_home(path))

    def choose(self, path: str) -> None:
        """Take a whole path chosen on purpose, as Browse does."""
        self.set_path(path)
        self.path_changed.emit(path)
        self.browsed.emit(path)

    def add_button(self, button: QPushButton) -> None:
        """Put one more button after Browse."""
        self._row.addWidget(button)

    def set_start_reference(self, reference: Callable[[], str]) -> None:
        """While the field is empty, Browse opens in the folder of the file `reference` gives
        when it is clicked (the input of the same kind as this output), not in the last folder
        of the window. Meant for the "save" mode."""
        self._start_reference = reference

    def _on_editing_finished(self) -> None:
        expanded = self.path()
        if expanded != self.edit.text():
            self.edit.setText(expanded)
        self.path_changed.emit(expanded)

    def _browse(self) -> None:
        start = browse_start(self.path(), self._start_reference())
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
            chosen = with_filter_ending(chosen, self._file_filter) if chosen else chosen
        else:
            chosen, _ = QFileDialog.getOpenFileName(self, self._label, start, self._file_filter)
        if chosen:
            self.choose(chosen)
