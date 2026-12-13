"""A list of files chosen with the file window, never typed (the model axis of a grid).

Typing paths would be slow and error-prone, so the files are kept in a list: "Add..." opens the
file window (several files at once, with the filter given), "Remove" takes the selected ones
away. A file already in the list is not added twice. With `settings_path`, Recent adds one of the
last checkpoints chosen in the fields of the pages.
"""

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

from anima_merger.ui.widgets.recent_files import RecentButton

_LIST_HEIGHT = 96  # pixels: about four files


class FileList(QWidget):
    """Qt state: the only mutable part. The texts are whole and already translated."""

    changed = Signal()

    def __init__(
        self,
        title: str,
        file_filter: str,
        add_text: str,
        remove_text: str,
        parent: QWidget | None = None,
        *,
        settings_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._title = title
        self._filter = file_filter
        self.list_view = QListWidget()
        self.list_view.setAccessibleName(title)
        self.list_view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list_view.setFixedHeight(_LIST_HEIGHT)
        self.add_button = QPushButton(add_text)
        self.add_button.clicked.connect(self.choose)
        self.remove_button = QPushButton(remove_text)
        self.remove_button.clicked.connect(self.remove_selected)
        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        self.recent_button: RecentButton | None = None
        if settings_path is not None:
            self.recent_button = RecentButton(settings_path, "checkpoint", title)
            self.recent_button.chosen.connect(lambda path: self.add_paths([path]))
            buttons.addWidget(self.recent_button)
        buttons.addWidget(self.remove_button)
        buttons.addStretch(1)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.list_view)
        column.addLayout(buttons)

    def paths(self) -> tuple[str, ...]:
        return tuple(self.list_view.item(row).text() for row in range(self.list_view.count()))

    def set_paths(self, paths: tuple[str, ...]) -> None:
        """Show `paths` (remembered ones); no change is announced."""
        self.list_view.clear()
        self.list_view.addItems([path for path in dict.fromkeys(paths) if path])

    def add_paths(self, paths: list[str]) -> None:
        known = set(self.paths())
        new = [path for path in dict.fromkeys(paths) if path and path not in known]
        if new:
            self.list_view.addItems(new)
            self.changed.emit()

    def choose(self) -> None:
        chosen, _ = QFileDialog.getOpenFileNames(self, self._title, "", self._filter)
        self.add_paths(chosen)

    def remove_selected(self) -> None:
        rows = sorted(self.list_view.row(item) for item in self.list_view.selectedItems())
        for row in reversed(rows):
            self.list_view.takeItem(row)
        if rows:
            self.changed.emit()
