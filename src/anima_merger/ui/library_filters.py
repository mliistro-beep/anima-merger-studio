"""The search and the filters of the Library page: `changed` on any edit, `filters()` to read."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLineEdit, QWidget

from anima_merger.i18n import t
from anima_merger.viewmodel.library_table import (
    BLOCK_CHOICES,
    FORMAT_CHOICES,
    TYPE_CHOICES,
    Filters,
)


def _combo(name: str, choices: tuple[tuple[str, object], ...]) -> QComboBox:
    combo = QComboBox()
    combo.setAccessibleName(name)
    for label, value in choices:
        combo.addItem(t(label), value)  # a format name has no translation: it stays
    return combo


class LibraryFilterBar(QWidget):
    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(t("Search names, trigger words, tags, notes"))
        self.search_edit.setAccessibleName(t("Search"))
        self.search_edit.setClearButtonEnabled(True)
        self.type_combo = _combo(t("Type"), TYPE_CHOICES)
        self.blocks_combo = _combo(t("Generation"), BLOCK_CHOICES)
        self.format_combo = _combo(t("Format"), FORMAT_CHOICES)
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText(t("Only in this folder"))
        self.folder_edit.setAccessibleName(t("Folder"))
        for edit in (self.search_edit, self.folder_edit):
            edit.textChanged.connect(lambda _text: self.changed.emit())
        combos = (self.type_combo, self.blocks_combo, self.format_combo)
        for combo in combos:
            combo.currentIndexChanged.connect(lambda _index: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.search_edit, 2)
        for combo in combos:
            layout.addWidget(combo)
        layout.addWidget(self.folder_edit, 1)

    def filters(self) -> Filters:
        return Filters(
            text=self.search_edit.text(),
            lora_type=self.type_combo.currentData(),
            blocks=self.blocks_combo.currentData(),
            file_format=self.format_combo.currentData(),
            folder=self.folder_edit.text(),
        )
