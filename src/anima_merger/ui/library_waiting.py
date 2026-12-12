"""The data of the user that wait for a file that is gone, on the Library page.

A training moved by hand or a disk not connected makes its data wait: a scan gives them back
when the file is found again. Forget asks first and forgets only the waiting data selected (or
all of them); data whose file is there are never touched. The page does the forgetting.
"""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from anima_merger.i18n import t
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.library_edit import WaitingEntry

_PLACE_ROLE = Qt.ItemDataRole.UserRole


class LibraryWaitingBox(QGroupBox):
    forget_requested = Signal(object)  # the Path to forget under, or None for all

    def __init__(self, language: Callable[[], str], parent: QWidget | None = None) -> None:
        super().__init__(t("Waiting data"), parent)
        self.entry_list = QListWidget()
        self.entry_list.setAccessibleName(t("Waiting data"))
        self.entry_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.entry_list.setMaximumHeight(100)
        self.forget_button = QPushButton(t("Forget"))
        self.forget_button.setToolTip(t("Forget the waiting data selected."))
        self.forget_all_button = QPushButton(t("Forget all"))
        self.forget_all_button.setToolTip(
            t(
                "Forget every waiting record. A disk that is not connected makes all its "
                "trainings wait: connect it and scan before forgetting."
            )
        )
        self.entry_list.itemSelectionChanged.connect(self._update_buttons)
        self.forget_button.clicked.connect(self._forget_selected)
        self.forget_all_button.clicked.connect(lambda: self.forget_requested.emit(None))
        buttons = QHBoxLayout()
        buttons.addWidget(
            plain_label(t("Your data whose file is gone; a scan finds moved files."), wrap=True),
            1,
        )
        buttons.addWidget(self.forget_button)
        buttons.addWidget(self.forget_all_button)
        buttons.addWidget(HelpButton("library.limit.waiting", language))
        layout = QVBoxLayout(self)
        layout.addLayout(buttons)
        layout.addWidget(self.entry_list)
        self.show_entries(())

    def show_entries(self, entries: tuple[WaitingEntry, ...]) -> None:
        self.entry_list.clear()
        for entry in entries:
            item = QListWidgetItem(entry.text)
            item.setData(_PLACE_ROLE, entry.place)
            self.entry_list.addItem(item)
        self.setVisible(bool(entries))
        self._update_buttons()

    def _update_buttons(self) -> None:
        self.forget_button.setEnabled(bool(self.entry_list.selectedItems()))
        self.forget_all_button.setEnabled(self.entry_list.count() > 0)

    def _forget_selected(self) -> None:
        items = self.entry_list.selectedItems()
        place = items[0].data(_PLACE_ROLE) if items else None
        if isinstance(place, Path):
            self.forget_requested.emit(place)
