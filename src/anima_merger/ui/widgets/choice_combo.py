"""A combo box whose items can be switched off, each with the reason (a tooltip).

The items are fixed (value and label); `apply` switches them on or off from the `Choice` list of
`viewmodel.convert_choices`, so a value that does not fit the file stays visible, greyed, with
the reason on hover. Selecting a switched-off item is not possible for the user.
"""

from collections.abc import Sequence
from typing import cast

from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QComboBox, QWidget

from anima_merger.viewmodel.convert_choices import Choice


class ChoiceCombo(QComboBox):
    def __init__(
        self, items: Sequence[tuple[str, str]], name: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setAccessibleName(name)
        for value, label in items:
            self.addItem(label, value)
        self._model = self._item_model()

    def _item_model(self) -> QStandardItemModel:
        return cast(QStandardItemModel, self.model())  # a QComboBox keeps its items in one

    def value(self) -> str:
        return str(self.currentData())

    def select(self, value: str) -> None:
        index = self.findData(value)
        if index >= 0:
            self.setCurrentIndex(index)

    def apply(self, choices: Sequence[Choice]) -> None:
        """Switch each item on or off as `choices` say; the reason is the tooltip of an item."""
        for choice in choices:
            item = self._model.item(self.findData(choice.value))
            item.setEnabled(choice.allowed)
            item.setToolTip("" if choice.allowed else choice.reason)

    def switched_off(self) -> list[tuple[str, str]]:
        """The label and the reason of each item that is off."""
        return [
            (self.itemText(index), self._model.item(index).toolTip())
            for index in range(self.count())
            if not self._model.item(index).isEnabled()
        ]

    def enabled_values(self) -> list[str]:
        """The values of the items that are on, in order."""
        return [
            str(self.itemData(index))
            for index in range(self.count())
            if self._model.item(index).isEnabled()
        ]
