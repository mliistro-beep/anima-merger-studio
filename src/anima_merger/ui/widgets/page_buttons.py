"""The sidebar of the window: one button per page, in groups with a small title (M5r1).

The button of the page shown stays pressed (an exclusive group, so a click on it keeps it
pressed). Up and Down move to the page before or after in the order of the pages, as in the list
it replaces: the buttons send them here instead of Qt's own search by position. The look comes
from the palette, so a dark theme stays readable. The buttons are in a scroll area: a short
window still reaches every page, and the page shown is scrolled into view.
"""

from collections.abc import Callable
from typing import Final

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from anima_merger.ui.widgets.labels import plain_label

_SPACING: Final = 3
_ALONE_GAP: Final = 10  # space before a page without a group (Settings at the end)
_STEPS: Final = {Qt.Key.Key_Up: -1, Qt.Key.Key_Down: 1}
_STYLE: Final = """
QToolButton {
  text-align: left; padding: 5px 10px; border: 1px solid palette(mid); border-radius: 5px;
  background: palette(button); color: palette(button-text);
}
QToolButton:hover { border-color: palette(highlight); }
QToolButton:focus { border: 2px solid palette(highlight); }
QToolButton:checked {
  background: palette(highlight); color: palette(highlighted-text);
  border-color: palette(highlight); font-weight: bold;
}
QLabel { color: palette(placeholder-text); font-size: 11px; font-weight: bold;
  padding: 6px 2px 1px 2px; }
"""


class _PageButton(QToolButton):
    """A page button that hands Up and Down to the sidebar."""

    def __init__(self, move: Callable[[int], None]) -> None:
        super().__init__()
        self._move = move

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt's name
        step = _STEPS.get(Qt.Key(event.key()))
        if step is None:
            super().keyPressEvent(event)
            return
        self._move(step)
        event.accept()


class PageButtons(QScrollArea):
    """The page buttons: `count`, `button`, `currentRow`, `setCurrentRow` and
    `currentRowChanged` as in a list, one row per page in the order they were added."""

    currentRowChanged = Signal(int)  # noqa: N815 - the name of the list it replaces

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setStyleSheet(_STYLE)
        self.setWidget(content)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._group.idClicked.connect(self.setCurrentRow)
        self._buttons: list[QToolButton] = []
        self._last_group: str | None = None
        self._current = -1
        self._layout = QVBoxLayout(content)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(_SPACING)
        self._layout.addStretch(1)

    def add_page(self, title: str, summary: str, group: str) -> None:
        """Add the button of a page; `group` is its translated group title, empty for none."""
        if group != self._last_group:
            if group:
                self._insert(plain_label(group))
            elif self._buttons:
                self._layout.insertSpacing(self._layout.count() - 1, _ALONE_GAP)
            self._last_group = group
        button = _PageButton(self._move)
        button.setText(title)
        button.setToolTip(summary)  # what the page does, also before it is opened
        button.setAccessibleName(title)
        button.setAccessibleDescription(summary)
        button.setCheckable(True)
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._group.addButton(button, len(self._buttons))
        self._buttons.append(button)
        self._insert(button)

    def count(self) -> int:
        """The number of pages."""
        return len(self._buttons)

    def button(self, row: int) -> QToolButton:
        """The button of the page in this row."""
        return self._buttons[row]

    def currentRow(self) -> int:  # noqa: N802 - the name of the list it replaces
        """The row of the page shown, -1 before one is chosen."""
        return self._current

    def setCurrentRow(self, row: int) -> None:  # noqa: N802 - the name of the list it replaces
        """Press the button of this row and scroll to it; a row out of range is ignored.
        `currentRowChanged` is sent only when the row changes."""
        if not 0 <= row < len(self._buttons):
            return
        self._buttons[row].setChecked(True)
        self.ensureWidgetVisible(self._buttons[row])
        if row == self._current:
            return
        self._current = row
        self.currentRowChanged.emit(row)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt's name
        step = _STEPS.get(Qt.Key(event.key()))
        if step is None or not self._buttons:
            super().keyPressEvent(event)
            return
        self._move(step)
        event.accept()

    def _move(self, step: int) -> None:
        """Show the page before (-1) or after (1) the shown one, stopping at the ends."""
        row = min(max(self._current + step, 0), len(self._buttons) - 1)
        self.setCurrentRow(row)
        self._buttons[row].setFocus()

    def _insert(self, widget: QWidget) -> None:
        """Before the stretch that keeps the buttons at the top."""
        self._layout.insertWidget(self._layout.count() - 1, widget)
