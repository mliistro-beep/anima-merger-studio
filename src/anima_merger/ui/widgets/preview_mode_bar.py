"""The row of modes at the top of the Preview page: Image, Grid, Blocks and Explore.

One button per mode, one of them pressed. Explore is shown but off until it is
made, with the reason in its tooltip, so that the page says what it will hold.
"""

from collections.abc import Callable
from typing import Final

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QPushButton, QWidget

from anima_merger.i18n import N_, t
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.preview_grid_memory import BLOCKS_MODE, GRID_MODE, IMAGE_MODE, MODES

_KEYS: Final = (IMAGE_MODE, GRID_MODE, BLOCKS_MODE, "explore")
_TITLES: Final = {
    IMAGE_MODE: N_("Image"),
    GRID_MODE: N_("Grid"),
    BLOCKS_MODE: N_("Blocks"),
    "explore": N_("Explore"),
}
_TIPS: Final = {
    IMAGE_MODE: N_("One image with the choices below."),
    GRID_MODE: N_("The same image again and again while one to three things change."),
    BLOCKS_MODE: N_("Which blocks of a LoRA matter for an image."),
}
_NOT_YET = N_("Not in this version of the app yet: it comes with a later one.")


class PreviewModeBar(QWidget):
    """Qt state: the only mutable part."""

    mode_chosen = Signal(str)

    def __init__(self, language: Callable[[], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.buttons: dict[str, QPushButton] = {}
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        for key in _KEYS:
            button = QPushButton(t(_TITLES[key]))
            button.setCheckable(True)
            made = key in MODES
            button.setEnabled(made)
            button.setToolTip(t(_TIPS[key]) if made else t(_NOT_YET))
            button.clicked.connect(lambda _checked=False, mode=key: self.mode_chosen.emit(mode))
            self._group.addButton(button)
            self.buttons[key] = button
            row.addWidget(button)
        row.addWidget(HelpButton("grid.limit.modes", language))
        row.addStretch(1)

    def set_mode(self, mode: str) -> None:
        """Press the button of `mode`; nothing is announced."""
        self.buttons[mode].setChecked(True)
