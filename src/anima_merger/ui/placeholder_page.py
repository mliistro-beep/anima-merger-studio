"""The page shown for a part of the app that is not built yet."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QVBoxLayout, QWidget

from anima_merger.i18n import N_, t
from anima_merger.ui.widgets.labels import plain_label

COMING_LATER = N_("Coming in a later version.")
_TITLE_POINTS = 16


class PlaceholderPage(QWidget):
    def __init__(self, title: str, summary: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        heading = plain_label(title, bold=True)
        font = QFont(heading.font())
        font.setPointSize(_TITLE_POINTS)
        heading.setFont(font)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(heading)
        layout.addWidget(plain_label(t(COMING_LATER)))
        layout.addWidget(plain_label(summary, wrap=True))
