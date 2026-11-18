"""A window with the recipe of a model as text (what `anima-merger recipe` prints)."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QPushButton, QVBoxLayout, QWidget

from anima_merger.i18n import t
from anima_merger.ui.widgets.log_view import LogView

_SIZE = (720, 420)


class RecipeDialog(QDialog):
    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("Recipe"))
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(*_SIZE)
        self.view = LogView(t("Recipe"))
        self.view.set_lines(text.splitlines())
        close_button = QPushButton(t("Close"))
        close_button.clicked.connect(self.close)
        layout = QVBoxLayout(self)
        layout.addWidget(self.view, 1)
        layout.addWidget(close_button, 0, Qt.AlignmentFlag.AlignRight)
