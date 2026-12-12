"""The ? button next to a field and the card it opens (the texts come from `guide/`)."""

from collections.abc import Callable

import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from anima_merger.guide.present import CardView, card_view
from anima_merger.i18n import N_, t
from anima_merger.ui.widgets.labels import plain_label

_DIALOG_SIZE = (520, 460)
_BUTTON_TIP = N_(
    "Open the explanation of this option: what it does, its effect and when to use it."
)


class HelpCardDialog(QDialog):
    """A card as plain labels: the title, the sections, the values with their labels."""

    def __init__(self, view: CardView, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(view.title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(*_DIALOG_SIZE)
        body = QWidget()
        column = QVBoxLayout(body)
        column.setAlignment(Qt.AlignmentFlag.AlignTop)
        column.addWidget(plain_label(view.title, bold=True, wrap=True))
        if view.command_line:  # the option of the terminal, on a line of its own (decision 1)
            line = f"{view.command_line_heading}: {view.command_line}"
            column.addWidget(plain_label(line, wrap=True))
        if not view.found:
            column.addWidget(plain_label(view.message, wrap=True))
        for section in view.sections:
            column.addWidget(plain_label(section.heading, bold=True))
            column.addWidget(plain_label(section.text, wrap=True))
        if view.values:
            column.addWidget(plain_label(view.values_heading, bold=True))
        for value in view.values:
            name = f"{value.name} ({value.reliability})"  # data of the card, not a text of ours
            column.addWidget(plain_label(name, bold=True))
            column.addWidget(plain_label(value.text, wrap=True))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(body)
        close_button = QPushButton(t("Close"))
        close_button.clicked.connect(self.close)
        layout = QVBoxLayout(self)
        layout.addWidget(scroll, 1)
        layout.addWidget(close_button, 0, Qt.AlignmentFlag.AlignRight)


class HelpButton(QToolButton):
    """A small "?" that opens the card of `key`. `language` is asked at every click, so a
    change in Settings is followed without rebuilding the page."""

    def __init__(
        self, key: str, language: Callable[[], str], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._key = key
        self._base_key = key
        self._language = language
        self.dialog: HelpCardDialog | None = None
        self._token = 0
        self.setText("?")
        self.setAccessibleName(t("Explain this option"))
        self.setToolTip(t(_BUTTON_TIP))
        self.setAutoRaise(True)
        self.clicked.connect(self.open_card)

    def set_key(self, key: str) -> None:
        """Explain another option from now on (a field whose meaning follows a choice)."""
        self._key = key

    def key(self) -> str:
        return self._key

    def base_key(self) -> str:
        """The key the button was made with, whatever `set_key` changed since."""
        return self._base_key

    def view(self) -> CardView:
        return card_view(self._language(), self._key)

    def open_card(self) -> None:
        previous, self.dialog = self.dialog, None
        if previous is not None and shiboken6.isValid(previous):  # its window may be gone
            previous.close()
        owner = self.window()
        # Not a child of the button itself (a button that is its own window): that crashes Qt.
        dialog = HelpCardDialog(self.view(), None if owner is self else owner)
        token = id(dialog)
        dialog.finished.connect(lambda _result: self._forget_dialog(token))
        self.dialog = dialog
        self._token = token
        dialog.show()

    def _forget_dialog(self, token: int) -> None:
        if token == self._token:  # not the dialog of a later click
            self.dialog = None
