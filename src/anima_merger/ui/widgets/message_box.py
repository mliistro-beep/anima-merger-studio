"""Message boxes that show their text as it is: a file name in a question is data, not markup.

`QMessageBox.question` and `information` guess the format, so a file named `<b>x</b>` would be
shown in bold, and an `<img>` in a name would be looked for on disk.
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox, QWidget


def _plain_box(parent: QWidget, title: str, text: str, icon: QMessageBox.Icon) -> QMessageBox:
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(icon)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(text)
    return box


def ask_yes_no(parent: QWidget, title: str, text: str) -> bool:
    """A question with Yes and No: True for Yes."""
    box = _plain_box(parent, title, text, QMessageBox.Icon.Question)
    box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
    answer = box.exec()
    box.deleteLater()
    return answer == QMessageBox.StandardButton.Yes


def tell(parent: QWidget, title: str, text: str) -> None:
    """A notice with OK."""
    box = _plain_box(parent, title, text, QMessageBox.Icon.Information)
    box.exec()
    box.deleteLater()
