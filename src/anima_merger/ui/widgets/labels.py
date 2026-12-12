"""Labels that show text as it is: file names, messages and job names are data, not markup."""

import html

from PySide6.QtCore import Qt
from PySide6.QtGui import Qt as GuiQt
from PySide6.QtWidgets import QLabel, QWidget


def plain_label(
    text: str = "", *, bold: bool = False, wrap: bool = False, parent: QWidget | None = None
) -> QLabel:
    """A label whose text is never read as HTML (`<b>x</b>` is shown as typed); a title is
    made bold with the font, not with markup."""
    label = QLabel(text, parent)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(wrap)
    if bold:
        font = label.font()
        font.setBold(True)
        label.setFont(font)
    return label


def plain_tooltip(text: str) -> str:
    """`text` for `setToolTip`, which has no plain format: a text Qt would read as HTML is
    escaped, so that it is shown as typed."""
    if not GuiQt.mightBeRichText(text):
        return text
    return f'<p style="white-space: pre-wrap">{html.escape(text)}</p>'
