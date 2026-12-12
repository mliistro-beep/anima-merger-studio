"""The icon of the app, drawn from text (a real icon file comes with the packaging, M5)."""

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap

ICON_TEXT = "AM"
_SIZE = 64
_BACKGROUND = "#3b4a8c"


def app_icon() -> QIcon:
    pixmap = QPixmap(_SIZE, _SIZE)
    pixmap.fill(QColor(_BACKGROUND))
    painter = QPainter(pixmap)
    painter.setPen(QColor("white"))
    font = QFont()
    font.setBold(True)
    font.setPixelSize(_SIZE // 2)
    painter.setFont(font)
    painter.drawText(QRect(0, 0, _SIZE, _SIZE), Qt.AlignmentFlag.AlignCenter, ICON_TEXT)
    painter.end()
    return QIcon(pixmap)
