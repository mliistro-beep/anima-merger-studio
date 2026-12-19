"""The icon of the app: the same SVG file the menu entry shows (`bootstrap.menu_entry`, M5f1)."""

from pathlib import Path

from PySide6.QtGui import QIcon

ICON_PATH = Path(__file__).parent / "assets" / "app-icon.svg"


def app_icon() -> QIcon:
    return QIcon(str(ICON_PATH))
