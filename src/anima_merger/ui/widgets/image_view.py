"""An image file shown scaled to the width it has, never above its own size.

The image is read once, when `show_image` is called after the job that wrote it has ended (the
file is complete then: the script writes a `.partial` file and renames it). A file that cannot be
read shows a sentence instead, and the failed read is not kept: showing the same path again reads
it again.
"""

from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPixmap, QResizeEvent
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from anima_merger.i18n import t
from anima_merger.ui.widgets.labels import plain_label

MAX_SHOWN_HEIGHT = 720  # pixels: a tall image is scaled down to stay on the screen


class ImageView(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap = QPixmap()
        self.picture = QLabel()
        self.picture.setTextFormat(Qt.TextFormat.PlainText)  # it shows a picture, never markup
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.picture.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.picture.setAccessibleName(t("The image that was made"))
        self.message_label = plain_label(wrap=True)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.picture)
        column.addWidget(self.message_label)
        self.show_image(None)

    def has_image(self) -> bool:
        return not self._pixmap.isNull()

    def shown_size(self) -> QSize:
        """The size the image is drawn at now (empty without an image)."""
        pixmap = self.picture.pixmap()
        return QSize() if pixmap.isNull() else pixmap.size()

    def show_image(self, path: Path | None) -> bool:
        """Show the image at `path` (None: nothing); False when the file cannot be read."""
        self._pixmap = QPixmap() if path is None else QPixmap(str(path))
        if path is not None and self._pixmap.isNull():
            self.message_label.setText(
                t(
                    "The image was written but cannot be shown here: {path}. Open it with "
                    "another program.",
                    path=path,
                )
            )
        else:
            self.message_label.clear()
        self.message_label.setVisible(bool(self.message_label.text()))
        self.picture.setVisible(self.has_image())
        self._scale()
        return path is None or self.has_image()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt's name
        super().resizeEvent(event)
        self._scale()

    def _scale(self) -> None:
        if not self.has_image():
            self.picture.clear()
            return
        width = max(1, min(self.width(), self._pixmap.width()))
        height = min(MAX_SHOWN_HEIGHT, self._pixmap.height())
        scaled = self._pixmap.scaled(
            width,
            height,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.picture.setPixmap(scaled)
