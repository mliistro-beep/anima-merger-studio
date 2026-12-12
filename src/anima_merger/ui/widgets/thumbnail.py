"""A small image of a picture file, read with limits, shared by the Library and the History.

PNG decoding does not shrink: a picture larger than `MAX_THUMBNAIL_PIXELS`, or a file larger than
`MAX_THUMBNAIL_BYTES`, is not decoded at all. `thumbnail_image` gives a `QImage`, which may be
made off the window's thread (a `QPixmap` may not): the caller turns it into a pixmap on the
window's thread. A file that cannot be read gives None, and nothing is kept: asking again reads
it again (it may have been half written the first time).
"""

from pathlib import Path
from typing import Final

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QImageReader

MAX_THUMBNAIL_PIXELS: Final = 24_000_000
MAX_THUMBNAIL_BYTES: Final = 64_000_000


def thumbnail_image(path: Path, side: int) -> QImage | None:
    """The picture at `path` scaled to fit in `side` x `side`, or None when it cannot be read
    now or is too large to decode."""
    try:
        if path.stat().st_size > MAX_THUMBNAIL_BYTES:
            return None
    except OSError:
        return None
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid() and size.width() * size.height() > MAX_THUMBNAIL_PIXELS:
        return None
    if size.isValid():
        reader.setScaledSize(size.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatio))
    image = reader.read()
    return None if image.isNull() else image
