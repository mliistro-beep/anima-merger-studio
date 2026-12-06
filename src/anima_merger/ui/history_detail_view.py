"""The detail of the selected History entry: its text, the picture it made, Open the folder and
Copy the command.

The page gives a `HistoryDetail` (made off the window's thread) and, later, the picture as a
`QImage` (read off the thread too, within the limits of `thumbnail_image`). The texts come from
the journal: the label shows them as plain text, never as markup.
"""

from collections.abc import Callable
from typing import Final

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication, QImage, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from anima_merger.i18n import t
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.history_detail import HistoryDetail, detail_lines

PICTURE_SIDE: Final = 256

type OpenUrl = Callable[[QUrl], object]


class HistoryDetailView(QWidget):
    def __init__(self, language: Callable[[], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.open_url: OpenUrl = QDesktopServices.openUrl
        self._detail: HistoryDetail | None = None
        self.text_label = plain_label(wrap=True)
        self.text_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.text_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.picture_label = QLabel()
        self.picture_label.setTextFormat(Qt.TextFormat.PlainText)
        self.picture_label.setAccessibleName(t("The first picture this operation made"))
        self.picture_label.setVisible(False)
        self.open_button = QPushButton(t("Open the folder"))
        self.open_button.setToolTip(
            t(
                "Open the folder of the first file written that is still there, else the folder "
                "the operation ran in."
            )
        )
        self.open_button.clicked.connect(self._open_folder)
        self.copy_button = QPushButton(t("Copy the command"))
        self.copy_button.clicked.connect(self._copy_command)
        buttons = QHBoxLayout()
        buttons.addWidget(self.open_button)
        buttons.addWidget(self.copy_button)
        buttons.addStretch(1)
        buttons.addWidget(HelpButton("history.limit.files", language))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.text_label)
        layout.addWidget(self.picture_label)
        layout.addLayout(buttons)
        layout.addStretch(1)
        self.show_detail(None)

    def show_detail(self, detail: HistoryDetail | None) -> None:
        """Show `detail` (None: nothing selected); the picture comes with `show_picture`."""
        self._detail = detail
        self.text_label.setText("" if detail is None else "\n".join(detail_lines(detail)))
        self.show_picture(None)
        self.open_button.setEnabled(detail is not None and detail.folder is not None)
        self.copy_button.setEnabled(detail is not None and detail.copyable is not None)
        if detail is not None and detail.copyable is None:
            self.copy_button.setToolTip(
                t(
                    "This command line has characters that are not safe to paste into a "
                    "terminal (control or invisible ones), so it is not copied."
                )
            )
        else:
            self.copy_button.setToolTip(
                t("Copy the command line, to run the same operation again in a terminal.")
            )

    def show_picture(self, image: QImage | None) -> None:
        if image is None or image.isNull():
            self.picture_label.clear()
            self.picture_label.setVisible(False)
            return
        self.picture_label.setPixmap(QPixmap.fromImage(image))
        self.picture_label.setVisible(True)

    def has_picture(self) -> bool:
        pixmap = self.picture_label.pixmap()
        return self.picture_label.isVisible() and not pixmap.isNull()

    def _open_folder(self) -> None:
        if self._detail is not None and self._detail.folder is not None:
            self.open_url(QUrl.fromLocalFile(str(self._detail.folder)))

    def _copy_command(self) -> None:
        if self._detail is not None and self._detail.copyable is not None:
            QGuiApplication.clipboard().setText(self._detail.copyable)
