"""The detail of the selected History entry: its text, the picture it made, Open the folder,
Copy the command, Load into the page or Resume when the entry offers them, and Use in the
Preview when it has a picture.

Load into the page, Resume and Use in the Preview are signals: the page does the work. The page
gives a `HistoryDetail` (made off the window's thread) and, later, the picture as a `QImage`
(read off the thread too, within the limits of `thumbnail_image`). The texts come from the
journal: the label shows them as plain text, never as markup.
"""

from collections.abc import Callable
from typing import Final

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication, QImage, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from anima_merger.i18n import t
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.history_detail import HistoryDetail, detail_lines
from anima_merger.viewmodel.history_resume import GridResume, page_of, resume_title

PICTURE_SIDE: Final = 256

type OpenUrl = Callable[[QUrl], object]


class HistoryDetailView(QWidget):
    load_clicked = Signal()
    resume_clicked = Signal()
    picture_clicked = Signal()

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
        self.load_button = QPushButton(t("Load into the page"))
        self.load_button.clicked.connect(self.load_clicked.emit)
        self.resume_button = QPushButton(t("Resume the grid"))
        self.resume_button.clicked.connect(self.resume_clicked.emit)
        again = QHBoxLayout()
        again.addWidget(self.load_button)
        again.addWidget(self.resume_button)
        again.addStretch(1)
        again.addWidget(HelpButton("history.limit.again", language))
        self.picture_button = QPushButton(t("Use in the Preview"))
        self.picture_button.setToolTip(
            t(
                "Fill the Preview page with the settings of this picture: prompt, models, size "
                "and the other values it holds. Nothing starts."
            )
        )
        self.picture_button.clicked.connect(self.picture_clicked.emit)
        picture_row = QHBoxLayout()
        picture_row.addWidget(self.picture_button)
        picture_row.addStretch(1)
        picture_row.addWidget(HelpButton("generate.limit.from-png", language))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.text_label)
        layout.addWidget(self.picture_label)
        layout.addLayout(buttons)
        layout.addLayout(again)
        layout.addLayout(picture_row)
        layout.addStretch(1)
        self.show_detail(None)

    def show_detail(self, detail: HistoryDetail | None) -> None:
        """Show `detail` (None: nothing selected); the picture comes with `show_picture`."""
        self._detail = detail
        self.text_label.setText("" if detail is None else "\n".join(detail_lines(detail)))
        self.show_picture(None)
        self._show_load(detail)
        self._show_resume(detail)
        self.picture_button.setEnabled(detail is not None and detail.picture is not None)
        self.open_button.setEnabled(detail is not None and detail.folder is not None)
        self.copy_button.setEnabled(detail is not None and detail.copyable is not None)
        if detail is not None and detail.entry.origin == "added":
            self.copy_button.setToolTip(
                t("This entry was added from a file: no command ran, so there is none to copy.")
            )
        elif detail is not None and detail.copyable is None:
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

    def detail(self) -> HistoryDetail | None:
        return self._detail

    def _show_load(self, detail: HistoryDetail | None) -> None:
        loadable = detail is not None and page_of(detail.entry.command) is not None
        self.load_button.setVisible(loadable)
        self.load_button.setEnabled(loadable and detail is not None and detail.load is not None)
        if detail is not None and detail.load is None:
            self.load_button.setToolTip(
                t(
                    "None of the models this operation wrote is there any more, so there is "
                    "nothing to load."
                )
            )
        else:
            self.load_button.setToolTip(
                t(
                    "Show the page of this operation with the choices stored in the model it "
                    "wrote, as Load recipe... does. Nothing starts."
                )
            )

    def _show_resume(self, detail: HistoryDetail | None) -> None:
        resume = None if detail is None else detail.resume
        self.resume_button.setVisible(resume is not None)
        self.resume_button.setEnabled(isinstance(resume, GridResume))
        if detail is None or resume is None:
            return
        self.resume_button.setText(resume_title(detail.entry.command))
        self.resume_button.setToolTip(
            resume
            if isinstance(resume, str)
            else t("Queue the same run in the same folder: only the missing images are made.")
        )

    def mark_queued(self) -> None:
        """The run of the entry shown is in the Queue: Resume is off until another entry is
        shown."""
        self.resume_button.setEnabled(False)
        self.resume_button.setToolTip(t("This run was put in the Queue: follow it there."))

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
