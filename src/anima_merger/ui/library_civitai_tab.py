"""The Civitai tab of the Library detail: what Civitai said about the selected epoch.

The page fills it (`show_view`) and runs the searches: `look_up_clicked(refresh)` for the
selected epoch, `look_up_all_clicked()` for the whole Library, `use_words_clicked(words)` to make
the trigger words of Civitai those of the training. The page of the model opens in the browser
(`open_url`, the tests give their own); its address is built by the app from the numbers of the
model, never taken from the answer. Texts from Civitai are shown as plain text.
"""

from collections.abc import Callable

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from anima_merger.i18n import t
from anima_merger.ui.library_tables import detail_table, fill_rows
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.library_civitai import CivitaiView

type OpenUrl = Callable[[QUrl], object]


class LibraryCivitaiTab(QWidget):
    look_up_clicked = Signal(bool)  # ask again even when an answer is kept
    look_up_all_clicked = Signal()
    use_words_clicked = Signal(object)  # tuple[str, ...]

    def __init__(
        self,
        language: Callable[[], str],
        *,
        open_url: OpenUrl = QDesktopServices.openUrl,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.open_url = open_url
        self.view = CivitaiView("")
        self.note_label = plain_label(wrap=True)
        self.table = detail_table((t("What"), t("Value"), t("Reliability")), stretch=1)
        self.look_up_button = QPushButton(t("Look up"))
        self.look_up_button.setToolTip(
            t(
                "Ask Civitai about the selected epoch, by its SHA-256, in the Queue. Only the "
                "SHA-256 is sent, to the sites chosen in Settings."
            )
        )
        self.again_button = QPushButton(t("Ask again"))
        self.again_button.setToolTip(
            t("Ask Civitai again about the selected epoch, even if an answer is kept.")
        )
        self.all_button = QPushButton(t("Look up the whole Library"))
        self.all_button.setToolTip(
            t(
                "Ask Civitai about every LoRA of the Library that has no answer yet, one request a "
                "second, in the Queue. Cancel keeps the answers received."
            )
        )
        self.open_button = QPushButton(t("Open the page"))
        self.open_button.setToolTip(t("Open the page of the model on Civitai in the browser."))
        self.words_button = QPushButton(t("Use these trigger words"))
        self.words_button.setToolTip(
            t(
                "Make the trigger words of Civitai the trigger words of this training (it asks "
                "first). Until then they are only shown."
            )
        )
        self.look_up_button.clicked.connect(lambda: self.look_up_clicked.emit(False))
        self.again_button.clicked.connect(lambda: self.look_up_clicked.emit(True))
        self.all_button.clicked.connect(self.look_up_all_clicked.emit)
        self.open_button.clicked.connect(self._open_page)
        self.words_button.clicked.connect(lambda: self.use_words_clicked.emit(self.view.words))
        # Short rows (this file; its answer; the whole Library): the tab stays narrow enough for
        # the Library's table to keep its columns and for the window to shrink to 700 px (M5r3).
        search = QHBoxLayout()
        search.addWidget(self.look_up_button)
        search.addWidget(self.again_button)
        search.addStretch(1)
        search.addWidget(HelpButton("library.limit.civitai", language))
        search.addWidget(HelpButton("library.limit.civitai-info", language))
        answer = QHBoxLayout()
        answer.addWidget(self.open_button)
        answer.addWidget(self.words_button)
        answer.addStretch(1)
        whole = QHBoxLayout()
        whole.addWidget(self.all_button)
        whole.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addWidget(self.note_label)
        layout.addWidget(self.table, 1)
        layout.addLayout(search)
        layout.addLayout(answer)
        layout.addLayout(whole)
        self.show_view(self.view, busy=False)

    def show_view(self, view: CivitaiView, *, busy: bool) -> None:
        """Show `view`; `busy` (a search, a scan or a save runs) keeps the buttons that start
        something disabled."""
        self.view = view
        self.note_label.setText(view.note)
        self.note_label.setVisible(bool(view.note))
        fill_rows(self.table, view.rows)
        searchable = view.can_search and not busy
        self.look_up_button.setEnabled(searchable and view.has_file and not view.answered)
        self.again_button.setEnabled(searchable and view.has_file and view.answered)
        self.all_button.setEnabled(searchable)
        self.open_button.setEnabled(view.url is not None)
        self.words_button.setEnabled(bool(view.words) and not busy)

    def _open_page(self) -> None:
        if self.view.url is not None:
            self.open_url(QUrl(self.view.url))
