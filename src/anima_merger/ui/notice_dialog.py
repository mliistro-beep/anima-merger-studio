"""The notice "Before you start", shown before the window until the user accepts it (M5r8b).

Accept saves the version of the text in the settings (`about.notice.accept_notice`) and opens
the app; Exit closes it without writing anything. A settings file that cannot be read or
written keeps the notice open with what is wrong: the user can fix the file, or exit.
"""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from anima_merger.about.notice import accept_notice, notice_accepted, notice_text
from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import current_language, t
from anima_merger.runtime.settings import UnsupportedSettingsVersion
from anima_merger.ui.interrupt import install_interrupt_handler
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.styles import ERROR_STYLE

_WIDTH = 720
_HEIGHT = 640


class NoticeDialog(QDialog):
    def __init__(self, settings_path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._settings_path = settings_path
        self.setWindowTitle(t("Before you start"))
        self.resize(_WIDTH, _HEIGHT)
        self.text_view = QTextBrowser()
        self.text_view.setOpenExternalLinks(True)
        self.text_view.setMarkdown(notice_text(current_language()))
        self.error_label = plain_label("", wrap=True)
        self.error_label.setStyleSheet(ERROR_STYLE)
        self.error_label.setAccessibleName(t("Problem"))
        self.error_label.hide()
        self.accept_button = QPushButton(t("Accept"))
        self.accept_button.setDefault(True)
        self.accept_button.clicked.connect(self._accept)
        self.exit_button = QPushButton(t("Exit"))
        self.exit_button.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addWidget(HelpButton("app.limit.notice", current_language))
        buttons.addStretch(1)
        buttons.addWidget(self.exit_button)
        buttons.addWidget(self.accept_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.text_view, 1)
        layout.addWidget(self.error_label)
        layout.addLayout(buttons)

    def _accept(self) -> None:
        try:
            accept_notice(self._settings_path)
        except UnsupportedSettingsVersion as exc:
            self._say(
                t(
                    "Your choice could not be saved: {reason}. Start the newer version of the app "
                    "that wrote it, or press Exit; do not remove the file, it holds your "
                    "settings.",
                    reason=str(exc),
                )
            )
            return
        except (AnimaMergerError, OSError) as exc:
            self._say(
                t(
                    "Your choice could not be saved: {reason}. Fix or remove the settings file "
                    "({path}) and press Accept again, or press Exit.",
                    reason=str(exc),
                    path=str(self._settings_path),
                )
            )
            return
        self.accept()

    def _say(self, text: str) -> None:
        self.error_label.setText(text)
        self.error_label.show()


def run_notice(dialog: NoticeDialog) -> int:
    """Show the notice until it is answered; Ctrl+C in the terminal answers Exit (the handler
    of the window is installed only after the notice)."""
    timer = install_interrupt_handler(dialog.reject)
    try:
        return dialog.exec()
    finally:
        timer.stop()


def ensure_notice(settings_path: Path, *, run: Callable[[NoticeDialog], int] = run_notice) -> bool:
    """True when the app may open: the notice was accepted before, or now."""
    if notice_accepted(settings_path):
        return True
    dialog = NoticeDialog(settings_path)
    try:
        return run(dialog) == QDialog.DialogCode.Accepted
    finally:
        dialog.deleteLater()
