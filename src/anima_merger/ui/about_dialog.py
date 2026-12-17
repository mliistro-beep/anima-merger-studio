"""Information: version, author and the notice, the full license and the credits (M5r8b)."""

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QPlainTextEdit,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

import anima_merger
from anima_merger.about.notice import (
    APP_NAME,
    AUTHOR,
    LICENSE_NAME,
    credits_text,
    license_text,
    notice_text,
)
from anima_merger.i18n import current_language, t
from anima_merger.ui.widgets.help_card import HelpButton

_WIDTH = 760
_HEIGHT = 640


def _browser(markdown: str) -> QTextBrowser:
    view = QTextBrowser()
    view.setOpenExternalLinks(True)
    view.setMarkdown(markdown)
    return view


def _info_markdown() -> str:
    head = "\n\n".join(
        (
            f"# {APP_NAME} {anima_merger.__version__}",
            t("Author: {author}", author=AUTHOR),
            t(
                "License: {name}. Free software, without any warranty: see the tab License.",
                name=LICENSE_NAME,
            ),
        )
    )
    return f"{head}\n\n---\n\n{notice_text(current_language())}"


class AboutDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("Information"))
        self.resize(_WIDTH, _HEIGHT)
        self.info_view = _browser(_info_markdown())
        self.license_view = QPlainTextEdit(license_text())
        self.license_view.setReadOnly(True)
        self.license_view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.credits_view = _browser(credits_text())
        self.tabs = QTabWidget()
        self.tabs.addTab(self.info_view, t("Information"))
        self.tabs.addTab(self.license_view, t("License"))
        self.tabs.addTab(self.credits_view, t("Credits"))
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.close)
        bottom = QHBoxLayout()
        bottom.addWidget(HelpButton("app.limit.about", current_language))
        bottom.addStretch(1)
        bottom.addWidget(close)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs, 1)
        layout.addLayout(bottom)
