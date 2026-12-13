"""The Recent button of a model field, and the box of the Settings page that empties the list.

The menu is filled each time it opens, from the list on disk (`runtime.recent_files`). Whether
the files are still there is looked at off the window's thread, so a disk that does not answer
cannot freeze the menu: the missing ones are turned off when the answer comes. A failure to read
or write the list never stops the field: the menu says it the next time it opens.
"""

from collections.abc import Callable
from functools import partial
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QHBoxLayout, QMenu, QPushButton, QVBoxLayout, QWidget

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import N_, t
from anima_merger.runtime.recent_files import (
    RecentKind,
    clear_recent,
    load_recent,
    recent_files_path,
    remember_file,
)
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label, plain_tooltip
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.model_summary import Expect
from anima_merger.viewmodel.recent_menu import entry_label, missing_files, sections

HELP_KEY = "setup.limit.recent-files"
_TIP = N_(
    "The last files chosen in the fields of this kind: the last 10 checkpoints and the last 10 "
    "LoRAs. The list stays on this computer."
)
_GONE_TIP = N_(
    "{path}: this file is not there now. It was moved, renamed or deleted, or its disk is not "
    "connected. Choose it again with Browse."
)


class RecentButton(QPushButton):
    chosen = Signal(str)  # a file of the menu

    def __init__(
        self, settings_path: Path, expect: Expect, label: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(t("Recent"), parent)
        self._path = recent_files_path(settings_path)
        self._expect: Expect = expect
        self._problem = ""  # why the list could not be written, until it can
        self._files: dict[Path, QAction] = {}
        self._check = BackgroundCall(self)
        self._check.done.connect(self._turn_off_missing)
        self.setAccessibleName(t("Recent files for {label}", label=label))
        self.setToolTip(t(_TIP))
        self.files_menu = QMenu(self)
        self.files_menu.setToolTipsVisible(True)
        self.files_menu.aboutToShow.connect(self.fill)
        self.setMenu(self.files_menu)

    def remember(self, kind: RecentKind, file: Path) -> None:
        """Put a file the user chose first in the list."""
        self._attempt(lambda: remember_file(self._path, kind, file))

    def is_checking(self) -> bool:
        """Whether the files of the menu are still being looked for."""
        return self._check.is_running()

    def fill(self) -> None:
        """Build the menu from the list as it is on disk now."""
        self.files_menu.clear()
        self._files = {}
        problem = self._problem
        try:
            found = sections(load_recent(self._path), self._expect)
        except AnimaMergerError as exc:
            found, problem = (), str(exc)
        for section in found:
            if self._expect == "any":
                self._add_line(section.title)
            for path in section.paths:
                action = self.files_menu.addAction(entry_label(path))
                action.setToolTip(plain_tooltip(str(path)))
                action.triggered.connect(partial(self._choose, str(path)))
                self._files[path] = action
        if problem:
            self._add_line(
                t("The list could not be read or saved (point here to see why)"), problem
            )
        elif not found:
            self._add_line(t("No recent file yet"))
        if found or problem:
            self.files_menu.addSeparator()
            clear = self.files_menu.addAction(t("Clear the recent files (checkpoints and LoRAs)"))
            clear.setToolTip(t("Empties the list only: no file is deleted."))
            clear.triggered.connect(self._clear)
        paths = tuple(self._files)
        self._check.start(lambda: missing_files(paths))

    def _add_line(self, text: str, tip: str = "") -> None:
        """A line that only says something."""
        line = self.files_menu.addAction(text)
        line.setToolTip(plain_tooltip(tip or text))
        line.setEnabled(False)

    def _turn_off_missing(self, missing: object) -> None:
        if not isinstance(missing, frozenset):
            return  # not known: a file that is gone is told by the field when it is chosen
        for path, action in self._files.items():
            if path in missing:
                action.setText(t("{file} - not there now", file=action.text()))
                action.setToolTip(plain_tooltip(t(_GONE_TIP, path=repr(str(path)))))
                action.setEnabled(False)

    def _choose(self, path: str, _checked: bool = False) -> None:
        self.chosen.emit(path)

    def _clear(self) -> None:
        self._attempt(lambda: clear_recent(self._path))

    def _attempt(self, write: Callable[[], None]) -> None:
        try:
            write()
        except AnimaMergerError as exc:
            self._problem = str(exc)
            return
        self._problem = ""


class RecentFilesBox(QWidget):
    """The part of the Settings page that empties the list."""

    def __init__(
        self, settings_path: Path, language: Callable[[], str], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._path = recent_files_path(settings_path)
        self.clear_button = QPushButton(t("Clear the recent files"))
        self.clear_button.setToolTip(
            t(
                "Empties the list of the Recent buttons, for checkpoints and LoRAs. No file is "
                "deleted."
            )
        )
        self.clear_button.clicked.connect(self._clear)
        self.message_label = plain_label(wrap=True)
        title = QHBoxLayout()
        title.addWidget(plain_label(t("Recent files"), bold=True), 1)
        title.addWidget(HelpButton(HELP_KEY, language))
        row = QHBoxLayout()
        row.addWidget(self.clear_button)
        row.addWidget(self.message_label, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(title)
        layout.addLayout(row)

    def _clear(self) -> None:
        try:
            clear_recent(self._path)
        except AnimaMergerError as exc:
            self.message_label.setStyleSheet(ERROR_STYLE)
            self.message_label.setText(str(exc))
            return
        self.message_label.setStyleSheet("")
        self.message_label.setText(t("The list is empty. No file was deleted."))
