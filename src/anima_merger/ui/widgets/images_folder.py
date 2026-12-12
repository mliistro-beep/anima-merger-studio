"""The folder of the images in plain sight: the line of the Preview page (`ImagesFolderBar`) and
the part of the Settings page under its field (`ImagesFolderBox`). Both read the folder off the
window's thread, again each time they are shown (the disk may be slow or not answer); nothing
is made, moved or deleted.
"""

import os
import sys
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QShowEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from anima_merger.i18n import N_, t
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label, plain_tooltip
from anima_merger.ui.widgets.styles import WARNING_STYLE
from anima_merger.viewmodel.images_folder import (
    FolderState,
    FolderUsage,
    ImagesPlace,
    explained_risk,
    in_use_text,
    is_pending,
    old_text,
    pending_text,
    read_folder_state,
    read_images_place,
    read_space,
    risk_text,
    target_folder,
    target_text,
    typed_folder,
    unsaved_text,
    usage_text,
)

type OpenUrl = Callable[[QUrl], object]
HELP_KEY = "setup.limit.images-folder"
_NOT_MADE_TIP = N_("The folder is not there yet: it is made with the first image.")
_MISSING_TIP = N_(
    "The folder of this file is not there: make it, or choose a file in another folder."
)
_UNKNOWN_TIP = N_("The folder could not be checked yet: the disk may be slow or not answer.")
_CHECK_DELAY_MS = 200  # after the last key: not one read of the disk for each letter


class _FolderCheck(QObject):
    """Whether a folder is there and its risk, read in the background; the latest one counts."""

    checked = Signal()

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self.folder: Path | None = None
        self.state: FolderState | None = None  # None until it is known
        self._delay = QTimer(self)
        self._delay.setSingleShot(True)
        self._delay.setInterval(_CHECK_DELAY_MS)
        self._delay.timeout.connect(self._read)
        self._reader = BackgroundCall(self)
        self._reader.done.connect(self._on_read)

    def look_at(self, folder: Path | None, *, again: bool = False) -> None:
        if folder == self.folder and not again:
            return
        if folder != self.folder:
            self.state = None
        self.folder = folder
        self._reader.forget()
        self._delay.stop()
        if folder is not None:
            self._delay.start()

    def is_reading(self) -> bool:
        return self._delay.isActive() or self._reader.is_running()

    def exists(self) -> bool:
        return self.state is not None and self.state.exists

    def risk(self) -> str:
        """By the name alone until the disk has answered."""
        if self.folder is None:
            return ""
        if self.state is None:
            return risk_text(self.folder, sys.platform, os.environ, Path.home())
        return explained_risk(self.folder, self.state.risk)

    def _read(self) -> None:
        folder = self.folder
        if folder is not None:
            self._reader.start(
                lambda: read_folder_state(folder, sys.platform, os.environ, Path.home())
            )

    def _on_read(self, result: object) -> None:
        # A folder that cannot be read is like one that is not known: only its name counts.
        self.state = result if isinstance(result, FolderState) else None
        self.checked.emit()


def _open_in_files(open_url: OpenUrl, folder: Path | None, problem: QLabel) -> None:
    if folder is None:
        return
    failed = open_url(QUrl.fromLocalFile(str(folder))) is False
    text = t(
        "The folder {path} could not be opened: check that it is still there, or open it from "
        "your file manager.",
        path=repr(str(folder)),
    )
    problem.setText(text if failed else "")
    problem.setVisible(failed)


def _warning_label() -> QLabel:
    label = plain_label(wrap=True)
    label.setStyleSheet(WARNING_STYLE)
    label.setVisible(False)
    return label


def _show_open(button: QPushButton, folder: Path | None, *, exists: bool, missing: str) -> None:
    button.setEnabled(exists)
    if folder is None:
        button.setToolTip("")
    elif exists:
        text = t("Opens {path} in your file manager.", path=repr(str(folder)))
        button.setToolTip(plain_tooltip(text))
    else:
        button.setToolTip(missing)


class ImagesFolderBar(QWidget):
    """`The images go to: ...`, with Open the folder and Change... (the Settings page)."""

    def __init__(
        self,
        language: Callable[[], str],
        open_url: OpenUrl,
        change: Callable[[], object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._open_url = open_url
        self._place: ImagesPlace | None = None
        self._out = ""
        self._check = _FolderCheck(self)
        self._check.checked.connect(self._show)
        self._reader = BackgroundCall(self)
        self._reader.done.connect(self._on_read)
        self.label = plain_label(wrap=True)
        self.open_button = QPushButton(t("Open the folder"))
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self._open)
        self.change_button = QPushButton(t("Change..."))
        self.change_button.setToolTip(t("Go to the Images folder of the Settings page."))
        self.change_button.clicked.connect(lambda: change())
        self.risk_label = _warning_label()
        self.problem_label = _warning_label()
        self.pending_label = _warning_label()
        row = QHBoxLayout()
        row.addWidget(self.label, 1)
        row.addWidget(self.open_button)
        row.addWidget(self.change_button)
        row.addWidget(HelpButton(HELP_KEY, language))
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(row)
        column.addWidget(self.pending_label)
        column.addWidget(self.risk_label)
        column.addWidget(self.problem_label)
        self._show()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt's name
        super().showEvent(event)
        self.refresh()

    def refresh(self) -> None:
        self._reader.start(read_images_place)

    def is_reading(self) -> bool:
        return self._reader.is_running() or self._check.is_reading()

    def set_unsaved(self, text: str) -> None:
        """What the Settings page says of its field: a choice not saved is not used."""
        self.pending_label.setText(text)
        self.pending_label.setVisible(bool(text))

    def set_out(self, out: str) -> None:
        """The image file chosen by hand ("" for none, or for a run with a folder)."""
        if out != self._out:
            self._out = out
            self._check.look_at(target_folder(self._place, out))
            self.problem_label.setVisible(False)
            self._show()

    def _on_read(self, result: object) -> None:
        if isinstance(result, ImagesPlace):
            self._place = result
        else:
            self._place = ImagesPlace(None, chosen=False, old=None, problem=str(result))
        self._check.look_at(target_folder(self._place, self._out), again=True)
        self.problem_label.setVisible(False)
        self._show()

    def _show(self) -> None:
        folder = target_folder(self._place, self._out)
        self.label.setText(target_text(self._place, self._out))
        # A file chosen by hand must be in a folder that is there: Start checks it too.
        missing = t(_MISSING_TIP) if self._out.strip() else t(_NOT_MADE_TIP)
        if self._check.state is None:
            missing = t(_UNKNOWN_TIP)
        _show_open(self.open_button, folder, exists=self._check.exists(), missing=missing)
        risk = self._check.risk()
        self.risk_label.setText(risk)
        self.risk_label.setVisible(bool(risk))

    def _open(self) -> None:
        folder = target_folder(self._place, self._out)
        _open_in_files(self._open_url, folder, self.problem_label)


class ImagesFolderBox(QWidget):
    """Under the field of the Settings page: the folder in use, its space, the old one."""

    unsaved = Signal(str)  # what the Preview says of a choice that is not saved ("": it is)

    def __init__(self, language: Callable[[], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._open_url: OpenUrl = QDesktopServices.openUrl
        self._place: ImagesPlace | None = None
        self._typed = ""
        self._saved: Path | None = None
        self._refused = False
        self._check = _FolderCheck(self)
        self._check.checked.connect(self._show_risk)
        self._reader = BackgroundCall(self)
        self._reader.done.connect(self._on_read)
        self._counter = BackgroundCall(self)  # after the folder is known: it may take long
        self._counter.done.connect(self._on_counted)
        self.in_use_label = plain_label(wrap=True)
        self.usage_label = plain_label(wrap=True)
        self.risk_label = _warning_label()
        self.problem_label = _warning_label()
        self.pending_label = _warning_label()
        self.old_label = plain_label(wrap=True)
        self.open_button = QPushButton(t("Open the folder"))
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(lambda: self._open(self._folder()))
        self.old_button = QPushButton(t("Open the old folder"))
        self.old_button.setToolTip(
            t(
                "Opens the folder with the images made before in your file manager, so that you "
                "can look at them, move them or delete them yourself."
            )
        )
        self.old_button.clicked.connect(
            lambda: self._open(None if self._place is None else self._place.old)
        )
        row = QHBoxLayout()
        row.addWidget(self.in_use_label, 1)
        row.addWidget(self.open_button)
        row.addWidget(HelpButton(HELP_KEY, language))
        old_row = QHBoxLayout()
        old_row.addWidget(self.old_label, 1)
        old_row.addWidget(self.old_button)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.pending_label)
        column.addLayout(row)
        column.addWidget(self.usage_label)
        column.addWidget(self.risk_label)
        column.addLayout(old_row)
        column.addWidget(self.problem_label)
        self._show(None)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt's name
        super().showEvent(event)
        self.refresh()

    def refresh(self) -> None:
        self._counter.forget()
        self._reader.start(read_images_place)

    def is_reading(self) -> bool:
        calls = (self._reader, self._counter)
        return any(call.is_running() for call in calls) or self._check.is_reading()

    def set_typed(self, text: str) -> None:
        """The folder written in the field, saved or not: the warning is about that one."""
        self._typed = text.strip()
        self._refused = False
        self._check.look_at(typed_folder(self._place, self._typed))
        self._show_risk()
        self._show_pending()

    def set_saved(self, folder: Path | None) -> None:
        """The folder the settings file holds."""
        if folder != self._saved:
            self._place = None  # the folder in use is another one now: it is read again
            self._show(None)
        self._saved = folder
        self._refused = False
        self._show_pending()

    def set_refused(self) -> None:
        """The choice of the field was tried and cannot be saved."""
        self._refused = True
        self._show_pending()

    def _show_pending(self) -> None:
        pending = is_pending(self._typed, self._saved)
        refused = self._refused
        self.pending_label.setText(pending_text(self._place, refused=refused) if pending else "")
        self.pending_label.setVisible(pending)
        self.unsaved.emit(unsaved_text(self._typed, refused=refused) if pending else "")

    def _folder(self) -> Path | None:
        return None if self._place is None else self._place.folder

    def _on_read(self, result: object) -> None:
        if isinstance(result, ImagesPlace):
            place = result
            self._counter.start(lambda: read_space(place))
        else:
            place = ImagesPlace(None, chosen=False, old=None, problem=str(result))
        self._place = place
        self._check.look_at(typed_folder(place, self._typed), again=True)
        self.problem_label.setVisible(False)
        self._show(None)

    def _on_counted(self, result: object) -> None:
        self._show(result if isinstance(result, FolderUsage) else None)

    def _show(self, usage: FolderUsage | None) -> None:
        place = self._place
        self.in_use_label.setText("" if place is None else in_use_text(place))
        self.usage_label.setText(usage_text(usage))
        self.usage_label.setVisible(usage is not None)
        exists = place is not None and place.exists
        _show_open(self.open_button, self._folder(), exists=exists, missing=t(_NOT_MADE_TIP))
        old = "" if place is None else old_text(place)
        self.old_label.setText(old)
        self.old_label.setVisible(bool(old))
        self.old_button.setVisible(bool(old))
        self._show_risk()
        self._show_pending()

    def _show_risk(self) -> None:
        risk = self._check.risk()
        self.risk_label.setText(risk)
        self.risk_label.setVisible(bool(risk))

    def _open(self, folder: Path | None) -> None:
        _open_in_files(self._open_url, folder, self.problem_label)
