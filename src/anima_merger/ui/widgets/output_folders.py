"""The output folders of the Settings page: one for checkpoints, one for LoRAs.

A folder chosen with Browse, or written and left (Enter or another field), is saved at once
(`viewmodel.output_folders`) and said with `folders_saved`. The note under a field, about a folder
that is not there or that loses files, reads the disk off the window's thread. A folder that
cannot be saved stays written in its field, with the reason under it, until it is corrected or
dropped with Reload.
"""

import os
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import N_, t
from anima_merger.runtime.settings import Settings
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.ui.widgets.styles import ERROR_STYLE, WARNING_STYLE
from anima_merger.viewmodel.output_folders import (
    OutputKind,
    folder_note,
    output_folder,
    save_output_folder,
)

HELP_KEY = "setup.limit.output-folders"
_LABELS = {
    OutputKind.CHECKPOINT: N_("Folder for new checkpoints"),
    OutputKind.LORA: N_("Folder for new LoRAs"),
}
_TIPS = {
    OutputKind.CHECKPOINT: N_(
        "Where Browse of the Output file opens for a checkpoint (Merge, Bake LoRA, Convert). "
        "Empty: the folder of the input file. Saved at once."
    ),
    OutputKind.LORA: N_(
        "Where Browse of the Output file opens for a LoRA (Merge LoRA, Resize LoRA, Extract "
        "LoRA, Fix conflict, Convert and remap). Empty: the folder of the input file, or the "
        "last folder used for Extract LoRA. Saved at once."
    ),
}


class OutputFoldersBox(QWidget):
    folders_saved = Signal(object)  # the Settings written

    def __init__(
        self,
        settings_path: Path,
        language: Callable[[], str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings_path = settings_path
        self._saved = Settings()
        self._refused: set[OutputKind] = set()  # the fields whose text could not be saved
        self.pickers: dict[OutputKind, PathPicker] = {}
        self.notes: dict[OutputKind, QLabel] = {}
        self._checks: dict[OutputKind, BackgroundCall] = {}
        form = QFormLayout()
        for kind in OutputKind:
            self._add_row(form, kind)
        self.message_label = plain_label(wrap=True)
        self.message_label.hide()
        title = QHBoxLayout()
        title.addWidget(plain_label(t("Where to save new models (optional)"), bold=True), 1)
        title.addWidget(HelpButton(HELP_KEY, language))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(title)
        layout.addLayout(form)
        layout.addWidget(self.message_label)

    def _add_row(self, form: QFormLayout, kind: OutputKind) -> None:
        picker = PathPicker(t(_LABELS[kind]), "folder", t("The folder of the input file"))
        picker.setToolTip(t(_TIPS[kind]))
        picker.path_changed.connect(partial(self._save, kind))
        note = plain_label(wrap=True)
        note.hide()
        check = BackgroundCall(self)
        check.done.connect(partial(self._show_note, kind))
        self.pickers[kind], self.notes[kind], self._checks[kind] = picker, note, check
        form.addRow(plain_label(t(_LABELS[kind])), picker)
        form.addRow("", note)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt's name
        super().showEvent(event)
        self._check_folders()

    def show_settings(self, settings: Settings) -> None:
        """Show the folders the settings file holds; a refused text stays with its reason."""
        self._saved = settings
        for kind, picker in self.pickers.items():
            if kind in self._refused:
                continue
            folder = output_folder(settings, kind)
            picker.set_path("" if folder is None else str(folder))
        self._say("")
        if self.isVisible():  # else they are checked when the page is shown
            self._check_folders()

    def drop_refused(self) -> None:
        """Forget the texts that could not be saved (Reload shows the saved folders again)."""
        for kind in self._refused:
            self._put_note(kind, "", WARNING_STYLE)
        self._refused.clear()

    def set_enabled(self, enabled: bool) -> None:
        for picker in self.pickers.values():
            picker.setEnabled(enabled)

    def _save(self, kind: OutputKind, text: str) -> None:
        folder = output_folder(self._saved, kind)
        if text.strip() == ("" if folder is None else str(folder)):
            if kind in self._refused:  # the saved one again: nothing is wrong any more
                self._refused.discard(kind)
                self._check_folder(kind)
            return
        try:
            saved = save_output_folder(self._settings_path, kind, text)
        except AnimaMergerError as exc:
            self._refused.add(kind)
            self._say("")
            self._put_note(kind, str(exc), ERROR_STYLE)
            return
        self._refused.discard(kind)
        self._saved = saved.settings
        now = saved.folder_of(kind)
        self.pickers[kind].set_path("" if now is None else str(now))
        self._say(
            t(
                "{folder}: choice removed, the folder of the input file is used.",
                folder=t(_LABELS[kind]),
            )
            if now is None
            else t("{folder}: saved.", folder=t(_LABELS[kind]))
        )
        self._check_folder(kind)
        self.folders_saved.emit(saved.settings)

    def _check_folders(self) -> None:
        for kind in OutputKind:
            self._check_folder(kind)

    def _check_folder(self, kind: OutputKind) -> None:
        if kind in self._refused:
            return  # its note says why the text written was not saved
        folder = output_folder(self._saved, kind)
        self._show_note(kind, "")
        self._checks[kind].start(lambda: folder_note(folder, sys.platform, os.environ, Path.home()))

    def _show_note(self, kind: OutputKind, result: object) -> None:
        # A folder that cannot be read gives no note: Browse falls back to the input by itself.
        if kind not in self._refused:
            self._put_note(kind, result if isinstance(result, str) else "", WARNING_STYLE)

    def _put_note(self, kind: OutputKind, text: str, style: str) -> None:
        self.notes[kind].setStyleSheet(style)
        self.notes[kind].setText(text)
        self.notes[kind].setVisible(bool(text))

    def _say(self, text: str) -> None:
        self.message_label.setText(text)
        self.message_label.setVisible(bool(text))
