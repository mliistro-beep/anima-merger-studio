"""What can be done with the epoch selected on the Library page: hand it to another page, or
move epochs of its training to the trash.

The widget only says what was asked: `send_clicked(target, path)` and `trash_clicked(path,
keep_only)`, where keep_only means every other epoch of the training. The page does the rest.
"""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from anima_merger.i18n import N_, t
from anima_merger.library.model import FileFacts
from anima_merger.library.runs import Run
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.convert_choices import lora_remap_reason
from anima_merger.viewmodel.library_handoff import SendTarget

_REMAP_TIP = N_(
    "Open the Convert and remap page with this LoRA, to make a copy for a larger generation "
    "(40 or 52 blocks). Nothing starts and this file is not changed."
)


class LibraryActions(QWidget):
    send_clicked = Signal(object, object)  # SendTarget, Path
    trash_clicked = Signal(object, bool)  # Path, keep only this epoch

    def __init__(self, language: Callable[[], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._path: Path | None = None
        self.analyze_button = QPushButton(t("Analyze"))
        self.analyze_button.setToolTip(t("Open this file in the Analysis page."))
        self.preview_button = QPushButton(t("Try in Preview"))
        self.preview_button.setToolTip(
            t("Add this LoRA to the list of the Preview page, with its trigger words.")
        )
        self.compat_button = QPushButton(t("Add to Compatibility"))
        self.compat_button.setToolTip(
            t("Add this LoRA to the list of the Compatibility page, to measure it with others.")
        )
        self.remap_button = QPushButton(t("Remap..."))
        self.trash_button = QPushButton(t("Move to the trash..."))
        self.trash_button.setToolTip(
            t("Move this epoch to the trash of the system, after a question.")
        )
        self.keep_only_button = QPushButton(t("Keep only this epoch..."))
        self.keep_only_button.setToolTip(
            t(
                "Move every other epoch of this training to the trash, after a question. The "
                "chosen epoch always stays."
            )
        )
        targets = (
            (self.analyze_button, SendTarget.ANALYSIS),
            (self.preview_button, SendTarget.PREVIEW),
            (self.compat_button, SendTarget.COMPAT),
            (self.remap_button, SendTarget.REMAP),
        )
        for button, target in targets:
            button.clicked.connect(lambda _on=False, to=target: self._send(to))
        self.trash_button.clicked.connect(lambda: self._trash(keep_only=False))
        self.keep_only_button.clicked.connect(lambda: self._trash(keep_only=True))
        send = QHBoxLayout()
        for button, _target in targets:
            send.addWidget(button)
        send.addStretch(1)
        send.addWidget(HelpButton("library.limit.send", language))
        trash = QHBoxLayout()
        trash.addWidget(self.trash_button)
        trash.addWidget(self.keep_only_button)
        trash.addStretch(1)
        trash.addWidget(HelpButton("library.limit.trash", language))
        trash.addWidget(HelpButton("library.limit.trash-sources", language))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(send)
        layout.addLayout(trash)
        self.show_for(None, None)

    def show_for(self, run: Run | None, facts: FileFacts | None) -> None:
        """Enable what can be done with the file `facts` of the training `run`."""
        self._path = None if facts is None else facts.path
        readable = facts is not None and facts.problem is None
        self.analyze_button.setEnabled(facts is not None)
        self.preview_button.setEnabled(readable)
        self.compat_button.setEnabled(readable)
        refusal = None if facts is None or not readable else lora_remap_reason(facts.blocks)
        self.remap_button.setEnabled(readable and refusal is None)
        self.remap_button.setToolTip(refusal or t(_REMAP_TIP))
        chosen = None if run is None else run.chosen
        self.trash_button.setEnabled(facts is not None and facts != chosen)
        self.keep_only_button.setEnabled(
            facts is not None and run is not None and len(run.files) > 1
        )

    def _send(self, target: SendTarget) -> None:
        if self._path is not None:
            self.send_clicked.emit(target, self._path)

    def _trash(self, *, keep_only: bool) -> None:
        if self._path is not None:
            self.trash_clicked.emit(self._path, keep_only)
