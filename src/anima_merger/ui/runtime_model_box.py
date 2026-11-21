"""One model of the catalog in the Runtime and models window: its state and its buttons.

The box only shows a `ModelEntry` and says which button was pressed; the window decides what
happens (the quick check, the job, the question before a download). The files found on the disk
get one Use this button each. Download is shown only for a model without a link (decision of the
user, 2026-11-20): who has the file chooses it, and nothing is downloaded twice.
"""

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from anima_merger.i18n import t
from anima_merger.jobs.display import human_size
from anima_merger.runtime.model_catalog import CatalogModel
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.runtime_models import ModelEntry, state_text


class ModelBox(QGroupBox):
    """`choose_requested(model)`, `use_requested(model, path)`, `unlink_requested(model)`,
    `download_requested(model)`."""

    choose_requested = Signal(object)
    use_requested = Signal(object, object)
    unlink_requested = Signal(object)
    download_requested = Signal(object)

    def __init__(self, model: CatalogModel, parent: QWidget | None = None) -> None:
        title = t("{model} ({size})", model=model.label, size=human_size(model.size))
        super().__init__(title, parent)
        self.model = model
        self.entry: ModelEntry | None = None
        self._actions_on = True
        self.state_label = plain_label(wrap=True)
        self.path_label = plain_label(wrap=True)
        self.advice_label = plain_label(wrap=True)
        self.choose_button = QPushButton(t("Choose file..."))
        self.choose_button.setToolTip(
            t(
                "Choose a copy you already have. Its size is checked at once, then its SHA-256 "
                "in the Queue; the file is used where it is, never copied or changed."
            )
        )
        self.unlink_button = QPushButton(t("Unlink"))
        self.unlink_button.setToolTip(
            t("Forget the link: the file stays where it is, the previews no longer use it.")
        )
        self.download_button = QPushButton(t("Download..."))
        self.download_button.setToolTip(
            t("Download the model from Hugging Face into the data folder; it asks first.")
        )
        self.choose_button.clicked.connect(lambda: self.choose_requested.emit(self.model))
        self.unlink_button.clicked.connect(lambda: self.unlink_requested.emit(self.model))
        self.download_button.clicked.connect(lambda: self.download_requested.emit(self.model))
        buttons = QHBoxLayout()
        for button in (self.choose_button, self.unlink_button, self.download_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        self.found_title = plain_label(t("Found on this computer (content not checked yet):"))
        self.found_box = QVBoxLayout()
        self.use_buttons: list[QPushButton] = []
        layout = QVBoxLayout(self)
        layout.addWidget(self.state_label)
        layout.addWidget(self.path_label)
        layout.addWidget(self.advice_label)
        layout.addLayout(buttons)
        layout.addWidget(self.found_title)
        layout.addLayout(self.found_box)
        self.show_entry(None)

    def show_entry(self, entry: ModelEntry | None) -> None:
        """Show `entry`; None while nothing could be read (every button off)."""
        self.entry = entry
        if entry is None:
            self.state_label.setText(t("State: not known"))
            self.path_label.clear()
            self.advice_label.clear()
        else:
            self.state_label.setText(t("State: {state}", state=state_text(entry.state)))
            self.path_label.setText(
                "" if entry.path is None else t("File: {path}", path=str(entry.path))
            )
            self.advice_label.setText(entry.advice)
        self._fill_found(() if entry is None else entry.found)
        self._apply()

    def set_actions_enabled(self, enabled: bool) -> None:
        """Off while a job of the window runs."""
        self._actions_on = enabled
        self._apply()

    def _fill_found(self, found: tuple[Path, ...]) -> None:
        while self.found_box.count():
            item = self.found_box.takeAt(0)
            widget = None if item is None else item.widget()
            if widget is not None:
                widget.deleteLater()
        self.use_buttons = []
        for path in found:
            row = QWidget()
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            line.addWidget(plain_label(str(path), wrap=True), 1)
            button = QPushButton(t("Use this"))
            button.setToolTip(
                t("Check the content of this file (SHA-256) and link it if it is the right one.")
            )
            button.clicked.connect(lambda _on=False, p=path: self.use_requested.emit(self.model, p))
            line.addWidget(button)
            self.use_buttons.append(button)
            self.found_box.addWidget(row)
        self.found_title.setVisible(bool(found))

    def _apply(self) -> None:
        entry = self.entry
        on = self._actions_on and entry is not None
        linked = entry is not None and entry.path is not None
        self.choose_button.setEnabled(on)
        self.unlink_button.setEnabled(on and linked)
        self.unlink_button.setVisible(linked)
        self.download_button.setEnabled(on and not linked)
        self.download_button.setVisible(entry is not None and not linked)
        for button in self.use_buttons:
            button.setEnabled(on)
