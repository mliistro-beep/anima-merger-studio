"""Save JSON... and Save CSV... for a result already computed, shared by the reading pages.

Each button asks where to save (no "replace?" question: a file is never overwritten, and the
refusal says so), adds the ending of the filter to a name without one, and writes in a background
call, so a slow disk never freezes the window. The line under the buttons says what was saved or
why it was not, and only while the result saved is still the one shown: a save that ends after a
new result came re-enables the buttons and says nothing. The page gives the functions that write
its result (`writers`) and the keys of the two guide cards (`set_help_keys` changes them with the
mode of the page); `set_result` shows the buttons for a result and hides them without one.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from anima_merger.i18n import t
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.analysis_failure import failure_text
from anima_merger.viewmodel.path_text import with_filter_ending

type SaveKind = Literal["json", "csv"]
type Writer = Callable[[object, str], Path]


class SaveBar(QWidget):
    def __init__(
        self,
        language: Callable[[], str],
        help_keys: Mapping[SaveKind, str],
        writers: Mapping[SaveKind, Writer],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._writers = writers
        self._result: object | None = None
        self._generation = 0  # counts the results shown, so a late save knows it is late
        self._saving_generation = -1
        self._call = BackgroundCall(self)
        self._call.done.connect(self._on_saved)
        self.json_button = QPushButton(t("Save JSON..."))
        self.json_button.clicked.connect(lambda: self._choose("json"))
        self.csv_button = QPushButton(t("Save CSV..."))
        self.csv_button.clicked.connect(lambda: self._choose("csv"))
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        self.help_buttons: dict[SaveKind, HelpButton] = {
            kind: HelpButton(key, language) for kind, key in help_keys.items()
        }
        buttons.addWidget(self.json_button)
        buttons.addWidget(self.help_buttons["json"])
        buttons.addWidget(self.csv_button)
        buttons.addWidget(self.help_buttons["csv"])
        buttons.addStretch(1)
        self.saved_label = plain_label(wrap=True)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(buttons)
        column.addWidget(self.saved_label)
        self.set_result(None)

    def set_result(self, result: object | None) -> None:
        """The result the buttons save (None: no result, the bar is hidden)."""
        self._result = result
        self._generation += 1
        self.saved_label.clear()
        self.setVisible(result is not None)

    def set_help_keys(self, help_keys: Mapping[SaveKind, str]) -> None:
        """The cards of the two "?", for a page whose result changes with its mode."""
        for kind, key in help_keys.items():
            self.help_buttons[kind].set_key(key)

    def is_saving(self) -> bool:
        return self._call.is_running()

    def _choose(self, kind: SaveKind) -> None:
        if self._result is None:
            return
        caption, file_filter = (
            (t("Save the result as JSON"), t("JSON files (*.json)"))
            if kind == "json"
            else (t("Save the result as CSV"), t("CSV tables (*.csv)"))
        )
        chosen, _ = QFileDialog.getSaveFileName(
            self, caption, "", file_filter, options=QFileDialog.Option.DontConfirmOverwrite
        )
        if chosen:
            self.save(kind, with_filter_ending(chosen, file_filter))

    def save(self, kind: SaveKind, dest: str) -> None:
        """Write the result shown to `dest` in a background call."""
        result = self._result
        if result is None:
            return
        write = self._writers[kind]
        for button in (self.json_button, self.csv_button):
            button.setEnabled(False)
        self.saved_label.setStyleSheet("")
        self.saved_label.setText(t("Saving..."))
        self._saving_generation = self._generation
        self._call.start(lambda: write(result, dest))

    def _on_saved(self, outcome: object) -> None:
        for button in (self.json_button, self.csv_button):
            button.setEnabled(True)
        if self._saving_generation != self._generation:
            return  # another result is shown now: the line would seem to be about it
        if isinstance(outcome, Path):
            self.saved_label.setStyleSheet("")
            self.saved_label.setText(t("Saved: {path}", path=outcome))
            return
        self.saved_label.setStyleSheet(ERROR_STYLE)
        self.saved_label.setText(
            t(
                "The file could not be saved: {problem}",
                problem=failure_text(outcome, "saving"),
            )
        )
