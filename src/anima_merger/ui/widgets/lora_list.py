"""The list of LoRAs of the Bake and Merge LoRA pages: one row each, in the order of the list.

A row has a LoRA picker, the strength, the block weights (a button that opens the block weights
editor in a window, for the layout the page gives: the checkpoint's, or the generation a merge ends
in) and the generation the LoRA was made for, and buttons to move it up, down or remove it. The
strength is always shown; the weights and the generation are advanced fields, registered with the
mode controller. What differs between the pages (the help keys, the limit and the sentences
that say it) is in `LoraListSettings`. The list holds at most `settings.maximum` rows and says
why "Add LoRA" is off at the limit. `rows()` gives the rows as `BakeLoraRow` values and
`set_rows` shows such rows again (a recipe that was loaded).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from anima_merger.core.arch import GENERATIONS
from anima_merger.i18n import N_, t
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.widgets.block_weights import BlockWeightsWidget
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.mode_switch import ModeController
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.viewmodel.bake_form import BakeLoraRow, weights_is_default
from anima_merger.viewmodel.lora_row_checks import lora_floor
from anima_merger.viewmodel.model_summary import FileFacts
from anima_merger.viewmodel.preview_triggers import (
    FoundTriggers,
    suggested_triggers,
    triggers_text,
)
from anima_merger.viewmodel.weights_edit import NEUTRAL_TEXT

_AUTOMATIC = N_("Automatic")
_ALL_BLOCKS = N_("every block fully")
_TRIGGERS_PLACEHOLDER = N_("optional; words put before the prompt, comma-separated")
_TRIGGERS_HELP = ".limit.triggers"
_FROM_LIBRARY = N_("Trigger words from your LoRA Library.")
_NONE_IN_LIBRARY = N_("Your LoRA Library says this LoRA has no trigger word.")
_LIBRARY_UNREAD = N_(
    "Your LoRA Library could not be read, so these words are proposed from the file. Open the "
    "LoRA Library page to see why."
)
_TRIGGERS_UNREAD = N_(
    "The trigger words of this file could not be read ({reason}). Write them yourself if it has "
    "any."
)


@dataclass(frozen=True)
class LoraListSettings:
    """What a page decides about its list: `help_prefix` is the command of its guide cards
    (`bake`, `lora-merge`); the sentences are whole and already in the language of the app."""

    help_prefix: str
    maximum: int
    at_limit: str  # why Add LoRA is off at the limit
    add_tip: str  # the tooltip of Add LoRA
    no_layout: str  # why the weights button is off while no layout is known
    count_text: Callable[[int], str]  # the line under the list, for a number of rows
    # The Preview page: only the strength (no block weights, no generation), a field for the
    # trigger words proposed from the file, and a note about the file under its picker.
    strength_only: bool = False
    with_triggers: bool = False
    file_note: Callable[[FileFacts | None], str] | None = None
    # Where the trigger words of a file are looked for (off the window's thread): the Preview
    # asks the LoRA Library first. None: only the words proposed from the file.
    find_triggers: Callable[[str], FoundTriggers] | None = None


class WeightsDialog(QDialog):
    """The block weights editor of one LoRA, in a window of its own."""

    def __init__(
        self,
        block_count: int,
        text: str,
        parent: QWidget | None = None,
        *,
        settings_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(t("Block weights of the LoRA"))
        self.editor = BlockWeightsWidget(block_count, settings_path=settings_path)
        self.editor.set_text(text or NEUTRAL_TEXT)
        use_button = QPushButton(t("Use these weights"))
        use_button.clicked.connect(self.accept)
        cancel_button = QPushButton(t("Cancel"))
        cancel_button.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(cancel_button)
        buttons.addWidget(use_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.editor)
        layout.addLayout(buttons)


class LoraRow(QFrame):
    """One LoRA of the list. Qt state: the only mutable part."""

    changed = Signal()
    move_requested = Signal(object, int)  # this row, -1 up or +1 down
    remove_requested = Signal(object)

    def __init__(
        self,
        language: Callable[[], str],
        modes: ModeController,
        row: BakeLoraRow,
        settings: LoraListSettings,
        parent: QWidget | None = None,
        *,
        propose: bool = False,
        settings_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._settings_path = settings_path
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._block_count: int | None = None
        self._weights = row.weights
        self.weights_dialog: WeightsDialog | None = None
        self.title_label = plain_label(t("LoRA"), bold=True)
        self.picker = ModelPicker(t("LoRA"), "lora", settings_path=settings_path)
        self.strength_edit = QLineEdit(row.strength)
        self.strength_edit.setPlaceholderText("1")
        self.strength_edit.setAccessibleName(t("Strength"))
        self.weights_button = QPushButton(t("Weights..."))
        self.weights_button.clicked.connect(self.open_weights)
        self.weights_label = plain_label(wrap=True)
        self.source_combo = QComboBox()
        self.source_combo.setAccessibleName(t("Generation of the LoRA"))
        self.source_combo.addItem(t(_AUTOMATIC), "")
        for count in GENERATIONS:
            self.source_combo.addItem(t("{blocks} blocks", blocks=count), str(count))
        self._select_source(row.source_blocks)
        self.triggers_edit = QLineEdit(row.triggers)
        self.triggers_edit.setPlaceholderText(t(_TRIGGERS_PLACEHOLDER))
        self.triggers_edit.setAccessibleName(t("Trigger words"))
        self.note_label = plain_label(wrap=True)
        self.note_label.setVisible(False)
        self._suggester = BackgroundCall(self)
        self._suggested_for = ""  # the file the words were proposed for (or kept, when given)
        self._proposed = ""  # the words put in the field by the app, not typed
        self._file_note = ""
        self.up_button = QPushButton(t("Up"))
        self.down_button = QPushButton(t("Down"))
        self.remove_button = QPushButton(t("Remove"))
        self.up_button.clicked.connect(lambda: self.move_requested.emit(self, -1))
        self.down_button.clicked.connect(lambda: self.move_requested.emit(self, 1))
        self.remove_button.clicked.connect(lambda: self.remove_requested.emit(self))
        self._build(language, modes)
        self.picker.set_path(row.path)
        # A row given with its file (remembered, or loaded) keeps its words as they are, even
        # empty: they were the user's choice. Only a file picked later gets words proposed, or a
        # file handed over by another page (`propose`).
        self._suggested_for = "" if propose else self.picker.path()
        self._show_weights()
        self.picker.picker.edit.textChanged.connect(lambda _text: self.changed.emit())
        self.picker.block_count_changed.connect(lambda _count: self.changed.emit())
        self.picker.cleared.connect(self.changed.emit)
        self.strength_edit.textChanged.connect(lambda _text: self.changed.emit())
        self.source_combo.currentIndexChanged.connect(lambda _index: self.changed.emit())
        self.triggers_edit.textChanged.connect(lambda _text: self.changed.emit())
        self.picker.facts_changed.connect(self._on_facts)
        self._suggester.done.connect(self._on_suggested)

    def _build(self, language: Callable[[], str], modes: ModeController) -> None:
        prefix = self._settings.help_prefix
        grid = QGridLayout(self)
        grid.setColumnStretch(1, 1)
        moves = QHBoxLayout()
        for button in (self.up_button, self.down_button, self.remove_button):
            moves.addWidget(button)
        grid.addWidget(self.title_label, 0, 0)
        grid.addWidget(self.picker, 0, 1)
        grid.addWidget(HelpButton(f"{prefix}.lora", language), 0, 2)
        grid.addLayout(moves, 0, 3)
        weights_box = QHBoxLayout()
        weights_box.addWidget(self.weights_button)
        weights_box.addWidget(self.weights_label, 1)
        weights_host = QWidget()
        weights_host.setLayout(weights_box)
        weights_box.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(self.note_label, 1, 1)
        fields: list[tuple[str, str, QWidget, str, bool]] = [
            ("strength", t("Strength"), self.strength_edit, f"{prefix}.strength", False)
        ]
        if self._settings.with_triggers:
            help_key = f"{prefix}{_TRIGGERS_HELP}"
            fields.append(("triggers", t("Trigger words"), self.triggers_edit, help_key, False))
        if self._settings.strength_only:
            for widget in (weights_host, self.source_combo):
                widget.setParent(self)
                widget.setVisible(False)
        else:
            fields += [
                ("lora-weights", t("Block weights"), weights_host, f"{prefix}.weights", True),
                ("lora-source", t("Made for"), self.source_combo, f"{prefix}.source-blocks", True),
            ]
        if not self._settings.with_triggers:
            self.triggers_edit.setParent(self)
            self.triggers_edit.setVisible(False)
        for number, (key, text, widget, help_key, advanced) in enumerate(fields, start=2):
            label, help_button = plain_label(text), HelpButton(help_key, language)
            grid.addWidget(label, number, 0)
            grid.addWidget(widget, number, 1)
            grid.addWidget(help_button, number, 2)
            modes.register(f"{prefix}.{key}", [label, widget, help_button], advanced=advanced)

    # -- reading and changing ---------------------------------------------------------------

    def row(self) -> BakeLoraRow:
        return BakeLoraRow(
            path=self.picker.path(),
            strength=self.strength_edit.text(),
            weights=self._weights,
            source_blocks=str(self.source_combo.currentData()),
            triggers=self.triggers_edit.text(),
        )

    def _on_facts(self) -> None:
        """A file was read (or dropped): its note, and the trigger words it proposes while the
        field is empty (off the window's thread: the header is read again). Words the app put
        there for another file go away first; words the user typed stay."""
        facts = self.picker.facts()
        self._show_note("" if self._settings.file_note is None else self._settings.file_note(facts))
        path = self.picker.path()
        if not self._settings.with_triggers or path == self._suggested_for:
            return
        if self._proposed and self.triggers_edit.text() == self._proposed:
            self.triggers_edit.setText("")
        self._proposed = ""
        if facts is None or not facts.is_lora or self.triggers_edit.text().strip():
            return
        self._suggested_for = path
        find = self._settings.find_triggers
        if find is None:
            self._suggester.start(lambda: FoundTriggers(suggested_triggers(path), False))
        else:
            self._suggester.start(lambda: find(path))

    def _on_suggested(self, words: object) -> None:
        if self.picker.path() != self._suggested_for or self.triggers_edit.text().strip():
            return
        if isinstance(words, BaseException):
            reason = str(words) or type(words).__name__
            self._show_note(self._file_note, t(_TRIGGERS_UNREAD, reason=reason))
        elif isinstance(words, FoundTriggers):
            if words.from_library and words.words:
                self._show_note(self._file_note, t(_FROM_LIBRARY))
            elif words.from_library:
                self._show_note(self._file_note, t(_NONE_IN_LIBRARY))
            elif words.library_unread:
                self._show_note(self._file_note, t(_LIBRARY_UNREAD))
            if words.words:
                self._proposed = triggers_text(words.words)
                self.triggers_edit.setText(self._proposed)

    def _show_note(self, note: str, extra: str = "") -> None:
        self._file_note = note
        text = "\n".join(part for part in (note, extra) if part)
        self.note_label.setText(text)
        self.note_label.setVisible(bool(text))

    def is_suggesting(self) -> bool:
        """Whether the trigger words of the file are still being looked for."""
        return self._suggester.is_running()

    def is_awaiting_words(self) -> bool:
        """Whether the words of its file were not looked for yet, or the search still runs (the
        empty field is then not a choice of the user)."""
        path = self.picker.path()
        return bool(path) and (path != self._suggested_for or self.is_suggesting())

    def number_it(self, number: int, count: int) -> None:
        """The place in the list: the title, the names for screen readers and the move buttons."""
        self.title_label.setText(t("LoRA {number}", number=number))
        self.picker.picker.edit.setAccessibleName(t("LoRA {number}", number=number))
        self.up_button.setEnabled(number > 1)
        self.down_button.setEnabled(number < count)

    def _select_source(self, text: str) -> None:
        index = self.source_combo.findData(text.strip())
        self.source_combo.setCurrentIndex(max(index, 0))

    def set_block_count(self, count: int | None) -> None:
        """The block count of the layout of the weights (None: not known)."""
        self._block_count = count
        known = count is not None and count in GENERATIONS
        self.weights_button.setEnabled(known)
        self.weights_button.setToolTip("" if known else self._settings.no_layout)

    def _show_weights(self) -> None:
        text = self._weights.strip()
        self.weights_label.setText(t(_ALL_BLOCKS) if weights_is_default(text) else text)

    def open_weights(self) -> None:
        """Open the editor for the weights of this row (the window does not block the app)."""
        if self._block_count is None or self._block_count not in GENERATIONS:
            return
        dialog = WeightsDialog(
            self._block_count, self._weights, self.window(), settings_path=self._settings_path
        )
        dialog.accepted.connect(lambda: self._take_weights(dialog))
        dialog.finished.connect(lambda _result: self._forget_dialog(dialog))
        self.weights_dialog = dialog
        dialog.open()

    def _forget_dialog(self, dialog: WeightsDialog) -> None:
        if self.weights_dialog is dialog:
            self.weights_dialog = None
        dialog.deleteLater()

    def _take_weights(self, dialog: WeightsDialog) -> None:
        text = dialog.editor.text()
        self._weights = "" if weights_is_default(text) else text
        self._show_weights()
        self.changed.emit()


class LoraList(QWidget):
    changed = Signal()  # a row was added, removed, moved or changed

    def __init__(
        self,
        language: Callable[[], str],
        modes: ModeController,
        settings: LoraListSettings,
        parent: QWidget | None = None,
        *,
        settings_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._language = language
        self._modes = modes
        self._settings_path = settings_path  # where the Recent buttons keep their list
        self._rows: list[LoraRow] = []
        self._block_count: int | None = None
        self._loading = False
        self.add_button = QPushButton(t("Add LoRA"))
        self.add_button.clicked.connect(lambda: self.add_row())
        self.count_label = plain_label(wrap=True)
        self._column = QVBoxLayout()
        footer = QHBoxLayout()
        footer.addWidget(self.add_button)
        footer.addWidget(HelpButton(f"{settings.help_prefix}.limit.lora-list", language))
        footer.addWidget(self.count_label, 1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(self._column)
        outer.addLayout(footer)
        self._refresh()

    # -- reading ----------------------------------------------------------------------------

    def rows(self) -> tuple[BakeLoraRow, ...]:
        return tuple(row.row() for row in self._rows)

    def row_widgets(self) -> tuple[LoraRow, ...]:
        """The rows as widgets, in order (for the page and the tests)."""
        return tuple(self._rows)

    def awaiting_words(self) -> tuple[int, ...]:
        """The places of the rows whose trigger words are still to be looked for."""
        return tuple(i for i, row in enumerate(self._rows) if row.is_awaiting_words())

    def pickers(self) -> list[ModelPicker]:
        return [row.picker for row in self._rows]

    def block_counts(self) -> tuple[int | None, ...]:
        """The smallest generation of each row's file (None: not known yet); a LoRA with only
        text encoder modules counts as the base generation, as in the core."""
        return tuple(lora_floor(row.picker.block_count(), row.picker.facts()) for row in self._rows)

    def facts(self) -> tuple[FileFacts | None, ...]:
        """What the header of each row's file says (None: not known yet), in the order of the
        rows."""
        return tuple(row.picker.facts() for row in self._rows)

    # -- changing ---------------------------------------------------------------------------

    def set_checkpoint_block_count(self, count: int | None) -> None:
        """The block count of the checkpoint (the Bake page): the layout of every row."""
        self.set_layout_block_count(count)

    def set_layout_block_count(self, count: int | None) -> None:
        """The block count the weights of every row are written for (None: not known)."""
        self._block_count = count
        for row in self._rows:
            row.set_block_count(count)

    def add_row(self, row: BakeLoraRow | None = None, *, propose: bool = False) -> bool:
        """Add a row at the end; False when the list is full. `propose`: look for the trigger
        words of the file it is given with."""
        if len(self._rows) >= self._settings.maximum:
            return False
        widget = LoraRow(
            self._language,
            self._modes,
            row or BakeLoraRow(),
            self._settings,
            self,
            propose=propose,
            settings_path=self._settings_path,
        )
        widget.set_block_count(self._block_count)
        widget.changed.connect(self._notify)
        widget.move_requested.connect(self._move)
        widget.remove_requested.connect(self._remove)
        self._rows.append(widget)
        self._column.addWidget(widget)
        self._refresh()
        self._notify()
        return True

    def set_rows(self, rows: Sequence[BakeLoraRow], *, propose: Sequence[int] = ()) -> None:
        """Show exactly `rows` (at most the maximum: the form never holds more). One change is
        announced at the end. `propose` are the places of the rows whose trigger words are to be
        looked for."""
        self._loading = True
        try:
            for widget in tuple(self._rows):
                self._drop(widget)
            for index, row in enumerate(rows[: self._settings.maximum]):
                self.add_row(row, propose=index in propose)
        finally:
            self._loading = False
        self._refresh()
        self.changed.emit()

    def _drop(self, widget: LoraRow) -> None:
        self._rows.remove(widget)
        self._column.removeWidget(widget)
        widget.hide()
        widget.deleteLater()

    def _remove(self, widget: object) -> None:
        if isinstance(widget, LoraRow) and widget in self._rows:
            self._drop(widget)
            self._refresh()
            self._notify()

    def _move(self, widget: object, step: int) -> None:
        if not isinstance(widget, LoraRow) or widget not in self._rows:
            return
        index = self._rows.index(widget)
        target = index + step
        if not 0 <= target < len(self._rows):
            return
        self._rows[index], self._rows[target] = self._rows[target], self._rows[index]
        for item in self._rows:
            self._column.removeWidget(item)
        for item in self._rows:
            self._column.addWidget(item)
        self._refresh()
        self._notify()

    def _notify(self) -> None:
        if not self._loading:
            self.changed.emit()

    def _refresh(self) -> None:
        for number, widget in enumerate(self._rows, start=1):
            widget.number_it(number, len(self._rows))
        full = len(self._rows) >= self._settings.maximum
        self.add_button.setEnabled(not full)
        self.add_button.setToolTip(self._settings.at_limit if full else self._settings.add_tip)
        self.count_label.setText(self._settings.count_text(len(self._rows)))
