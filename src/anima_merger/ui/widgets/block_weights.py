"""Per-block weights: one spin box per block and group, the presets, and the compact text.

The spin boxes and the text field are two views of one `WeightsEdit` (see
`viewmodel/weights_edit.py`): moving one rewrites the other, using the parser and the formatter
of the core, so the text is exactly the `--weights` syntax of the command line. An invalid text
shows the parser's message when the field is left (not on every key) and puts the last valid
weights back. With `settings_path` the list also holds the presets of the user
(`ui.widgets.saved_presets`), whose weights are taken as they are: the low and high values are
for the presets of the app.
"""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.core.weights import BlockWeights
from anima_merger.core.weights_presets import PRESETS
from anima_merger.i18n import N_, current_language, t
from anima_merger.runtime.weight_presets import SavedPreset
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.message_box import ask_yes_no
from anima_merger.ui.widgets.saved_presets import SavedPresetsBar
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.merge_choices import preset_description
from anima_merger.viewmodel.weights_edit import (
    SLIDER_DECIMALS,
    SLIDER_MAX,
    SLIDER_MIN,
    SLIDER_STEP,
    WeightsEdit,
    slider_label,
)
from anima_merger.viewmodel.weights_file import read_weights_file, save_weights_file

_COLUMNS = 14
_SCROLL_HEIGHT = 190
_COMPONENT_NOTE = N_(
    "These are the weights of whole blocks. Weights of one component (self_attn, cross_attn, "
    "mlp, adaln) or of a single tensor are written in the text field only, for example "
    "mlp=0.8."
)
_TEXT_TIP = N_(
    "The same weights as text, the syntax of --weights on the command line: global=0.5, "
    "blocks.0-13=0.2. Per-component weights (mlp=0.8) are written here only. Numbers use a "
    "point. Changing the text moves the boxes and the other way round."
)
_PRESET_TIP = N_(
    "A shape of weights over the position of the blocks. Only the position is used: what each "
    "block does on Anima is not verified."
)
_LOW_TIP = N_("Value of the preset where its curve is 0")
_HIGH_TIP = N_("Value of the preset where its curve is 1")
_OWN_BOUNDS_TIP = N_("Your own presets are used exactly as they were saved: no low or high value.")
_FILE_FILTER = N_("Text files (*.txt)")
_CHOOSE_PRESET = N_("Choose a preset...")
_NOT_SAVED = N_("Not saved: the file that was there is unchanged. Choose another name to save.")
_EMPTY_NOTE = N_(
    "No weights given yet. The boxes show 1, the neutral value, only as a starting point: in a "
    "merge, 1 everywhere would give model B unchanged. Write the weights or move a block."
)
_NOTHING_TO_SAVE = N_("There are no weights yet to copy or save: write them first.")
_EMPTY_HINT = N_(
    "No weights yet: write them (for example global=0.5 for half of B), move a block or choose "
    "a preset."
)


class BlockWeightsWidget(QWidget):
    weights_changed = Signal(object)  # the new BlockWeights

    def __init__(
        self,
        block_count: int = 28,
        parent: QWidget | None = None,
        *,
        language: Callable[[], str] = current_language,
        may_be_empty: bool = False,
        settings_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._language = language
        self._settings_path = settings_path
        self.saved_presets: SavedPresetsBar | None = None
        profile = build_profile(GENERATIONS[block_count])
        # may_be_empty: no weights until the user gives them (the Merge page, where the neutral
        # weight of 1 everywhere would silently give model B).
        self._edit = WeightsEdit.empty(profile) if may_be_empty else WeightsEdit.initial(profile)
        self._syncing = False
        self.spins: list[QDoubleSpinBox] = []
        self.setToolTip(t(_COMPONENT_NOTE))
        self._build()
        self._rebuild_spins()
        self._show(self._edit)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt's name
        super().showEvent(event)
        if self.saved_presets is not None:
            self.saved_presets.refresh()  # another editor may have changed them

    # -- reading -------------------------------------------------------------------------

    def weights(self) -> BlockWeights:
        return self._edit.weights

    def text(self) -> str:
        """The text of the last valid weights."""
        return self._edit.text

    def group_names(self) -> tuple[str, ...]:
        """The name of every spin box, in order (blocks and extra groups)."""
        return self._edit.profile.block_order

    # -- changes from outside --------------------------------------------------------------

    def set_block_count(self, block_count: int) -> None:
        """Follow the block count of the chosen model (28, 40 or 52)."""
        spec = GENERATIONS.get(block_count)
        if spec is None:
            self._set_message(
                t(
                    "A model with {blocks} blocks is not known: the weights stay as they were. "
                    "Known sizes: {sizes} blocks.",
                    blocks=block_count,
                    sizes=", ".join(str(n) for n in GENERATIONS),
                )
            )
            return
        profile = build_profile(spec)
        if profile is self._edit.profile:
            return
        self._edit = self._edit.for_profile(profile)
        self._rebuild_spins()
        self._show(self._edit)
        if self.saved_presets is not None:
            self.saved_presets.set_block_count(block_count)
        self.weights_changed.emit(self._edit.weights)

    def set_text(self, text: str) -> bool:
        """Apply a text; False (with the message shown) when it is not valid."""
        return self._apply(self._edit.with_text(text), text_is_typed=False)

    def import_file(self, path: Path) -> None:
        try:
            text = read_weights_file(path)
        except AnimaMergerError as problem:
            self._set_message(str(problem))
            return
        self.set_text(text)

    def export_file(
        self, path: Path, confirm_replace: Callable[[Path], bool] | None = None
    ) -> None:
        """Save the text to `path` (`.txt` added when missing). A file that the dialog did not
        name itself is replaced only when `confirm_replace` (a question box by default) says yes."""
        try:
            written = save_weights_file(
                self._edit.text, path, confirm_replace=confirm_replace or self._ask_replace
            )
        except AnimaMergerError as problem:
            self._set_message(str(problem))
            return
        if written is None:
            self._set_message(t(_NOT_SAVED))
            return
        self._set_message("")

    def _ask_replace(self, target: Path) -> bool:
        return ask_yes_no(
            self,
            t("Replace file?"),
            t(
                "The file {name} already exists in that folder. Replace it with these weights? "
                "Choose No to keep the old file; nothing is written then.",
                name=short_text(target.name),
            ),
        )

    # -- building ----------------------------------------------------------------------------

    def _build(self) -> None:
        self.preset_combo = QComboBox()
        self.preset_combo.setAccessibleName(t("Preset of weights"))
        self.preset_combo.setToolTip(t(_PRESET_TIP))
        self.preset_combo.addItem(t(_CHOOSE_PRESET), None)
        for name in PRESETS:
            self.preset_combo.addItem(name, name)
            self.preset_combo.setItemData(
                self.preset_combo.count() - 1,
                preset_description(name),
                Qt.ItemDataRole.ToolTipRole,
            )
        self.low_spin = self._bound_spin(t(_LOW_TIP), 0.0)
        self.high_spin = self._bound_spin(t(_HIGH_TIP), 1.0)
        self.apply_button = QPushButton(t("Apply preset"))
        self.apply_button.clicked.connect(self._apply_preset)
        presets = QHBoxLayout()
        for widget in (
            plain_label(t("Preset")),
            self.preset_combo,
            plain_label(t("low")),
            self.low_spin,
            plain_label(t("high")),
            self.high_spin,
            self.apply_button,
            HelpButton("anima.limit.blocks", self._language),  # what a block and a part are
        ):
            presets.addWidget(widget)
        presets.addStretch(1)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedHeight(_SCROLL_HEIGHT)
        scroll.setWidget(self.grid_host)
        self.text_edit = QLineEdit()
        self.text_edit.setAccessibleName(t("Weights as text"))
        self.text_edit.setToolTip(t(_TEXT_TIP))
        if self._edit.may_be_empty:
            self.text_edit.setPlaceholderText(t(_EMPTY_HINT))
        self.text_edit.textEdited.connect(self._on_text_edited)
        self.text_edit.editingFinished.connect(self._on_text_finished)
        self.copy_button = QPushButton(t("Copy"))
        self.paste_button = QPushButton(t("Paste"))
        self.load_button = QPushButton(t("Load file..."))
        self.save_button = QPushButton(t("Save file..."))
        self.copy_button.clicked.connect(self._copy)
        self.paste_button.clicked.connect(self._paste)
        self.load_button.clicked.connect(self._load)
        self.save_button.clicked.connect(self._save)
        text_row = QHBoxLayout()
        text_row.addWidget(self.text_edit, 1)
        for button in (self.copy_button, self.paste_button, self.load_button, self.save_button):
            text_row.addWidget(button)
        self.message_label = plain_label(wrap=True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(presets)
        if self._settings_path is not None:
            layout.addWidget(self._build_saved_presets(self._settings_path))
        layout.addWidget(scroll)
        layout.addLayout(text_row)
        layout.addWidget(self.message_label)

    def _build_saved_presets(self, settings_path: Path) -> SavedPresetsBar:
        bar = SavedPresetsBar(
            self.preset_combo, settings_path, self._weights_to_save, self._language
        )
        bar.said.connect(self._say)
        self.preset_combo.currentIndexChanged.connect(lambda _index: self._update_bounds())
        bar.set_block_count(self._edit.profile.block_count)
        self.saved_presets = bar
        return bar

    def _weights_to_save(self) -> tuple[int, str] | None:
        if self._refuse_when_empty():
            return None
        return self._edit.profile.block_count, self._edit.text

    def _update_bounds(self) -> None:
        """The low and high values are for the curves of the app, not for saved weights."""
        own = isinstance(self.preset_combo.currentData(), SavedPreset)
        for spin, tip in ((self.low_spin, t(_LOW_TIP)), (self.high_spin, t(_HIGH_TIP))):
            spin.setEnabled(not own)
            spin.setToolTip(t(_OWN_BOUNDS_TIP) if own else tip)

    @staticmethod
    def _bound_spin(tip: str, value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setLocale(QLocale.c())  # a point, like the text of the weights and the CLI
        spin.setRange(SLIDER_MIN, SLIDER_MAX)
        spin.setDecimals(SLIDER_DECIMALS)
        spin.setSingleStep(SLIDER_STEP)
        spin.setValue(value)
        spin.setToolTip(tip)
        spin.setAccessibleName(tip)
        return spin

    def _rebuild_spins(self) -> None:
        for spin in self.spins:
            spin.deleteLater()
        while (item := self.grid.takeAt(0)) is not None:
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.spins = []
        profile = self._edit.profile
        for index, name in enumerate(profile.block_order):
            spin = self._bound_spin(
                t("Weight of {name}. {note}", name=name, note=t(_COMPONENT_NOTE)), 1.0
            )
            spin.setAccessibleName(t("Weight of {name}", name=name))
            spin.valueChanged.connect(lambda value, i=index: self._on_spin(i, value))
            row, column = divmod(index, _COLUMNS)
            self.grid.addWidget(plain_label(slider_label(profile, name)), row * 2, column)
            self.grid.addWidget(spin, row * 2 + 1, column)
            self.spins.append(spin)

    # -- keeping the two views in sync -----------------------------------------------------------

    def _show(self, edit: WeightsEdit) -> None:
        """Put the state in the spin boxes and the text field without feeding it back."""
        self._syncing = True
        try:
            for spin, value in zip(self.spins, edit.slider_values(), strict=True):
                spin.setValue(value)
            self.text_edit.setText(edit.text)
        finally:
            self._syncing = False
        self._set_message(edit.message or "")

    def _set_message(self, text: str) -> None:
        """Show a problem; with none, an editor still empty says so (a note, not an error)."""
        if not text and self._edit.may_be_empty and not self._edit.text:
            self.message_label.setText(t(_EMPTY_NOTE))
            self.message_label.setStyleSheet("")
            return
        self.message_label.setText(text)
        self.message_label.setStyleSheet(ERROR_STYLE if text else "")

    def _say(self, text: str, is_error: bool) -> None:
        self.message_label.setText(text)
        self.message_label.setStyleSheet(ERROR_STYLE if is_error else "")

    def _refuse_when_empty(self) -> bool:
        """True (and the reason shown) when there are no weights yet to copy or save."""
        if self._edit.text:
            return False
        self.message_label.setText(t(_NOTHING_TO_SAVE))
        self.message_label.setStyleSheet(ERROR_STYLE)
        return True

    def _apply(self, new: WeightsEdit, *, text_is_typed: bool) -> bool:
        """Take a new state; one with a message was refused and changes nothing but the message."""
        if new.message is not None:
            self._set_message(new.message)
            return False
        self._edit = new
        if text_is_typed:
            self._syncing = True
            try:
                for spin, value in zip(self.spins, new.slider_values(), strict=True):
                    spin.setValue(value)
            finally:
                self._syncing = False
            self._set_message("")
        else:
            self._show(new)
        self.weights_changed.emit(new.weights)
        return True

    def _on_spin(self, index: int, value: float) -> None:
        if self._syncing:
            return
        if not self._apply(self._edit.with_slider(index, value), text_is_typed=False):
            self._show_keep_message(self._edit)

    def _show_keep_message(self, edit: WeightsEdit) -> None:
        message = self.message_label.text()
        self._show(edit)
        self._set_message(message)

    def _on_text_edited(self, text: str) -> None:
        """A valid text moves the boxes at once; a text that does not parse yet (half typed)
        is left alone: the message comes when the field is left."""
        new = self._edit.with_text(text)
        if new.message is None:
            self._apply(new, text_is_typed=True)

    def _on_text_finished(self) -> None:
        text = self.text_edit.text()
        if text == self._edit.text:
            return
        new = self._edit.with_text_on_leave(text)
        if new.message is None:
            self._apply(new, text_is_typed=True)
            return
        self._show(self._edit)
        self._set_message(new.message)

    def _apply_preset(self) -> None:
        name = self.preset_combo.currentData()
        if name is None:
            return
        if isinstance(name, SavedPreset):
            self.set_text(name.weights)
            return
        new = self._edit.with_preset(name, low=self.low_spin.value(), high=self.high_spin.value())
        if not self._apply(new, text_is_typed=False):
            self._show_keep_message(self._edit)

    # -- clipboard and files ------------------------------------------------------------------

    def _copy(self) -> None:
        if not self._refuse_when_empty():
            QApplication.clipboard().setText(self._edit.text)

    def _paste(self) -> None:
        self.set_text(QApplication.clipboard().text().strip())

    def _load(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(self, t("Load weights"), "", t(_FILE_FILTER))
        if chosen:
            self.import_file(Path(chosen))

    def _save(self) -> None:
        if self._refuse_when_empty():
            return
        chosen, _ = QFileDialog.getSaveFileName(
            self, t("Save weights"), "weights.txt", t(_FILE_FILTER)
        )
        if chosen:
            self.export_file(Path(chosen))
