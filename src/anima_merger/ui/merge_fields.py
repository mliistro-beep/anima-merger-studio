"""The input fields of the Merge page: they make a `MergeForm` and can be filled from one.

Everything the user can choose is here; what to do with it (check, start, recipe) is in
`merge_page`. Each row is a label, the input and a "?" with the card of the option, registered
with the mode controller: the fields that only experts need are advanced. A field that depends on
another (the third model, the preset or the seed) is shown or hidden with `set_wanted`, never
directly, so Simple mode and the page agree. The words come from `viewmodel/merge_choices`.
"""

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from anima_merger.core.methods_registry import method_info
from anima_merger.core.weights_presets import PRESETS
from anima_merger.guide.labels import from_core_reliability, reliability_text
from anima_merger.i18n import N_, t
from anima_merger.ui.widgets.block_weights import BlockWeightsWidget
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.viewmodel.merge_bounds import bounds_state
from anima_merger.viewmodel.merge_choices import (
    method_label,
    method_names,
    method_words,
    models_range,
    preset_description,
    preset_words,
    role_text,
)
from anima_merger.viewmodel.merge_form import (
    DEFAULT_METHOD,
    KEEP_PRECISION,
    MODEL_SLOTS,
    NEW_BLOCKS_MODES,
    PRECISIONS,
    MergeForm,
    WeightsSource,
)
from anima_merger.viewmodel.merge_hidden import hidden_note
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.output_folders import OutputKind, output_start

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_NO_PRESET = N_("No preset")
_SOURCE_WORDS = {
    WeightsSource.PRESET: N_("A preset: a shape over the blocks"),
    WeightsSource.MANUAL: N_("By block: boxes and text"),
    WeightsSource.RANDOM: N_("Random: repeatable, from a seed"),
}
_LARGEST_FIRST = N_("Put the largest model (the one with the most blocks) first, as A.")
_USE_PRESET = N_("Use a preset instead")


class MergeFields(QWidget):
    changed = Signal()  # any value or any block count of a model changed

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._rows: dict[str, list[QWidget]] = {}
        self._labels: dict[str, QLabel] = {}
        self._loading = False
        self._grid = QGridLayout(self)
        self._grid.setColumnStretch(1, 1)
        self._build_models()
        self._build_method()
        self._build_weights()
        self._build_options()
        self._build_output()
        context.modes.mode_changed.connect(self._on_mode_changed)
        self._fill_methods(DEFAULT_METHOD)
        self._refresh()

    # -- reading ------------------------------------------------------------------------------

    def _source(self) -> WeightsSource:
        return WeightsSource(self.source_combo.currentData())

    def _method(self) -> str:
        return str(self.method_combo.currentData())

    def current_form(self) -> MergeForm:
        """The form as shown. A model field that the method does not use (the third, for a
        two-model method) is left out, even if something is typed in it."""
        texts = [picker.path() for picker in self.pickers]
        if models_range(self._method())[1] < MODEL_SLOTS:
            texts[2] = ""
        return MergeForm(
            model_a=texts[0],
            model_b=texts[1],
            model_c=texts[2],
            method=self._method(),
            source=self._source(),
            weights_text=self.weights.text(),
            preset=str(self.preset_combo.currentData()),
            seed=self.seed_edit.text(),
            low=self.low_edit.text(),
            high=self.high_edit.text(),
            precision=str(self.precision_combo.currentData()),
            keep_prefix=self.keep_prefix_check.isChecked(),
            new_blocks=str(self.new_blocks_combo.currentData()),
            no_hash=self.no_hash_check.isChecked(),
            out=self.output.path(),
        )

    def block_counts(self) -> tuple[int | None, ...]:
        return tuple(picker.block_count() for picker in self.pickers)

    # -- filling ------------------------------------------------------------------------------

    def set_form(self, form: MergeForm, *, weights_block_count: int | None = None) -> None:
        """Show `form` (a recipe that was loaded). `weights_block_count` is the layout the
        weights text is written for, set first so that the text is read for it."""
        self._loading = True
        try:
            if weights_block_count is not None:
                self.weights.set_block_count(weights_block_count)
            for picker, text in zip(
                self.pickers, (form.model_a, form.model_b, form.model_c), strict=True
            ):
                picker.set_path(text)
            self._fill_methods(form.method)
            self._select(self.source_combo, form.source.value)
            self.weights.set_text(form.weights_text)
            self._select(self.preset_combo, form.preset)
            for edit, text in (
                (self.seed_edit, form.seed),
                (self.low_edit, form.low),
                (self.high_edit, form.high),
            ):
                edit.setText(text)
            self._select(self.precision_combo, form.precision)
            self._select(self.new_blocks_combo, form.new_blocks)
            self.keep_prefix_check.setChecked(form.keep_prefix)
            self.no_hash_check.setChecked(form.no_hash)
        finally:
            self._loading = False
        self._refresh()
        self.changed.emit()

    @staticmethod
    def _select(combo: QComboBox, data: object) -> None:
        index = combo.findData(data)
        if index >= 0:
            combo.setCurrentIndex(index)

    # -- building -----------------------------------------------------------------------------

    def _row(
        self,
        key: str,
        text: str,
        widget: QWidget,
        help_key: str,
        *,
        advanced: bool,
    ) -> None:
        label = plain_label(text)
        self._labels[key] = label
        help_button = HelpButton(help_key, self._context.language)
        row = self._grid.rowCount()
        self._grid.addWidget(label, row, 0)
        self._grid.addWidget(widget, row, 1)
        self._grid.addWidget(help_button, row, 2)
        parts = [label, widget, help_button]
        self._rows[key] = parts
        self._context.modes.register(f"merge.{key}", parts, advanced=advanced)

    def _note(self, key: str, *, advanced: bool = False) -> QLabel:
        """A line of explanation under a field (one row, in the column of the inputs)."""
        label = plain_label(wrap=True)
        row = self._grid.rowCount()
        self._grid.addWidget(label, row, 1)
        self._rows[key] = [label]
        self._context.modes.register(f"merge.{key}", [label], advanced=advanced)
        return label

    def _build_models(self) -> None:
        self.pickers = [
            ModelPicker(
                t("Model {letter}", letter=chr(ord("A") + index)),
                "checkpoint",
                settings_path=self._context.settings_path,
            )
            for index in range(MODEL_SLOTS)
        ]
        for index, picker in enumerate(self.pickers):
            self._row(f"model-{index}", "", picker, "merge.models", advanced=False)
            picker.block_count_changed.connect(lambda _count: self._on_change())
            picker.cleared.connect(self._on_change)
            picker.picker.edit.textChanged.connect(self._on_change)
        self.pickers[0].block_count_changed.connect(
            lambda count: self.weights.set_block_count(count)
        )
        self.largest_first_label = plain_label(t(_LARGEST_FIRST), wrap=True)
        self._row(
            "largest-first",
            "",
            self.largest_first_label,
            "merge.limit.largest-first",
            advanced=False,
        )

    def _build_method(self) -> None:
        self.method_combo = QComboBox()
        self.method_combo.setAccessibleName(t("Method"))
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        self._row("method", t("Method"), self.method_combo, "merge.method", advanced=False)
        self.method_words_label = self._note("method-words")

    def _build_weights(self) -> None:
        self.source_combo = QComboBox()
        self.source_combo.setAccessibleName(t("How the weights are given"))
        for source in _SOURCE_WORDS:
            self.source_combo.addItem(t(_SOURCE_WORDS[source]), source.value)
        self.source_combo.currentIndexChanged.connect(self._on_change)
        self._row("weights-source", t("Weights"), self.source_combo, "merge.weights", advanced=True)
        self.preset_combo = QComboBox()
        self.preset_combo.setAccessibleName(t("Weights preset"))
        self.preset_combo.addItem(t(_NO_PRESET), "")
        for name in PRESETS:
            self.preset_combo.addItem(name, name)
            self.preset_combo.setItemData(
                self.preset_combo.count() - 1,
                preset_description(name),
                Qt.ItemDataRole.ToolTipRole,
            )
        self.preset_combo.currentIndexChanged.connect(self._on_change)
        self._row("preset", t("Preset"), self.preset_combo, "merge.preset", advanced=False)
        self.preset_words_label = self._note("preset-words")
        self.weights = BlockWeightsWidget(
            28, may_be_empty=True, settings_path=self._context.settings_path
        )
        self.weights.weights_changed.connect(lambda _weights: self._on_change())
        self._row("weights", t("Block weights"), self.weights, "merge.weights", advanced=True)
        self.seed_edit = self._text_row(
            "seed", t("Seed of random weights"), "merge.random-seed", "42", True
        )
        self.low_edit = self._text_row("low", t("Lower value"), "merge.low", "0", True)
        self.high_edit = self._text_row("high", t("Upper value"), "merge.high", "1", False)
        self.bounds_note = self._note("bounds-note")
        self.hidden_note = self._note("hidden-note")
        self.use_preset_button = QPushButton(t(_USE_PRESET))
        self.use_preset_button.clicked.connect(self._use_preset)
        self._grid.addWidget(self.use_preset_button, self._grid.rowCount(), 1)
        self._rows["use-preset"] = [self.use_preset_button]
        self._context.modes.register("merge.use-preset", [self.use_preset_button], advanced=False)

    def _text_row(self, key: str, text: str, help_key: str, hint: str, advanced: bool) -> QLineEdit:
        edit = QLineEdit()
        edit.setPlaceholderText(hint)
        edit.setAccessibleName(text)
        edit.textChanged.connect(self._on_change)
        self._row(key, text, edit, help_key, advanced=advanced)
        return edit

    def _build_options(self) -> None:
        self.precision_combo = QComboBox()
        self.precision_combo.setAccessibleName(t("Output precision"))
        for name in (KEEP_PRECISION, *PRECISIONS):
            self.precision_combo.addItem(name, name)
        self.new_blocks_combo = QComboBox()
        self.new_blocks_combo.setAccessibleName(t("New blocks"))
        for name in NEW_BLOCKS_MODES:
            self.new_blocks_combo.addItem(name, name)
        self.keep_prefix_check = QCheckBox(t("Keep the key prefix of A"))
        self.no_hash_check = QCheckBox(t("Do not compute the hashes of the sources"))
        for combo in (self.precision_combo, self.new_blocks_combo):
            combo.currentIndexChanged.connect(self._on_change)
        for check in (self.keep_prefix_check, self.no_hash_check):
            check.toggled.connect(self._on_change)
        self._row(
            "precision", t("Precision"), self.precision_combo, "merge.precision", advanced=True
        )
        self._row("keep-prefix", "", self.keep_prefix_check, "merge.keep-prefix", advanced=True)
        self._row(
            "new-blocks", t("New blocks"), self.new_blocks_combo, "merge.new-blocks", advanced=True
        )
        self._row("no-hash", "", self.no_hash_check, "merge.no-hash", advanced=True)

    def _build_output(self) -> None:
        self.output = PathPicker(
            t("Output file"),
            "save",
            t("Where to save the merged model (.safetensors)"),
            t("Safetensors models (*.safetensors)"),
        )
        self.output.set_start_reference(
            output_start(
                self._context.settings_path, lambda: OutputKind.CHECKPOINT, self.pickers[0].path
            )
        )
        self.output.edit.textChanged.connect(self._on_change)
        self._row("out", t("Output file"), self.output, "merge.out", advanced=False)

    # -- reacting -----------------------------------------------------------------------------

    def _on_change(self, *_unused: object) -> None:
        if self._loading:
            return
        self._refresh()
        self.changed.emit()

    def _on_method_changed(self, _index: int) -> None:
        self._on_change()

    def _on_mode_changed(self, _mode: object) -> None:
        self._fill_methods(self._method())
        self._on_change()

    def _use_preset(self) -> None:
        self._select(self.source_combo, WeightsSource.PRESET.value)

    def _fill_methods(self, current: str) -> None:
        """List the methods of the mode (the three of Simple, or all) and select `current`."""
        simple = self._context.modes.mode() is UiMode.SIMPLE
        self.method_combo.blockSignals(True)
        try:
            self.method_combo.clear()
            for name in method_names(simple=simple, current=current):
                self.method_combo.addItem(method_label(name), name)
            self._select(self.method_combo, current)
        finally:
            self.method_combo.blockSignals(False)

    def _want(self, key: str, wanted: bool) -> None:
        for widget in self._rows[key]:
            self._context.modes.set_wanted(widget, wanted)

    def _refresh(self) -> None:
        """The labels and the fields that follow the method and the way weights are given."""
        method = self._method()
        low, high = models_range(method)
        for index in range(MODEL_SLOTS):
            self._labels[f"model-{index}"].setText(t("Model {role}", role=role_text(method, index)))
        self._want("model-2", high >= MODEL_SLOTS)
        info = method_info(method)
        language = self._context.language()
        reliability = reliability_text(language, from_core_reliability(info.reliability))
        self.method_words_label.setText(
            t(
                "{words} Reliability: {reliability}.",
                words=method_words(language, method),
                reliability=reliability,
            )
        )
        form = self.current_form()
        source = form.source
        simple = self._context.modes.mode() is UiMode.SIMPLE
        by_preset = source is WeightsSource.PRESET
        bounds = bounds_state(form)
        self._want("preset", by_preset)
        self._want("preset-words", by_preset)
        self._want("weights", source is WeightsSource.MANUAL)
        self._want("seed", source is WeightsSource.RANDOM)
        self._want("low", bounds.applies)
        self._want("high", bounds.applies)
        for edit, enabled in (
            (self.low_edit, bounds.low_enabled),
            (self.high_edit, bounds.high_enabled),
        ):
            edit.setEnabled(enabled or not bounds.applies)
            edit.setToolTip("" if enabled else bounds.reason)
        self.bounds_note.setText(bounds.reason)
        self._want(
            "bounds-note", bool(bounds.reason) and (bounds.reason_in_simple_mode or not simple)
        )
        note = hidden_note(form) if simple else ""
        self.hidden_note.setText(note)
        self._want("hidden-note", bool(note))
        self._want("use-preset", not by_preset and simple)
        self.preset_words_label.setText(
            preset_words(str(self.preset_combo.currentData()), language)
        )
