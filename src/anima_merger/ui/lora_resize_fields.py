"""The input fields of the Resize LoRA page: they make a `LoraResizeForm`, and fill from one.

Everything the user can choose is here; what to do with it (check, start, recipe) is in
`lora_resize_page`. Each row is a label, the input and a "?" with the card of the option,
registered with the mode controller: Simple mode shows the LoRA, the rank and the output file; the
rank method and its number, the generation the LoRA was made for, leaving the text encoder part
out, the metadata, the format, the precision, the hash and the table file are advanced. The rank
is needed with the fixed method and is only the most a module may get with another one, so a note
under it says which; the number of the method is on only for a method that takes one (the other
fields stay as they are, switched off, and are not sent). The generations below what the blocks of
the file need are switched off with the reason as a tooltip. Nothing is ever changed on the
user's behalf: a value that stops fitting stays selected, and the form check says what is wrong.
"""

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QCheckBox, QGridLayout, QWidget

from anima_merger.core.arch import GENERATIONS
from anima_merger.i18n import N_, t
from anima_merger.ui.operation_page import OperationFields
from anima_merger.ui.rank_rule_widgets import make_rank_rule_widgets
from anima_merger.ui.widgets.choice_combo import ChoiceCombo
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.viewmodel.convert_choices import source_choices
from anima_merger.viewmodel.lora_resize_form import (
    AUTOMATIC,
    FIXED_METHOD,
    KEEP_PRECISION,
    LORA_FORMATS,
    METADATA_MODES,
    PRECISIONS,
    LoraResizeForm,
)
from anima_merger.viewmodel.lora_resize_hidden import hidden_note
from anima_merger.viewmodel.lora_row_checks import lora_floor
from anima_merger.viewmodel.model_summary import FileFacts
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.output_folders import OutputKind, output_start

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

# By the rank method: True for one that follows the singular values, False for the fixed one.
_RANK_WORDS = {
    False: N_(
        "Every module gets this rank. A module that has less keeps its own rank (a resize never "
        "raises a rank), so a rank above the ones of the file changes nothing. Reliability: "
        "certo."
    ),
    True: N_(
        "The rank is the most a module may get: each module takes the rank its own singular "
        "values call for, never above its own. If you leave it empty, the largest rank in the "
        "file is the most. Reliability: certo for the ranks, da verificare su Anima for what "
        "the rule does to the images."
    ),
}
_RANK_PLACEHOLDERS = {
    False: N_("Required with the fixed method, for example 16"),
    True: N_("Optional: the most a module may get"),
}


def _items(values: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(value, value) for value in values]


class LoraResizeFields(OperationFields):
    PAGE_KEY = "lora-resize"

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._loading = True  # nothing is announced while the fields are built
        self._rows: dict[str, list[QWidget]] = {}
        self._grid = QGridLayout(self)
        self._grid.setColumnStretch(1, 1)
        self._build_input()
        self._build_rank()
        self._build_options()
        self._build_output()
        self._loading = False
        context.modes.mode_changed.connect(self._on_mode_changed)
        self._refresh()

    # -- reading ------------------------------------------------------------------------------

    def current_form(self) -> LoraResizeForm:
        return LoraResizeForm(
            lora=self.lora.path(),
            rank=self.rank_edit.text(),
            rank_method=self.method_combo.value(),
            rank_param=self.param_edit.text(),
            source_blocks=self.source_combo.value(),
            no_te=self.no_te_check.isChecked(),
            metadata=self.metadata_combo.value(),
            file_format=self.format_combo.value(),
            precision=self.precision_combo.value(),
            no_hash=self.no_hash_check.isChecked(),
            csv=self.csv.path(),
            out=self.output.path(),
        )

    def lora_count(self) -> int | None:
        """The smallest generation that holds the LoRA (a LoRA with only text encoder modules
        counts as the base generation, as in the core), or None while it is not known."""
        return lora_floor(self.lora.block_count(), self.lora.facts())

    def lora_facts(self) -> FileFacts | None:
        return self.lora.facts()

    def pickers(self) -> list[ModelPicker]:
        """The pickers in the order of a recipe's files: the LoRA."""
        return [self.lora]

    # -- filling ------------------------------------------------------------------------------

    def set_form(self, form: LoraResizeForm) -> None:
        """Show `form` (a recipe that was loaded); one change is announced at the end."""
        self._loading = True
        try:
            self.lora.set_path(form.lora)
            self.rank_edit.setText(form.rank)
            self.method_combo.select(form.rank_method)
            self.param_edit.setText(form.rank_param)
            self.source_combo.select(form.source_blocks)
            self.no_te_check.setChecked(form.no_te)
            self.metadata_combo.select(form.metadata)
            self.format_combo.select(form.file_format)
            self.precision_combo.select(form.precision)
            self.no_hash_check.setChecked(form.no_hash)
            self.csv.set_path(form.csv)
            self.output.set_path(form.out)
        finally:
            self._loading = False
        self._refresh()
        self.changed.emit()

    # -- building -----------------------------------------------------------------------------

    def _build_input(self) -> None:
        self.lora = ModelPicker(
            t("LoRA to resize"), "lora", settings_path=self._context.settings_path
        )
        self.lora.picker.edit.textChanged.connect(self._on_change)
        self.lora.facts_changed.connect(self._on_change)
        self._row("lora", t("LoRA to resize"), self.lora, "lora-resize.lora", advanced=False)

    def _build_rank(self) -> None:
        widgets = make_rank_rule_widgets(t(_RANK_PLACEHOLDERS[False]), self._on_change)
        self.rank_edit = widgets.rank_edit
        self.method_combo = widgets.method_combo
        self.param_edit = widgets.param_edit
        self._row("rank", t("Rank"), self.rank_edit, "lora-resize.rank", advanced=False)
        self.rank_words_label = plain_label(wrap=True)
        self._row(
            "rank-words",
            "",
            self.rank_words_label,
            "lora-resize.limit.rank-above-file",
            advanced=False,
        )
        self._row(
            "rank-method",
            t("Rank method"),
            self.method_combo,
            "lora-resize.rank-method",
            advanced=True,
        )
        self._row(
            "rank-param",
            t("Number of the method"),
            self.param_edit,
            "lora-resize.rank-param",
            advanced=True,
        )

    def _build_options(self) -> None:
        blocks = [(str(count), t("{blocks} blocks", blocks=count)) for count in GENERATIONS]
        self.source_combo = ChoiceCombo(
            [(AUTOMATIC, t("Automatic")), *blocks], t("Generation the LoRA was made for")
        )
        self.no_te_check = QCheckBox(t("Leave the text encoder part out"))
        self.no_hash_check = QCheckBox(t("Do not compute the hash of the source"))
        self.metadata_combo = ChoiceCombo(_items(METADATA_MODES), t("Metadata"))
        self.format_combo = ChoiceCombo(_items(LORA_FORMATS), t("Format"))
        self.precision_combo = ChoiceCombo(
            _items((KEEP_PRECISION, *PRECISIONS)), t("Output precision")
        )
        for combo in (
            self.source_combo,
            self.metadata_combo,
            self.format_combo,
            self.precision_combo,
        ):
            combo.currentIndexChanged.connect(self._on_change)
        for check in (self.no_te_check, self.no_hash_check):
            check.toggled.connect(self._on_change)
        rows = (
            ("source-blocks", t("Made for"), self.source_combo),
            ("no-te", "", self.no_te_check),
            ("metadata", t("Metadata"), self.metadata_combo),
            ("format", t("Format"), self.format_combo),
            ("precision", t("Precision"), self.precision_combo),
            ("no-hash", "", self.no_hash_check),
        )
        for key, label, widget in rows:
            self._row(key, label, widget, f"lora-resize.{key}", advanced=True)

    def _build_output(self) -> None:
        self.csv = PathPicker(
            t("Table file"),
            "save",
            t("Where to save the table of the modules (.csv), if you want one"),
            t("CSV tables (*.csv)"),
        )
        self.csv.edit.textChanged.connect(self._on_change)
        self._row("csv", t("Table file (CSV)"), self.csv, "lora-resize.csv", advanced=True)
        self.output = PathPicker(
            t("Output file"),
            "save",
            t("Where to save the resized LoRA (.safetensors)"),
            t("Safetensors models (*.safetensors)"),
        )
        self.output.set_start_reference(
            output_start(self._context.settings_path, lambda: OutputKind.LORA, self.lora.path)
        )
        self.output.edit.textChanged.connect(self._on_change)
        self._row("out", t("Output file"), self.output, "lora-resize.out", advanced=False)
        self.hidden_note = self._note("hidden-note")

    # -- reacting -----------------------------------------------------------------------------

    def _on_mode_changed(self, _mode: object) -> None:
        self._refresh()

    def _on_change(self, *_unused: object) -> None:
        if self._loading:
            return
        self._refresh()
        self.changed.emit()

    def _refresh(self) -> None:
        form = self.current_form()
        self.source_combo.apply(source_choices(self.lora_facts()))
        dynamic = form.rank_method != FIXED_METHOD
        self.param_edit.setEnabled(dynamic)
        self.rank_edit.setPlaceholderText(t(_RANK_PLACEHOLDERS[dynamic]))
        self._show_note(self.rank_words_label, t(_RANK_WORDS[dynamic]))
        simple = self._context.modes.mode() is UiMode.SIMPLE
        self._show_note(self.hidden_note, hidden_note(form) if simple else "")
