"""The input fields of the Extract LoRA page: they make a `LoraExtractForm`, and fill from one.

Everything the user can choose is here; what to do with it (check, start, recipe) is in
`lora_extract_page`. Each row is a label, the input and a "?" with the card of the option,
registered with the mode controller: Simple mode shows the two checkpoints, the rank and the
output file; the rank method and its number, the groups added to attention and MLP, the format,
the precision, the hash and the table file are advanced. Both checkpoint fields refuse a LoRA (the
model picker says why). A line under the tuned checkpoint says what the order means, because two
swapped checkpoints give the opposite LoRA without any error. The rank is optional: a note under
it says what an empty field means for the method chosen. The two rank methods the extraction
cannot use stay in the list, switched off with the reason as a tooltip. Nothing is ever changed on
the user's behalf: a value that stops fitting stays selected, and the form check says what is
wrong.
"""

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QCheckBox, QGridLayout, QWidget

from anima_merger.i18n import N_, t
from anima_merger.ui.operation_page import OperationFields
from anima_merger.ui.rank_rule_widgets import make_rank_rule_widgets
from anima_merger.ui.widgets.choice_combo import ChoiceCombo
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.viewmodel.lora_extract_form import (
    DEFAULT_RANK,
    FIXED_METHOD,
    KEEP_PRECISION,
    LORA_FORMATS,
    PRECISIONS,
    LoraExtractForm,
    method_choices,
)
from anima_merger.viewmodel.lora_extract_hidden import hidden_note
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.output_folders import OutputKind, output_start

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

# By the rank method: True for one that follows the singular values, False for the fixed one.
_RANK_WORDS = {
    False: N_(
        "Every module gets this rank; if you leave it empty, {rank}. A module never goes above "
        "its own size. Reliability: certo."
    ),
    True: N_(
        "The rank is the most a module may get: each module takes the rank its own singular "
        "values call for. If you leave it empty the most is {rank}, so raise it (for example "
        "128) or the rule cannot go above {rank}. Reliability: certo for the ranks, da "
        "verificare su Anima for what the rule does to the images."
    ),
}
_RANK_PLACEHOLDERS = {
    False: N_("Optional, {rank} if empty"),
    True: N_("Optional: the most a module may get, {rank} if empty"),
}
_ORDER_WORDS = N_(
    "The LoRA is the tuned checkpoint minus the base: added to the base, it brings it towards the "
    "tuned one. Two swapped checkpoints give the opposite LoRA, and no check can tell. "
    "Reliability: certo."
)


def _items(values: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(value, value) for value in values]


class LoraExtractFields(OperationFields):
    PAGE_KEY = "extract"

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

    def current_form(self) -> LoraExtractForm:
        return LoraExtractForm(
            base=self.base.path(),
            tuned=self.tuned.path(),
            rank=self.rank_edit.text(),
            rank_method=self.method_combo.value(),
            rank_param=self.param_edit.text(),
            adaln=self.adaln_check.isChecked(),
            llm_adapter=self.llm_adapter_check.isChecked(),
            file_format=self.format_combo.value(),
            precision=self.precision_combo.value(),
            no_hash=self.no_hash_check.isChecked(),
            csv=self.csv.path(),
            out=self.output.path(),
        )

    def base_count(self) -> int | None:
        return self.base.block_count()

    def tuned_count(self) -> int | None:
        return self.tuned.block_count()

    def pickers(self) -> list[ModelPicker]:
        """The pickers in the order of a recipe's files: the base, then the tuned checkpoint."""
        return [self.base, self.tuned]

    # -- filling ------------------------------------------------------------------------------

    def set_form(self, form: LoraExtractForm) -> None:
        """Show `form` (a recipe that was loaded); one change is announced at the end."""
        self._loading = True
        try:
            self.base.set_path(form.base)
            self.tuned.set_path(form.tuned)
            self.rank_edit.setText(form.rank)
            self.method_combo.select(form.rank_method)
            self.param_edit.setText(form.rank_param)
            self.adaln_check.setChecked(form.adaln)
            self.llm_adapter_check.setChecked(form.llm_adapter)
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

    def _picker(self, key: str, label: str) -> ModelPicker:
        picker = ModelPicker(label, "checkpoint", settings_path=self._context.settings_path)
        picker.picker.edit.textChanged.connect(self._on_change)
        picker.facts_changed.connect(self._on_change)
        self._row(key, label, picker, f"extract.{key}", advanced=False)
        return picker

    def _build_input(self) -> None:
        self.base = self._picker("base", t("Base checkpoint"))
        self.tuned = self._picker("tuned", t("Tuned checkpoint"))
        self.order_words_label = plain_label(t(_ORDER_WORDS), wrap=True)
        self._row("order-words", "", self.order_words_label, "extract.limit.order", advanced=False)

    def _build_rank(self) -> None:
        widgets = make_rank_rule_widgets(
            t(_RANK_PLACEHOLDERS[False], rank=DEFAULT_RANK), self._on_change
        )
        self.rank_edit = widgets.rank_edit
        self.method_combo = widgets.method_combo
        self.method_combo.apply(method_choices())
        self.param_edit = widgets.param_edit
        self._row("rank", t("Rank"), self.rank_edit, "extract.rank", advanced=False)
        self.rank_words_label = plain_label(wrap=True)
        self._row(
            "rank-words",
            "",
            self.rank_words_label,
            "extract.limit.not-a-lora",
            advanced=False,
        )
        self._row(
            "rank-method",
            t("Rank method"),
            self.method_combo,
            "extract.rank-method",
            advanced=True,
        )
        self._row(
            "rank-param",
            t("Number of the method"),
            self.param_edit,
            "extract.rank-param",
            advanced=True,
        )

    def _build_options(self) -> None:
        self.adaln_check = QCheckBox(t("Extract the adaLN modules too"))
        self.llm_adapter_check = QCheckBox(t("Extract the llm_adapter modules too"))
        self.no_hash_check = QCheckBox(t("Do not compute the hash of the checkpoints"))
        self.format_combo = ChoiceCombo(_items(LORA_FORMATS), t("Format"))
        self.precision_combo = ChoiceCombo(
            _items((KEEP_PRECISION, *PRECISIONS)), t("Output precision")
        )
        for combo in (self.format_combo, self.precision_combo):
            combo.currentIndexChanged.connect(self._on_change)
        for check in (self.adaln_check, self.llm_adapter_check, self.no_hash_check):
            check.toggled.connect(self._on_change)
        rows = (
            ("include-adaln", t("Groups"), self.adaln_check),
            ("include-llm-adapter", "", self.llm_adapter_check),
            ("format", t("Format"), self.format_combo),
            ("precision", t("Precision"), self.precision_combo),
            ("no-hash", "", self.no_hash_check),
        )
        for key, label, widget in rows:
            help_key = "extract.include" if key.startswith("include-") else f"extract.{key}"
            self._row(key, label, widget, help_key, advanced=True)

    def _build_output(self) -> None:
        self.csv = PathPicker(
            t("Table file"),
            "save",
            t("Where to save the table of the modules (.csv), if you want one"),
            t("CSV tables (*.csv)"),
        )
        self.csv.edit.textChanged.connect(self._on_change)
        self._row("csv", t("Table file (CSV)"), self.csv, "extract.csv", advanced=True)
        self.output = PathPicker(
            t("Output file"),
            "save",
            t("Where to save the extracted LoRA (.safetensors)"),
            t("Safetensors models (*.safetensors)"),
        )
        # The inputs are checkpoints: without a folder for LoRAs the window keeps its last one.
        self.output.set_start_reference(
            output_start(self._context.settings_path, lambda: OutputKind.LORA, lambda: "")
        )
        self.output.edit.textChanged.connect(self._on_change)
        self._row("out", t("Output file"), self.output, "extract.out", advanced=False)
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
        dynamic = form.rank_method != FIXED_METHOD
        self.param_edit.setEnabled(dynamic)
        self.rank_edit.setPlaceholderText(t(_RANK_PLACEHOLDERS[dynamic], rank=DEFAULT_RANK))
        self._show_note(self.rank_words_label, t(_RANK_WORDS[dynamic], rank=DEFAULT_RANK))
        simple = self._context.modes.mode() is UiMode.SIMPLE
        self._show_note(self.hidden_note, hidden_note(form) if simple else "")
