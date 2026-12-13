"""The input fields of the Merge LoRA page: they make a `LoraMergeForm` and can be filled from one.

Everything the user can choose is here; what to do with it (check, start, recipe) is in
`lora_merge_page`. Each row is a label, the input and a "?" with the card of the option, registered
with the mode controller: Simple mode shows the list of LoRAs with their strength, the mode, the
rank and the output; the block weights and the generation of each LoRA (in `widgets/lora_list`),
the rank method and its number, the text encoder, the metadata, the format, the precision and the
hashes are advanced. There is no checkpoint: the block weights of every LoRA are written for the
generation the merge ends in, which this page works out from the files as the command does
(`viewmodel.lora_merge_generations`) and hands to the list; until every file is known the weights
buttons wait. The rank is asked for only with the svd mode, the rank method only with svd, its
number only with a method that takes one: the other fields stay as they are, switched off, and
are not sent. Nothing is ever changed on the user's behalf.
"""

from typing import TYPE_CHECKING, Final

from PySide6.QtWidgets import QCheckBox, QGridLayout, QWidget

from anima_merger.i18n import N_, t
from anima_merger.ui.operation_page import OperationFields
from anima_merger.ui.rank_rule_widgets import make_rank_rule_widgets
from anima_merger.ui.widgets.choice_combo import ChoiceCombo
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.lora_list import LoraList, LoraListSettings
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.viewmodel.lora_merge_form import (
    FIXED_METHOD,
    KEEP_PRECISION,
    LORA_FORMATS,
    MAX_LORAS,
    METADATA_MODES,
    PRECISIONS,
    SVD_MODE,
    LoraMergeForm,
)
from anima_merger.viewmodel.lora_merge_generations import made_for_list, target_blocks
from anima_merger.viewmodel.lora_merge_hidden import hidden_note
from anima_merger.viewmodel.lora_merge_validation import duplicate_notes, generation_notes
from anima_merger.viewmodel.model_summary import FileFacts
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.output_folders import OutputKind, output_start

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_NO_LAYOUT = N_(
    "Choose usable LoRAs first: the block weights are written for the generation the merge "
    "ends in, which depends on every LoRA in the list."
)
_AT_LIMIT = N_(
    "A merge takes at most {maximum} LoRAs. Remove one, or merge them in two steps (the "
    "result of the first is a LoRA of the second)."
)
_ADD_TIP = N_(
    "Add a LoRA at the end of the list: their updates add up, so the order does not change the sum."
)
_MODE_WORDS: Final = {
    "concat": N_(
        "Concat puts the ranks of the LoRAs side by side. Nothing is lost, and the file is "
        "about as large as the sum of the LoRAs. Reliability: certo, on the weights."
    ),
    "svd": N_(
        "SVD reduces the sum of the LoRAs to the rank you choose and loses the smaller parts. "
        "Reliability: certo for the measure of what is kept, da verificare su Anima for what "
        "the loss does to the images."
    ),
}
_RANK_PLACEHOLDER = N_("Required with SVD, for example 32")


def _count_text(count: int) -> str:
    return t("{count} of {maximum} LoRAs; their updates add up.", count=count, maximum=MAX_LORAS)


def _list_settings() -> LoraListSettings:
    return LoraListSettings(
        "lora-merge",
        MAX_LORAS,
        t(_AT_LIMIT, maximum=MAX_LORAS),
        t(_ADD_TIP),
        t(_NO_LAYOUT),
        _count_text,
    )


def _items(values: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(value, value) for value in values]


class LoraMergeFields(OperationFields):
    PAGE_KEY = "lora-merge"

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._loading = True  # nothing is announced while the fields are built
        self._rows: dict[str, list[QWidget]] = {}
        self._grid = QGridLayout(self)
        self._grid.setColumnStretch(1, 1)
        self._build_inputs()
        self._build_rank()
        self._build_options()
        self._build_output()
        self._loading = False
        context.modes.mode_changed.connect(self._on_mode_changed)
        self._refresh()

    # -- reading ------------------------------------------------------------------------------

    def current_form(self) -> LoraMergeForm:
        return LoraMergeForm(
            loras=self.lora_list.rows(),
            mode=self.mode_combo.value(),
            rank=self.rank_edit.text(),
            rank_method=self.method_combo.value(),
            rank_param=self.param_edit.text(),
            no_te=self.no_te_check.isChecked(),
            metadata=self.metadata_combo.value(),
            file_format=self.format_combo.value(),
            precision=self.precision_combo.value(),
            no_hash=self.no_hash_check.isChecked(),
            out=self.output.path(),
        )

    def lora_counts(self) -> tuple[int | None, ...]:
        return self.lora_list.block_counts()

    def lora_facts(self) -> tuple[FileFacts | None, ...]:
        return self.lora_list.facts()

    def pickers(self) -> list[ModelPicker]:
        """The pickers in the order of a recipe's files: the LoRAs."""
        return self.lora_list.pickers()

    def target_blocks(self) -> int | None:
        """The generation the merge ends in, or None while a file is not known."""
        rows = self.lora_list.rows()
        return target_blocks(made_for_list(rows, self.lora_counts(), self.lora_facts()))

    # -- filling ------------------------------------------------------------------------------

    def set_form(self, form: LoraMergeForm) -> None:
        """Show `form` (a recipe that was loaded); one change is announced at the end."""
        self._loading = True
        try:
            self.lora_list.set_rows(form.loras)
            self.mode_combo.select(form.mode)
            self.rank_edit.setText(form.rank)
            self.method_combo.select(form.rank_method)
            self.param_edit.setText(form.rank_param)
            self.no_te_check.setChecked(form.no_te)
            self.metadata_combo.select(form.metadata)
            self.format_combo.select(form.file_format)
            self.precision_combo.select(form.precision)
            self.no_hash_check.setChecked(form.no_hash)
            self.output.set_path(form.out)
        finally:
            self._loading = False
        self._refresh()
        self.changed.emit()

    # -- building -----------------------------------------------------------------------------

    def _build_inputs(self) -> None:
        self.lora_list = LoraList(
            self._context.language,
            self._context.modes,
            _list_settings(),
            settings_path=self._context.settings_path,
        )
        self.lora_list.changed.connect(self._on_change)
        self._grid.addWidget(plain_label(t("LoRAs"), bold=True), self._grid.rowCount(), 0)
        self._grid.addWidget(self.lora_list, self._grid.rowCount(), 0, 1, 3)
        self.lora_list.add_row()
        self.lora_list.add_row()
        self.duplicate_label = self._note("duplicates")
        self.generation_label = self._note("generations")

    def _build_rank(self) -> None:
        modes = [
            ("concat", t("Concat (side by side, loses nothing)")),
            (SVD_MODE, t("SVD (reduce to a rank)")),
        ]
        self.mode_combo = ChoiceCombo(modes, t("Mode"))
        self.mode_combo.currentIndexChanged.connect(self._on_change)
        self._row("mode", t("Mode"), self.mode_combo, "lora-merge.mode", advanced=False)
        self.mode_words_label = self._note("mode-words")
        widgets = make_rank_rule_widgets(t(_RANK_PLACEHOLDER), self._on_change)
        self.rank_edit = widgets.rank_edit
        self._row("rank", t("Rank"), self.rank_edit, "lora-merge.rank", advanced=False)
        self.method_combo = widgets.method_combo
        self._row(
            "rank-method",
            t("Rank method"),
            self.method_combo,
            "lora-merge.rank-method",
            advanced=True,
        )
        self.param_edit = widgets.param_edit
        self._row(
            "rank-param",
            t("Number of the method"),
            self.param_edit,
            "lora-merge.rank-param",
            advanced=True,
        )

    def _build_options(self) -> None:
        self.no_te_check = QCheckBox(t("Leave the text encoder part out"))
        self.no_hash_check = QCheckBox(t("Do not compute the hashes of the sources"))
        for check in (self.no_te_check, self.no_hash_check):
            check.toggled.connect(self._on_change)
        self.metadata_combo = ChoiceCombo(_items(METADATA_MODES), t("Metadata"))
        self.format_combo = ChoiceCombo(_items(LORA_FORMATS), t("Format"))
        self.precision_combo = ChoiceCombo(
            _items((KEEP_PRECISION, *PRECISIONS)), t("Output precision")
        )
        for combo in (self.metadata_combo, self.format_combo, self.precision_combo):
            combo.currentIndexChanged.connect(self._on_change)
        self._row("no-te", "", self.no_te_check, "lora-merge.no-te", advanced=True)
        self._row(
            "metadata", t("Metadata"), self.metadata_combo, "lora-merge.metadata", advanced=True
        )
        self._row("format", t("Format"), self.format_combo, "lora-merge.format", advanced=True)
        self._row(
            "precision",
            t("Precision"),
            self.precision_combo,
            "lora-merge.precision",
            advanced=True,
        )
        self._row("no-hash", "", self.no_hash_check, "lora-merge.no-hash", advanced=True)

    def _first_lora_path(self) -> str:
        """The file of the first LoRA of the list, or nothing while the list is empty."""
        pickers = self.lora_list.pickers()
        return pickers[0].path() if pickers else ""

    def _build_output(self) -> None:
        self.output = PathPicker(
            t("Output file"),
            "save",
            t("Where to save the merged LoRA (.safetensors)"),
            t("Safetensors models (*.safetensors)"),
        )
        self.output.set_start_reference(
            output_start(
                self._context.settings_path, lambda: OutputKind.LORA, self._first_lora_path
            )
        )
        self.output.edit.textChanged.connect(self._on_change)
        self._row("out", t("Output file"), self.output, "lora-merge.out", advanced=False)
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
        counts, facts = self.lora_counts(), self.lora_facts()
        self.lora_list.set_layout_block_count(self.target_blocks())
        svd = form.mode == SVD_MODE
        self.rank_edit.setEnabled(svd)
        self.method_combo.setEnabled(svd)
        self.param_edit.setEnabled(svd and form.rank_method != FIXED_METHOD)
        self._show_note(
            self.mode_words_label, t(_MODE_WORDS[form.mode]) if form.mode in _MODE_WORDS else ""
        )
        self._show_note(self.duplicate_label, " ".join(duplicate_notes(form)))
        self._show_note(self.generation_label, " ".join(generation_notes(form, counts, facts)))
        simple = self._context.modes.mode() is UiMode.SIMPLE
        self._show_note(self.hidden_note, hidden_note(form) if simple else "")
