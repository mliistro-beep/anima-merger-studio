"""The input fields of the Fix conflict page: they make a `CompatFixForm`, and fill from one.

Everything the user can choose is here; what to do with it (check, start, recipe, the hand-overs)
is in `compat_fix_page`. Each row is a label, the input and a "?" with the card of the option,
registered with the mode controller. Simple mode shows the reference, the LoRA to fix, the amount
and the output (decision of the user, 2026-11-20); the side, the directions, the blocks, the
generation of each LoRA, the precision, the metadata, the hash and the JSON report are advanced.
The generations below what the blocks of a file need are switched off with the reason as a
tooltip. Nothing is ever changed on the user's behalf: a value that stops fitting stays selected,
and the form check says what is wrong. Under the fields, a line says where the two LoRAs came
from after a hand-over from the Compatibility page, until one of them is changed.
"""

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QLineEdit, QWidget

from anima_merger.core.arch import GENERATIONS
from anima_merger.i18n import t
from anima_merger.ui.operation_page import OperationFields
from anima_merger.ui.widgets.choice_combo import ChoiceCombo
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.viewmodel.compat_fix_form import (
    AUTOMATIC,
    DEFAULT_AMOUNT,
    KEEP_PRECISION,
    METADATA_MODES,
    PRECISIONS,
    CompatFixForm,
)
from anima_merger.viewmodel.compat_fix_handoff import FixPair, apply_pair, handoff_note
from anima_merger.viewmodel.compat_fix_hidden import hidden_note
from anima_merger.viewmodel.compat_fix_validation import FileState
from anima_merger.viewmodel.convert_choices import source_choices
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.output_folders import OutputKind, output_start

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext


def _items(values: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(value, value) for value in values]


class CompatFixFields(OperationFields):
    PAGE_KEY = "compat-fix"

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._loading = True  # nothing is announced while the fields are built
        self._handed: FixPair | None = None  # the pair of the last hand-over, while it holds
        self._rows: dict[str, list[QWidget]] = {}
        self._grid = QGridLayout(self)
        self._grid.setColumnStretch(1, 1)
        self._build_files()
        self._build_fix()
        self._build_generations()
        self._build_output()
        self._loading = False
        context.modes.mode_changed.connect(self._on_mode_changed)
        self._refresh()

    # -- reading ------------------------------------------------------------------------------

    def current_form(self) -> CompatFixForm:
        return CompatFixForm(
            reference=self.reference.path(),
            fix=self.fix.path(),
            out=self.output.path(),
            amount=self.amount_edit.text(),
            side=self.side_combo.value(),
            directions=self.directions_edit.text(),
            blocks=self.blocks_edit.text(),
            precision=self.precision_combo.value(),
            metadata=self.metadata_combo.value(),
            no_hash=self.no_hash_check.isChecked(),
            reference_blocks=self.reference_blocks_combo.value(),
            fix_blocks=self.fix_blocks_combo.value(),
            json=self.json.path(),
        )

    def reference_state(self) -> FileState:
        return FileState(self.reference.block_count(), self.reference.facts())

    def fix_state(self) -> FileState:
        return FileState(self.fix.block_count(), self.fix.facts())

    def pickers(self) -> list[ModelPicker]:
        """The pickers in the order of a recipe's files: the reference, then the LoRA to fix."""
        return [self.reference, self.fix]

    # -- filling ------------------------------------------------------------------------------

    def set_form(self, form: CompatFixForm) -> None:
        """Show `form` (a recipe that was loaded); one change is announced at the end."""
        self._loading = True
        try:
            self.reference.set_path(form.reference)
            self.fix.set_path(form.fix)
            self.output.set_path(form.out)
            self.amount_edit.setText(form.amount)
            self.side_combo.select(form.side)
            self.directions_edit.setText(form.directions)
            self.blocks_edit.setText(form.blocks)
            self.precision_combo.select(form.precision)
            self.metadata_combo.select(form.metadata)
            self.no_hash_check.setChecked(form.no_hash)
            self.reference_blocks_combo.select(form.reference_blocks)
            self.fix_blocks_combo.select(form.fix_blocks)
            self.json.set_path(form.json)
        finally:
            self._loading = False
        self._refresh()
        self.changed.emit()

    def receive(self, pair: FixPair) -> None:
        """Show the two LoRAs of a hand-over from the Compatibility page, with the line that says
        where they come from; every other choice stays."""
        self._handed = pair
        self.set_form(apply_pair(self.current_form(), pair))

    # -- building -----------------------------------------------------------------------------

    def _picker(self, key: str, label: str, help_key: str) -> ModelPicker:
        picker = ModelPicker(label, "lora", settings_path=self._context.settings_path)
        picker.picker.edit.textChanged.connect(self._on_change)
        picker.facts_changed.connect(self._on_change)
        self._row(key, label, picker, help_key, advanced=False)
        return picker

    def _build_files(self) -> None:
        self.reference = self._picker(
            "reference", t("Reference (kept as it is)"), "compat-fix.keep"
        )
        self.fix = self._picker("fix", t("LoRA to fix"), "compat-fix.fix")
        self._build_handoff_note()

    def _build_handoff_note(self) -> None:
        """The line of a hand-over, with the card that says why the strengths do not come."""
        self.handoff_label = plain_label(wrap=True)
        self.handoff_box = QWidget()
        line = QHBoxLayout(self.handoff_box)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.handoff_label, 1)
        line.addWidget(HelpButton("compat-fix.limit.strength-one", self._context.language))
        self._grid.addWidget(self.handoff_box, self._grid.rowCount(), 1)
        self._rows["handoff-note"] = [self.handoff_box]
        self._context.modes.register(
            f"{self.PAGE_KEY}.handoff-note", [self.handoff_box], advanced=False
        )

    def _build_fix(self) -> None:
        self.amount_edit = QLineEdit(DEFAULT_AMOUNT)
        self.amount_edit.setPlaceholderText(t("From 0 to 1, for example 1 or 0.33"))
        self.amount_edit.setAccessibleName(t("Amount"))
        self.amount_edit.textChanged.connect(self._on_change)
        self._row("amount", t("Amount"), self.amount_edit, "compat-fix.amount", advanced=False)
        self.side_combo = ChoiceCombo(
            [
                ("output", t("Output: changes the up matrices (default)")),
                ("input", t("Input: changes the down matrices, as in the paper")),
            ],
            t("Side"),
        )
        self.side_combo.currentIndexChanged.connect(self._on_change)
        self._row("side", t("Side"), self.side_combo, "compat-fix.side", advanced=True)
        self.directions_edit = QLineEdit()
        self.directions_edit.setPlaceholderText(t("Empty: all of them, or a number such as 4"))
        self.directions_edit.setAccessibleName(t("Directions"))
        self.blocks_edit = QLineEdit()
        self.blocks_edit.setPlaceholderText(t("Empty: every block, or for example 0-13,20"))
        self.blocks_edit.setAccessibleName(t("Blocks to correct"))
        for edit in (self.directions_edit, self.blocks_edit):
            edit.textChanged.connect(self._on_change)
        self._row(
            "directions",
            t("Directions"),
            self.directions_edit,
            "compat-fix.directions",
            advanced=True,
        )
        self._row(
            "blocks", t("Blocks to correct"), self.blocks_edit, "compat-fix.blocks", advanced=True
        )

    def _generation_combo(self, accessible: str) -> ChoiceCombo:
        blocks = [(str(count), t("{blocks} blocks", blocks=count)) for count in GENERATIONS]
        combo = ChoiceCombo([(AUTOMATIC, t("Automatic")), *blocks], accessible)
        combo.currentIndexChanged.connect(self._on_change)
        return combo

    def _build_generations(self) -> None:
        self.reference_blocks_combo = self._generation_combo(t("Reference made for"))
        self.fix_blocks_combo = self._generation_combo(t("LoRA to fix made for"))
        self._row(
            "reference-blocks",
            t("Reference made for"),
            self.reference_blocks_combo,
            "compat-fix.keep-source-blocks",
            advanced=True,
        )
        self._row(
            "fix-blocks",
            t("LoRA to fix made for"),
            self.fix_blocks_combo,
            "compat-fix.fix-source-blocks",
            advanced=True,
        )

    def _build_output(self) -> None:
        self.precision_combo = ChoiceCombo(
            _items((KEEP_PRECISION, *PRECISIONS)), t("Output precision")
        )
        self.metadata_combo = ChoiceCombo(_items(METADATA_MODES), t("Metadata"))
        for combo in (self.precision_combo, self.metadata_combo):
            combo.currentIndexChanged.connect(self._on_change)
        self.no_hash_check = QCheckBox(t("Do not compute the hash of the sources"))
        self.no_hash_check.toggled.connect(self._on_change)
        self.json = PathPicker(
            t("JSON report"),
            "save",
            t("Where to save the full report (.json), if you want one"),
            t("JSON files (*.json)"),
        )
        self.json.edit.textChanged.connect(self._on_change)
        for key, label, widget, help_key in (
            ("precision", t("Precision"), self.precision_combo, "compat-fix.precision"),
            ("metadata", t("Metadata"), self.metadata_combo, "compat-fix.metadata"),
            ("no-hash", "", self.no_hash_check, "compat-fix.no-hash"),
            ("json", t("JSON report"), self.json, "compat-fix.json"),
        ):
            self._row(key, label, widget, help_key, advanced=True)
        self.output = PathPicker(
            t("Output file"),
            "save",
            t("Where to save the fixed LoRA (.safetensors)"),
            t("Safetensors models (*.safetensors)"),
        )
        self.output.set_start_reference(
            output_start(self._context.settings_path, lambda: OutputKind.LORA, self.fix.path)
        )
        self.output.edit.textChanged.connect(self._on_change)
        self._row("out", t("Output file"), self.output, "compat-fix.out", advanced=False)
        self.hidden_note = self._note("hidden-note")

    # -- reacting -----------------------------------------------------------------------------

    def _on_mode_changed(self, _mode: object) -> None:
        self._refresh()

    def _on_change(self, *_unused: object) -> None:
        if self._loading:
            return
        self._refresh()
        self.changed.emit()

    def _handoff_text(self, form: CompatFixForm) -> str:
        """The line of the last hand-over, while its two LoRAs are still the ones of the form."""
        pair = self._handed
        if pair is None or (form.reference, form.fix) != (pair.reference, pair.fix):
            self._handed = None
            return ""
        return handoff_note(pair)

    def _refresh(self) -> None:
        form = self.current_form()
        self.reference_blocks_combo.apply(source_choices(self.reference.facts()))
        self.fix_blocks_combo.apply(source_choices(self.fix.facts()))
        text = self._handoff_text(form)
        self.handoff_label.setText(text)
        self._context.modes.set_wanted(self.handoff_box, bool(text))
        simple = self._context.modes.mode() is UiMode.SIMPLE
        self._show_note(self.hidden_note, hidden_note(form) if simple else "")
