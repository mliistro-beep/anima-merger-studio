"""The input fields of the Convert page: they make a `ConvertForm`.

Everything the user can choose is here; what to do with it (start, the result) is in
`convert_page`. Each row is a label, the input and a "?" with the card of the option, registered
with the mode controller. Simple mode shows the file, the operation, the value of that operation
and the output; the generation a LoRA was made for (remap) is advanced. Only the row of the
chosen operation is shown. What the file allows comes from its header (`FileFacts` of the
picker): the operations and values that do not fit are switched off with the reason as a tooltip
and listed in a note. Nothing is ever chosen for the user: a value that stops fitting when the
file changes stays selected, and the form check says what is wrong and what to choose instead.
"""

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QWidget

from anima_merger.i18n import N_, t
from anima_merger.ui.widgets.choice_combo import ChoiceCombo
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.viewmodel.convert_choices import (
    Choice,
    blocks_choices,
    format_choices,
    operation_choices,
    precision_choices,
    prefix_choices,
    source_choices,
)
from anima_merger.viewmodel.convert_form import (
    AUTOMATIC,
    LORA_FORMATS,
    PRECISIONS,
    PREFIXES,
    TARGET_BLOCKS,
    ConvertForm,
    ConvertOperation,
    operation_label,
)
from anima_merger.viewmodel.convert_hidden import hidden_note
from anima_merger.viewmodel.convert_unavailable import (
    reasons_text,
    unavailable_lines,
    unavailable_text,
)
from anima_merger.viewmodel.library_handoff import same_file
from anima_merger.viewmodel.model_summary import FileFacts
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.output_folders import OutputKind, kind_of_converted, output_start

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_VALUE_ROWS = {
    ConvertOperation.PRECISION: "precision",
    ConvertOperation.LORA_FORMAT: "format",
    ConvertOperation.PREFIX: "prefix",
    ConvertOperation.REMAP: "blocks",
}


_SHOW_WHY = N_("Show why")
_HIDE = N_("Hide")
_REASONS_NAME = N_("Reasons for the choices that are off")


def _items(values: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(value, value) for value in values]


class ConvertFields(QWidget):
    changed = Signal()  # any value, or the facts of the file, changed

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._loading = True  # nothing is announced while the fields are built
        self._rows: dict[str, list[QWidget]] = {}
        self._help_buttons: dict[str, HelpButton] = {}
        self._grid = QGridLayout(self)
        self._grid.setColumnStretch(1, 1)
        self._build_inputs()
        self._build_values()
        self._build_output()
        self._loading = False
        context.modes.mode_changed.connect(self._on_mode_changed)
        self._refresh()

    # -- reading ------------------------------------------------------------------------------

    def current_form(self) -> ConvertForm:
        return ConvertForm(
            file=self.file.path(),
            operation=ConvertOperation(self.operation_combo.value()),
            precision=self.precision_combo.value(),
            lora_format=self.format_combo.value(),
            prefix=self.prefix_combo.value(),
            target_blocks=self.blocks_combo.value(),
            source_blocks=self.source_combo.value(),
            out=self.output.path(),
        )

    def facts(self) -> FileFacts | None:
        return self.file.facts()

    # -- building -----------------------------------------------------------------------------

    def set_remap(self, path: Path) -> None:
        """Show the LoRA at `path` ready to be remapped. What was about another file (the output,
        the generation it was made for) goes away; for the same file it stays."""
        if not same_file(self.file.path(), path):
            if self.file.path().strip():
                self.output.set_path("")
            self.source_combo.select(AUTOMATIC)
            self.file.set_path(str(path))
        self.operation_combo.select(ConvertOperation.REMAP.value)

    def _output_kind(self) -> OutputKind | None:
        facts = self.facts()
        return kind_of_converted(
            is_lora=None if facts is None else facts.is_lora,
            remap=self.operation_combo.value() == ConvertOperation.REMAP,
        )

    def _row(self, key: str, text: str, widget: QWidget, help_key: str, *, advanced: bool) -> None:
        label = plain_label(text)
        help_button = HelpButton(help_key, self._context.language)
        row = self._grid.rowCount()
        self._grid.addWidget(label, row, 0)
        self._grid.addWidget(widget, row, 1)
        self._grid.addWidget(help_button, row, 2)
        parts = [label, widget, help_button]
        self._rows[key] = parts
        self._help_buttons[key] = help_button
        self._context.modes.register(f"convert.{key}", parts, advanced=advanced)

    def _note(self, key: str) -> QLabel:
        label = plain_label(wrap=True)
        self._grid.addWidget(label, self._grid.rowCount(), 1)
        self._rows[key] = [label]
        self._context.modes.register(f"convert.{key}", [label], advanced=False)
        return label

    def _build_inputs(self) -> None:
        self.file = ModelPicker(
            t("File to convert"), "any", settings_path=self._context.settings_path
        )
        self.file.picker.edit.textChanged.connect(self._on_change)
        self.file.facts_changed.connect(self._on_change)
        self._row("file", t("File"), self.file, "convert.file", advanced=False)
        operations = [(op.value, operation_label(op)) for op in ConvertOperation]
        self.operation_combo = ChoiceCombo(operations, t("Operation"))
        self.operation_combo.currentIndexChanged.connect(self._on_change)
        self._row(
            "operation",
            t("Operation"),
            self.operation_combo,
            "convert.limit.operation",
            advanced=False,
        )

    def _build_values(self) -> None:
        self.precision_combo = ChoiceCombo(_items(PRECISIONS), t("New precision"))
        self.precision_combo.select("bf16")
        self.format_combo = ChoiceCombo(_items(LORA_FORMATS), t("New LoRA format"))
        self.format_combo.select("peft")
        self.prefix_combo = ChoiceCombo(_items(PREFIXES), t("New key prefix"))
        blocks = [(str(count), t("{blocks} blocks", blocks=count)) for count in TARGET_BLOCKS]
        self.blocks_combo = ChoiceCombo(blocks, t("Target generation"))
        self.blocks_combo.select("40")
        self.source_combo = ChoiceCombo(
            [(AUTOMATIC, t("Automatic")), *blocks], t("Generation the LoRA was made for")
        )
        for combo in self._value_combos():
            combo.currentIndexChanged.connect(self._on_change)
        self._row(
            "precision", t("Precision"), self.precision_combo, "convert.precision", advanced=False
        )
        self._row("format", t("Format"), self.format_combo, "convert.format", advanced=False)
        self._row("prefix", t("Key prefix"), self.prefix_combo, "convert.prefix", advanced=False)
        self._row("blocks", t("Go to"), self.blocks_combo, "remap.blocks", advanced=False)
        self._row(
            "source-blocks",
            t("Made for"),
            self.source_combo,
            "remap.source-blocks",
            advanced=True,
        )
        self._build_reasons()

    def _build_reasons(self) -> None:
        """The number of choices that are off, and a button that opens their reasons."""
        self._reason_lines: tuple[str, ...] = ()
        self.unavailable_label = plain_label(wrap=True)
        self.reasons_button = QPushButton(t(_SHOW_WHY))
        self.reasons_button.setCheckable(True)
        self.reasons_button.setAccessibleName(t(_REASONS_NAME))
        tip = t(
            "Show or hide the reason why each choice that is off is not available for this file."
        )
        self.reasons_button.setToolTip(tip)
        self.reasons_button.setAccessibleDescription(tip)
        self.reasons_button.toggled.connect(self._on_reasons_toggled)
        line = QWidget()
        row = QHBoxLayout(line)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.unavailable_label, 1)
        row.addWidget(self.reasons_button)
        self._grid.addWidget(line, self._grid.rowCount(), 1)
        self._rows["unavailable"] = [line]
        self._context.modes.register("convert.unavailable", [line], advanced=False)
        self.reasons_label = self._note("reasons")

    def _on_reasons_toggled(self, shown: bool) -> None:
        self.reasons_button.setText(t(_HIDE) if shown else t(_SHOW_WHY))
        self._show_reasons()

    def _show_reasons(self) -> None:
        """The line when some choice is off; the full list only when it was asked for."""
        count = len(self._reason_lines)
        self.reasons_label.setText(reasons_text(self._reason_lines))
        self.unavailable_label.setText(unavailable_text(count) if count else "")
        self._want("unavailable", bool(count))
        self._want("reasons", bool(count) and self.reasons_button.isChecked())

    def _value_combos(self) -> tuple[ChoiceCombo, ...]:
        return (
            self.precision_combo,
            self.format_combo,
            self.prefix_combo,
            self.blocks_combo,
            self.source_combo,
        )

    def _build_output(self) -> None:
        self.output = PathPicker(
            t("Output file"),
            "save",
            t("Where to save the new file (.safetensors)"),
            t("Safetensors models (*.safetensors)"),
        )
        self.output.set_start_reference(
            output_start(self._context.settings_path, self._output_kind, self.file.path)
        )
        self.output.edit.textChanged.connect(self._on_change)
        self._row("out", t("Output file"), self.output, "convert.out", advanced=False)
        self.hidden_note = self._note("hidden-note")

    # -- reacting -----------------------------------------------------------------------------

    def _on_mode_changed(self, _mode: object) -> None:
        self._refresh()

    def _on_change(self, *_unused: object) -> None:
        if self._loading:
            return
        self._refresh()
        self.changed.emit()

    def _want(self, key: str, wanted: bool) -> None:
        for widget in self._rows[key]:
            self._context.modes.set_wanted(widget, wanted)

    def _apply_facts(self, facts: FileFacts | None) -> tuple[Choice, ...]:
        """Switch the items on or off for the file; the operation choices are returned."""
        self.source_combo.apply(source_choices(facts))
        self.blocks_combo.apply(blocks_choices(facts, self.source_combo.value()))
        self.precision_combo.apply(precision_choices(facts))
        self.format_combo.apply(format_choices(facts))
        self.prefix_combo.apply(prefix_choices(facts))
        operations = operation_choices(facts)
        self.operation_combo.apply(operations)
        return operations

    def _reasons(self, operations: tuple[Choice, ...], form: ConvertForm) -> tuple[str, ...]:
        combo = {
            ConvertOperation.PRECISION: self.precision_combo,
            ConvertOperation.LORA_FORMAT: self.format_combo,
            ConvertOperation.PREFIX: self.prefix_combo,
            ConvertOperation.REMAP: self.blocks_combo,
        }[form.operation]
        return unavailable_lines(operations, combo.switched_off())

    def _refresh(self) -> None:
        operations = self._apply_facts(self.facts())
        form = self.current_form()
        simple = self._context.modes.mode() is UiMode.SIMPLE
        remap = form.operation is ConvertOperation.REMAP
        for operation, key in _VALUE_ROWS.items():
            self._want(key, form.operation is operation)
        self._want("source-blocks", remap)
        self._help_buttons["file"].set_key("remap.file" if remap else "convert.file")
        self._help_buttons["out"].set_key("remap.out" if remap else "convert.out")
        self._reason_lines = self._reasons(operations, form)
        self._show_reasons()
        note = hidden_note(form) if simple else ""
        self.hidden_note.setText(note)
        self._context.modes.set_wanted(self.hidden_note, bool(note))
