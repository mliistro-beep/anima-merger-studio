"""The input fields of the Bake page: they make a `BakeForm` and can be filled from one.

Everything the user can choose is here; what to do with it (check, start, recipe) is in
`bake_page`. Each row is a label, the input and a "?" with the card of the option, registered with
the mode controller: Simple mode shows the checkpoint, the LoRAs with their strength and the
output; the block weights and the generation of each LoRA (in `widgets/lora_list`), the
precision, the key prefix, the hashes and the text encoder folder are advanced. A note lists the
advanced values that are not at their default while Simple mode hides them.
"""

from typing import TYPE_CHECKING

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QLabel, QWidget

from anima_merger.i18n import N_, t
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.lora_list import LoraList, LoraListSettings
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.viewmodel.bake_form import KEEP_PRECISION, MAX_LORAS, PRECISIONS, BakeForm
from anima_merger.viewmodel.bake_hidden import hidden_note
from anima_merger.viewmodel.bake_validation import duplicate_notes
from anima_merger.viewmodel.modes import UiMode

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_NO_CHECKPOINT = N_(
    "Choose a usable checkpoint first: the block weights are written for its number of blocks."
)
_AT_LIMIT = N_(
    "A bake takes at most {maximum} LoRAs. Remove one, or bake them in two steps (the result "
    "of the first is the checkpoint of the second)."
)
_ADD_TIP = N_("Add a LoRA at the end of the list: LoRAs are applied in the order of the list.")


def _count_text(count: int) -> str:
    return t("{count} of {maximum} LoRAs, applied in this order.", count=count, maximum=MAX_LORAS)


def _list_settings() -> LoraListSettings:
    return LoraListSettings(
        "bake",
        MAX_LORAS,
        t(_AT_LIMIT, maximum=MAX_LORAS),
        t(_ADD_TIP),
        t(_NO_CHECKPOINT),
        _count_text,
    )


class BakeFields(QWidget):
    changed = Signal()  # any value or any block count of a file changed

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._loading = True  # nothing is announced while the fields are built
        self._rows: dict[str, list[QWidget]] = {}
        self._grid = QGridLayout(self)
        self._grid.setColumnStretch(1, 1)
        self._build_inputs()
        self._build_options()
        self._build_output()
        self._loading = False
        context.modes.mode_changed.connect(self._on_mode_changed)
        self._refresh()

    # -- reading ------------------------------------------------------------------------------

    def current_form(self) -> BakeForm:
        return BakeForm(
            checkpoint=self.checkpoint.path(),
            loras=self.lora_list.rows(),
            precision=str(self.precision_combo.currentData()),
            keep_prefix=self.keep_prefix_check.isChecked(),
            no_hash=self.no_hash_check.isChecked(),
            te_dir=self.te_dir.path(),
            out=self.output.path(),
        )

    def checkpoint_count(self) -> int | None:
        return self.checkpoint.block_count()

    def lora_counts(self) -> tuple[int | None, ...]:
        return self.lora_list.block_counts()

    def pickers(self) -> list[ModelPicker]:
        """The pickers in the order of a recipe's files: the checkpoint, then the LoRAs."""
        return [self.checkpoint, *self.lora_list.pickers()]

    # -- filling ------------------------------------------------------------------------------

    def set_form(self, form: BakeForm) -> None:
        """Show `form` (a recipe that was loaded); one change is announced at the end."""
        self._loading = True
        try:
            self.checkpoint.set_path(form.checkpoint)
            self.lora_list.set_rows(form.loras)
            index = self.precision_combo.findData(form.precision)
            if index >= 0:
                self.precision_combo.setCurrentIndex(index)
            self.keep_prefix_check.setChecked(form.keep_prefix)
            self.no_hash_check.setChecked(form.no_hash)
            self.te_dir.set_path(form.te_dir)
            self.output.set_path(form.out)
        finally:
            self._loading = False
        self._refresh()
        self.changed.emit()

    # -- building -----------------------------------------------------------------------------

    def _row(self, key: str, text: str, widget: QWidget, help_key: str, *, advanced: bool) -> None:
        label = plain_label(text)
        help_button = HelpButton(help_key, self._context.language)
        row = self._grid.rowCount()
        self._grid.addWidget(label, row, 0)
        self._grid.addWidget(widget, row, 1)
        self._grid.addWidget(help_button, row, 2)
        parts = [label, widget, help_button]
        self._rows[key] = parts
        self._context.modes.register(f"bake.{key}", parts, advanced=advanced)

    def _note(self, key: str) -> QLabel:
        label = plain_label(wrap=True)
        self._grid.addWidget(label, self._grid.rowCount(), 1)
        self._rows[key] = [label]
        self._context.modes.register(f"bake.{key}", [label], advanced=False)
        return label

    def _build_inputs(self) -> None:
        self.checkpoint = ModelPicker(t("Checkpoint"), "checkpoint")
        self.checkpoint.block_count_changed.connect(self.lora_list_block_count)
        self.checkpoint.cleared.connect(self._on_checkpoint_cleared)
        self.checkpoint.picker.edit.textChanged.connect(self._on_change)
        self.checkpoint.block_count_changed.connect(lambda _count: self._on_change())
        self.checkpoint.cleared.connect(self._on_change)
        self._row("checkpoint", t("Checkpoint"), self.checkpoint, "bake.checkpoint", advanced=False)
        self.lora_list = LoraList(self._context.language, self._context.modes, _list_settings())
        self.lora_list.changed.connect(self._on_change)
        self._grid.addWidget(plain_label(t("LoRAs"), bold=True), self._grid.rowCount(), 0)
        self._grid.addWidget(self.lora_list, self._grid.rowCount(), 0, 1, 3)
        self.lora_list.add_row()
        self.duplicate_label = self._note("duplicates")

    def lora_list_block_count(self, count: int | None) -> None:
        self.lora_list.set_checkpoint_block_count(count)

    def _on_checkpoint_cleared(self) -> None:
        self.lora_list.set_checkpoint_block_count(None)

    def _on_mode_changed(self, _mode: object) -> None:
        self._refresh()

    def _build_options(self) -> None:
        self.precision_combo = QComboBox()
        self.precision_combo.setAccessibleName(t("Output precision"))
        for name in (KEEP_PRECISION, *PRECISIONS):
            self.precision_combo.addItem(name, name)
        self.precision_combo.currentIndexChanged.connect(self._on_change)
        self.keep_prefix_check = QCheckBox(t("Keep the key prefix of the checkpoint"))
        self.no_hash_check = QCheckBox(t("Do not compute the hashes of the sources"))
        for check in (self.keep_prefix_check, self.no_hash_check):
            check.toggled.connect(self._on_change)
        self.te_dir = PathPicker(
            t("Text encoder folder"),
            "folder",
            t("A folder for the text encoder files (optional)"),
        )
        self.te_dir.edit.textChanged.connect(self._on_change)
        self._row(
            "precision", t("Precision"), self.precision_combo, "bake.precision", advanced=True
        )
        self._row("keep-prefix", "", self.keep_prefix_check, "bake.keep-prefix", advanced=True)
        self._row("no-hash", "", self.no_hash_check, "bake.no-hash", advanced=True)
        self._row("te-dir", t("Text encoder folder"), self.te_dir, "bake.te-dir", advanced=True)

    def _build_output(self) -> None:
        self.output = PathPicker(
            t("Output file"),
            "save",
            t("Where to save the new checkpoint (.safetensors)"),
            t("Safetensors models (*.safetensors)"),
        )
        self.output.edit.textChanged.connect(self._on_change)
        self._row("out", t("Output file"), self.output, "bake.out", advanced=False)
        self.hidden_note = self._note("hidden-note")

    # -- reacting -----------------------------------------------------------------------------

    def _on_change(self, *_unused: object) -> None:
        if self._loading:
            return
        self._refresh()
        self.changed.emit()

    def _refresh(self) -> None:
        form = self.current_form()
        simple = self._context.modes.mode() is UiMode.SIMPLE
        note = hidden_note(form) if simple else ""
        self.hidden_note.setText(note)
        self._context.modes.set_wanted(self.hidden_note, bool(note))
        duplicates = " ".join(duplicate_notes(form))
        self.duplicate_label.setText(duplicates)
        self._context.modes.set_wanted(self.duplicate_label, bool(duplicates))
