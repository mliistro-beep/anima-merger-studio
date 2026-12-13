"""The input fields of the Compatibility page: the LoRAs used together and the base checkpoint.

The list of LoRAs is the one of the Merge LoRA page (`widgets/lora_list`): each row has the file
and the strength, and in Advanced mode the block weights and the generation the LoRA was made for.
The check puts every LoRA on the largest generation among them, as a merge would, so the weights
of every row are written for that generation, which this page works out from the files and hands
to the list. The base checkpoint is optional. The fields make a `CompatForm`; what to do with it is
in `compat_page`.
"""

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QWidget

from anima_merger.i18n import N_, t
from anima_merger.ui.operation_page import OperationFields
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.lora_list import LoraList, LoraListSettings
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.compat_form import (
    MAX_LORAS,
    CompatForm,
    duplicate_notes,
    generation_notes,
    hidden_note,
)
from anima_merger.viewmodel.lora_merge_generations import made_for_list, target_blocks
from anima_merger.viewmodel.model_summary import FileFacts
from anima_merger.viewmodel.modes import UiMode

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_NO_LAYOUT = N_(
    "Choose usable LoRAs first: the block weights are written for the generation the LoRAs are "
    "measured on, which depends on every LoRA in the list."
)
_AT_LIMIT = N_(
    "A check takes at most {maximum} LoRAs: the pairs grow with the square of the number. "
    "Remove one, or check them in smaller groups."
)
_ADD_TIP = N_("Add a LoRA at the end of the list: every pair of LoRAs is measured.")


def _count_text(count: int) -> str:
    return t("{count} of {maximum} LoRAs; every pair is measured.", count=count, maximum=MAX_LORAS)


def _list_settings() -> LoraListSettings:
    return LoraListSettings(
        "compat",
        MAX_LORAS,
        t(_AT_LIMIT, maximum=MAX_LORAS),
        t(_ADD_TIP),
        t(_NO_LAYOUT),
        _count_text,
    )


class CompatFields(OperationFields):
    PAGE_KEY = "compatibility"

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._loading = True
        self._rows: dict[str, list[QWidget]] = {}
        self._grid = QGridLayout(self)
        self._grid.setColumnStretch(1, 1)
        self.lora_list = LoraList(
            context.language,
            context.modes,
            _list_settings(),
            settings_path=self._context.settings_path,
        )
        self.lora_list.changed.connect(self._on_change)
        heading = QHBoxLayout()
        heading.setContentsMargins(0, 0, 0, 0)
        heading.addWidget(plain_label(t("LoRAs used together"), bold=True))
        heading.addWidget(HelpButton("compat.limit.uses", context.language))
        heading.addStretch(1)
        self._grid.addLayout(heading, 0, 0, 1, 3)
        self._grid.addWidget(self.lora_list, self._grid.rowCount(), 0, 1, 3)
        self.lora_list.add_row()
        self.lora_list.add_row()
        self.duplicate_label = self._note("duplicates")
        self.generation_label = self._note("generations")
        self.base = ModelPicker(
            t("Base checkpoint (optional)"), "checkpoint", settings_path=self._context.settings_path
        )
        self.base.picker.edit.textChanged.connect(self._on_change)
        self.base.facts_changed.connect(self._on_change)
        self._row("base", t("Base checkpoint"), self.base, "compat.base", advanced=False)
        self.hidden_note = self._note("hidden-note")
        self._loading = False
        context.modes.mode_changed.connect(lambda _mode: self._refresh())
        self._refresh()

    # -- reading ------------------------------------------------------------------------------

    def current_form(self) -> CompatForm:
        return CompatForm(loras=self.lora_list.rows(), base=self.base.path())

    def lora_counts(self) -> tuple[int | None, ...]:
        return self.lora_list.block_counts()

    def lora_facts(self) -> tuple[FileFacts | None, ...]:
        return self.lora_list.facts()

    def pickers(self) -> list[ModelPicker]:
        """Every file field: the LoRAs, then the base."""
        return [*self.lora_list.pickers(), self.base]

    def target_blocks(self) -> int | None:
        """The generation the LoRAs are measured on, or None while a file is not known."""
        rows = self.lora_list.rows()
        return target_blocks(made_for_list(rows, self.lora_counts(), self.lora_facts()))

    def is_reading(self) -> bool:
        """Whether a file field is still reading its header."""
        return any(picker.is_reading() for picker in self.pickers())

    # -- filling ------------------------------------------------------------------------------

    def set_rows(self, rows: tuple[BakeLoraRow, ...]) -> None:
        """Show these LoRA rows; one change is announced at the end."""
        self._loading = True
        try:
            self.lora_list.set_rows(rows)
        finally:
            self._loading = False
        self._refresh()
        self.changed.emit()

    # -- reacting -----------------------------------------------------------------------------

    def _on_change(self, *_unused: object) -> None:
        if self._loading:
            return
        self._refresh()
        self.changed.emit()

    def _refresh(self) -> None:
        form = self.current_form()
        counts, facts = self.lora_counts(), self.lora_facts()
        self.lora_list.set_layout_block_count(self.target_blocks())
        self._show_note(self.duplicate_label, " ".join(duplicate_notes(form)))
        self._show_note(self.generation_label, " ".join(generation_notes(form, counts, facts)))
        simple = self._context.modes.mode() is UiMode.SIMPLE
        self._show_note(self.hidden_note, hidden_note(form) if simple else "")
