"""The options of the Preview page, Blocks mode: which LoRA, which blocks, which value.

"LoRA analysed" lists the LoRAs of the form (the page puts the chosen one first in the command,
since `blocks` analyses the first). The choice follows the file, not the place in the list: when
LoRAs are added, removed or moved the same file stays chosen, and when it leaves the list nothing
is chosen and the page says so, instead of analysing another LoRA. The groups say in how many
runs of consecutive blocks the blocks of the LoRA are split, the value what those blocks are
scaled to (0 removes them). In Advanced mode a list of blocks such as 0-10,18-27 can take the
place of the groups; in Simple mode, where it is hidden, it is not used. Under the options a
line says how many images the analysis makes, with the reference and the LoRA off.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QGridLayout, QLineEdit, QWidget

from anima_merger.cli_blocks_parser import DEFAULT_GROUPS, DEFAULT_VALUE
from anima_merger.i18n import t
from anima_merger.preview.block_ranges import LIST_EXAMPLE
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.preview_blocks_form import BlocksForm, blocks_cell_count

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext


class BlocksFields(QWidget):
    """The options of a block analysis. Qt state: the only mutable part."""

    changed = Signal()

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._paths: tuple[str, ...] = ()  # the files of the LoRA rows, in order
        self._wanted = ""  # the file of the LoRA analysed; "" until one is chosen: the first
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setColumnStretch(1, 1)
        self.lora_combo = QComboBox()
        self.lora_combo.setAccessibleName(t("LoRA analysed"))
        self.groups_edit = self._line(t("Groups"), str(DEFAULT_GROUPS))
        self.value_edit = self._line(t("Value"), f"{DEFAULT_VALUE:g}")
        self.blocks_edit = self._line(t("Blocks to try"), LIST_EXAMPLE)
        self.cells_label = plain_label(wrap=True)
        self._grid.addWidget(plain_label(t("Block analysis"), bold=True), 0, 0, 1, 3)
        self._row("lora", t("LoRA analysed"), self.lora_combo, "blocks.limit.analysed", False)
        self._row("groups", t("Groups"), self.groups_edit, "blocks.groups", False)
        self._row("value", t("Value"), self.value_edit, "blocks.value", False)
        self._row("list", t("Blocks to try"), self.blocks_edit, "blocks.blocks", True)
        row = self._grid.rowCount()
        self._grid.addWidget(self.cells_label, row, 1)
        self._grid.addWidget(HelpButton("blocks.limit.cells", context.language), row, 2)
        self.lora_combo.currentIndexChanged.connect(self._on_lora)
        context.modes.mode_changed.connect(lambda _mode: self._on_change())
        self._refresh()

    def _line(self, name: str, placeholder: str) -> QLineEdit:
        edit = QLineEdit()
        edit.setAccessibleName(name)
        edit.setPlaceholderText(placeholder)
        edit.textChanged.connect(self._on_change)
        return edit

    def _row(self, key: str, text: str, widget: QWidget, help_key: str, advanced: bool) -> None:
        label = plain_label(text)
        help_button = HelpButton(help_key, self._context.language)
        row = self._grid.rowCount()
        self._grid.addWidget(label, row, 0)
        self._grid.addWidget(widget, row, 1)
        self._grid.addWidget(help_button, row, 2)
        parts = [label, widget, help_button]
        self._context.modes.register(f"preview.blocks-{key}", parts, advanced=advanced)

    # -- reading and filling ----------------------------------------------------------------

    def current_blocks(self) -> BlocksForm:
        """The options as they are used: the list of blocks only in Advanced mode."""
        advanced = self._context.modes.mode() is UiMode.ADVANCED
        return BlocksForm(
            lora=str(self.lora_combo.currentData() or ""),
            groups=self.groups_edit.text(),
            value=self.value_edit.text(),
            blocks=self.blocks_edit.text() if advanced else "",
            lora_path=self._wanted,
        )

    def set_blocks(self, form: BlocksForm) -> None:
        """Show `form` (the remembered options); one change is announced."""
        for edit, text in (
            (self.groups_edit, form.groups),
            (self.value_edit, form.value),
            (self.blocks_edit, form.blocks),
        ):
            edit.blockSignals(True)
            try:
                edit.setText(text)
            finally:
                edit.blockSignals(False)
        self._wanted = form.lora_path
        self._fill_loras(self._paths)
        self._on_change()

    def set_loras(self, rows: Sequence[BakeLoraRow]) -> None:
        """The LoRAs of the form changed: list their files, keeping the one chosen. A change of
        strength or trigger words alone does not rebuild the list."""
        paths = tuple(row.path.strip() for row in rows)
        if paths != self._paths:
            self._fill_loras(paths)

    def _fill_loras(self, paths: tuple[str, ...]) -> None:
        self._paths = paths
        combo = self.lora_combo
        combo.blockSignals(True)
        try:
            combo.clear()
            for number, path in enumerate(paths, start=1):
                name = Path(path).name or t("no file yet")
                combo.addItem(t("LoRA {number}: {name}", number=number, name=name), str(number))
            if not self._wanted:
                combo.setCurrentIndex(0 if paths else -1)
            elif self._wanted in paths:
                combo.setCurrentIndex(paths.index(self._wanted))
            else:
                combo.setCurrentIndex(-1)  # the file chosen left the list: nothing is chosen
        finally:
            combo.blockSignals(False)

    # -- reacting ---------------------------------------------------------------------------

    def _on_lora(self, index: int) -> None:
        if 0 <= index < len(self._paths):
            self._wanted = self._paths[index]
        self._on_change()

    def _on_change(self, *_unused: object) -> None:
        self._refresh()
        self.changed.emit()

    def _refresh(self) -> None:
        count = blocks_cell_count(self.current_blocks())
        text = (
            ""
            if count is None
            else t(
                "{count} images with the reference and the LoRA off (at most {maximum}); each "
                "loads the model again.",
                count=count,
                maximum=MAX_CELLS,
            )
        )
        self.cells_label.setText(text)
        self.cells_label.setVisible(bool(text))
