"""The axes of the Preview page, Grid mode: X, Y and Z, and the options of the scale axis.

Each axis is a row: what changes (a list of names; Y and Z can be "not used"), its values typed
separated by commas, and a "?" with its card. A seed axis has a button that fills it with a
number of random seeds; a model axis takes checkpoints chosen with the file window instead of
typed values (`widgets/file_list`). The names offered follow the LoRAs of the form (a strength
for each) and the mode of the window (flow shift, model and scale only in Advanced mode); a name
already chosen stays in the list. The scale axis adds a row with its blocks and its LoRA. Under
the axes a line says how many images the grid makes.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Final

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QWidget,
)

from anima_merger.i18n import N_, t
from anima_merger.preview.grid_axes import MAX_CELLS, SCALE_NAME, strength_number
from anima_merger.ui.widgets.file_list import FileList
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.preview_grid_form import (
    DEFAULT_RANDOM_SEEDS,
    MAX_RANDOM_SEEDS,
    GridAxisRow,
    GridForm,
    axis_names,
    cell_count,
    merge_notes,
    random_seeds,
)
from anima_merger.viewmodel.preview_merge import TemporaryMerge

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_TITLES: Final = {
    "seed": N_("Seed"),
    "steps": N_("Steps"),
    "cfg": N_("CFG"),
    "sampler": N_("Sampler"),
    "prompt": N_("Prompt (search and replace)"),
    "flow_shift": N_("Flow shift"),
    "model": N_("Checkpoint"),
    SCALE_NAME: N_("Scale of some blocks"),
    "weight": N_("Weight of the merge"),
    "method": N_("Method of the merge"),
    "preset": N_("Preset of the merge"),
}
_HINTS: Final = {
    "seed": "1,2,3",
    "steps": "20,30,40",
    "cfg": "4,5.5,7",
    "sampler": "er_sde,euler",
    "flow_shift": "2,3,4",
    SCALE_NAME: "0,0.5,1",
    "weight": "0.3,0.5,0.7",
    "method": "weighted_sum,slerp",
    "preset": "flat,ramp_up",
}
_PROMPT_HINT: Final = N_("red,blue,green (the first one is in the prompt)")
_STRENGTH_HINT: Final = "0.4,0.8,1.2"
_AXIS_TITLES: Final = {"x": N_("X (columns)"), "y": N_("Y (rows)"), "z": N_("Z (one sheet each)")}


def _title(name: str) -> str:
    number = strength_number(name)
    if number is not None:
        return t("Strength of LoRA {number}", number=number)
    return t(_TITLES[name]) if name in _TITLES else name


def _hint(name: str) -> str:
    if strength_number(name) is not None:
        return _STRENGTH_HINT
    return t(_PROMPT_HINT) if name == "prompt" else _HINTS.get(name, "")


class AxisRow(QWidget):
    """One axis: its name, its values (or files) and the random seeds button."""

    changed = Signal()

    def __init__(self, flag: str, settings_path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.flag = flag
        self._names: tuple[str, ...] = ()
        self.name_combo = QComboBox()
        self.name_combo.setAccessibleName(t("What changes along {axis}", axis=flag.upper()))
        self.values_edit = QLineEdit()
        self.values_edit.setAccessibleName(t("Values of {axis}", axis=flag.upper()))
        self.files = FileList(
            t("Checkpoints of the axis"),
            t("Checkpoints (*.safetensors)"),
            t("Add checkpoints..."),
            t("Remove"),
            settings_path=settings_path,
        )
        self.seed_count = QSpinBox()
        self.seed_count.setRange(1, MAX_RANDOM_SEEDS)
        self.seed_count.setValue(DEFAULT_RANDOM_SEEDS)
        self.seed_count.setAccessibleName(t("How many random seeds"))
        self.seeds_button = QPushButton(t("Random seeds"))
        self.seeds_button.setToolTip(t("Put this many different random seeds in the values."))
        self.seeds_button.clicked.connect(self.fill_random_seeds)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.name_combo)
        row.addWidget(self.values_edit, 1)
        row.addWidget(self.files, 1)
        row.addWidget(self.seed_count)
        row.addWidget(self.seeds_button)
        self.name_combo.currentIndexChanged.connect(self._on_name)
        self.values_edit.textChanged.connect(lambda _text: self.changed.emit())
        self.files.changed.connect(self.changed.emit)
        self._show_parts()

    def name(self) -> str:
        return str(self.name_combo.currentData() or "")

    def axis(self) -> GridAxisRow:
        return GridAxisRow(self.name(), self.values_edit.text(), self.files.paths())

    def set_axis(self, axis: GridAxisRow) -> None:
        """Show `axis`; no change is announced."""
        self.values_edit.blockSignals(True)
        try:
            self.values_edit.setText(axis.values)
        finally:
            self.values_edit.blockSignals(False)
        self.files.set_paths(axis.models)
        self.offer(self._names, wanted=axis.name)

    def offer(self, names: tuple[str, ...], *, wanted: str | None = None) -> None:
        """Put `names` in the list, keeping the name chosen (or `wanted`); no change is
        announced."""
        self._names = names
        chosen = self.name() if wanted is None else wanted
        shown = (*names, chosen) if chosen and chosen not in names else names
        self.name_combo.blockSignals(True)
        try:
            self.name_combo.clear()
            if self.flag != "x":
                self.name_combo.addItem(t("Not used"), "")
            for name in shown:
                self.name_combo.addItem(_title(name), name)
            self.name_combo.setCurrentIndex(max(self.name_combo.findData(chosen), 0))
        finally:
            self.name_combo.blockSignals(False)
        self._show_parts()

    def fill_random_seeds(self) -> None:
        self.values_edit.setText(random_seeds(self.seed_count.value()))

    def _on_name(self, _index: int) -> None:
        self._show_parts()
        self.changed.emit()

    def _show_parts(self) -> None:
        name = self.name()
        self.values_edit.setVisible(bool(name) and name != "model")
        self.values_edit.setPlaceholderText(_hint(name))
        self.files.setVisible(name == "model")
        for widget in (self.seed_count, self.seeds_button):
            widget.setVisible(name == "seed")


class GridFields(QWidget):
    """The axes of the grid. Qt state: the only mutable part."""

    changed = Signal()

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._lora_count = 0
        self._merge: TemporaryMerge | None = None
        self.axis_rows = {flag: AxisRow(flag, context.settings_path) for flag in ("x", "y", "z")}
        self.scale_blocks_edit = QLineEdit()
        self.scale_blocks_edit.setAccessibleName(t("Blocks the scale axis changes"))
        self.scale_blocks_edit.setPlaceholderText(t("blocks and ranges, such as 12-15"))
        self.scale_lora_combo = QComboBox()
        self.scale_lora_combo.setAccessibleName(t("LoRA the scale axis changes"))
        self.cells_label = plain_label(wrap=True)
        self.merge_note_label = plain_label(wrap=True)
        self._build()
        self.set_grid(GridForm())
        for row in self.axis_rows.values():
            row.changed.connect(self._on_change)
        self.scale_blocks_edit.textChanged.connect(self._on_change)
        self.scale_lora_combo.currentIndexChanged.connect(self._on_change)
        context.modes.mode_changed.connect(lambda _mode: self._offer())

    def _build(self) -> None:
        language = self._context.language
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setColumnStretch(1, 1)
        grid.addWidget(plain_label(t("Axes of the grid"), bold=True), 0, 0, 1, 3)
        for number, (flag, row) in enumerate(self.axis_rows.items(), start=1):
            grid.addWidget(plain_label(t(_AXIS_TITLES[flag])), number, 0)
            grid.addWidget(row, number, 1)
            grid.addWidget(HelpButton(f"grid.{flag}", language), number, 2)
        self.scale_box = QWidget()
        scale_row = QHBoxLayout(self.scale_box)
        scale_row.setContentsMargins(0, 0, 0, 0)
        scale_row.addWidget(plain_label(t("Scaled blocks")))
        scale_row.addWidget(self.scale_blocks_edit, 1)
        scale_row.addWidget(HelpButton("grid.scale-blocks", language))
        scale_row.addWidget(plain_label(t("Scaled LoRA")))
        scale_row.addWidget(self.scale_lora_combo)
        scale_row.addWidget(HelpButton("grid.scale-lora", language))
        grid.addWidget(self.scale_box, 4, 1)
        grid.addWidget(self.cells_label, 5, 1)
        grid.addWidget(HelpButton("grid.limit.cells", language), 5, 2)
        grid.addWidget(self.merge_note_label, 6, 1)

    # -- reading and filling ----------------------------------------------------------------

    def current_grid(self) -> GridForm:
        rows = self.axis_rows
        return GridForm(
            x=rows["x"].axis(),
            y=rows["y"].axis(),
            z=rows["z"].axis(),
            scale_blocks=self.scale_blocks_edit.text(),
            scale_lora=str(self.scale_lora_combo.currentData() or "1"),
        )

    def set_grid(self, form: GridForm) -> None:
        """Show `form` (the remembered axes); one change is announced."""
        names = self._names()
        for flag, axis in form.rows():
            self.axis_rows[flag].offer(names)
            self.axis_rows[flag].set_axis(axis)
        self.scale_blocks_edit.blockSignals(True)
        try:
            self.scale_blocks_edit.setText(form.scale_blocks)
        finally:
            self.scale_blocks_edit.blockSignals(False)
        self._fill_scale_loras(form.scale_lora)
        self._on_change()

    def set_merge(self, merge: TemporaryMerge | None) -> None:
        """The images come from a temporary merge (the axes of the merge are offered) or not."""
        if merge != self._merge:
            self._merge = merge
            self._offer()

    def set_lora_count(self, count: int) -> None:
        """The LoRAs of the form changed: offer a strength and a scale for each."""
        if count == self._lora_count:
            return
        self._lora_count = count
        self._fill_scale_loras(str(self.scale_lora_combo.currentData() or "1"))
        self._offer()

    # -- reacting ---------------------------------------------------------------------------

    def _names(self) -> tuple[str, ...]:
        advanced = self._context.modes.mode() is UiMode.ADVANCED
        return axis_names(self._lora_count, advanced=advanced, merging=self._merge is not None)

    def _offer(self) -> None:
        names = self._names()
        for row in self.axis_rows.values():
            row.offer(names)
        self._refresh()

    def _fill_scale_loras(self, wanted: str) -> None:
        combo = self.scale_lora_combo
        combo.blockSignals(True)
        try:
            combo.clear()
            for number in range(1, max(self._lora_count, 1) + 1):
                combo.addItem(t("LoRA {number}", number=number), str(number))
            combo.setCurrentIndex(max(combo.findData(wanted), 0))
        finally:
            combo.blockSignals(False)

    def _on_change(self, *_unused: object) -> None:
        self._refresh()
        self.changed.emit()

    def _refresh(self) -> None:
        form = self.current_grid()
        self.scale_box.setVisible(SCALE_NAME in [row.name for _flag, row in form.rows()])
        count = cell_count(form)
        if count is None:
            text = ""
        elif count > MAX_CELLS:
            text = t(
                "{count} images: more than the {maximum} a grid can have.",
                count=count,
                maximum=MAX_CELLS,
            )
        else:
            text = t(
                "{count} images in the grid (at most {maximum}).", count=count, maximum=MAX_CELLS
            )
        self.cells_label.setText(text)
        self.cells_label.setVisible(bool(text))
        note = "\n".join(merge_notes(self._merge, form))
        self.merge_note_label.setText(note)
        self.merge_note_label.setVisible(bool(note))
