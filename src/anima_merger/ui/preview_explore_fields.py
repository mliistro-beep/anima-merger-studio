"""The options of the Preview page, Explore mode: the merge it tries and how many tries.

The checkpoints to merge are chosen with the file window (`widgets/file_list`), in the order of
their roles (A first), at most 3, as the Merge page holds; the Checkpoint field of the form is not
used in this mode. The method lists those of the Merge page (the three of Simple mode, or all),
the lowest and highest weight bound the random weights, the tries say how many merges (images)
are made. The explore seed decides the weights of every try: "New seed" puts a new one in the
field, and an empty field gets one at Start, so that the run can be repeated. In Advanced mode
the blocks that only the larger model has can be chosen.
"""

from dataclasses import replace
from typing import TYPE_CHECKING

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QLineEdit, QPushButton, QWidget

from anima_merger.cli_merge_options import DEFAULT_NEW_BLOCKS, NEW_BLOCKS_MODES
from anima_merger.i18n import t
from anima_merger.preview.explore_seeds import DEFAULT_COUNT, DEFAULT_HIGH, DEFAULT_LOW
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.ui.widgets.file_list import FileList
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.merge_choices import method_label, method_names
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.preview_explore_form import (
    ExploreForm,
    explore_cell_count,
    with_explore_seed,
)

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext


class ExploreFields(QWidget):
    """The options of an exploration. Qt state: the only mutable part."""

    changed = Signal()

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setColumnStretch(1, 1)
        self.models = FileList(
            t("Checkpoints to merge"),
            t("Checkpoints (*.safetensors)"),
            t("Add checkpoints..."),
            t("Remove"),
            settings_path=context.settings_path,
        )
        self.method_combo = QComboBox()
        self.method_combo.setAccessibleName(t("Method of the merge"))
        self.low_edit = self._line(t("Lowest weight"), f"{DEFAULT_LOW:g}")
        self.high_edit = self._line(t("Highest weight"), f"{DEFAULT_HIGH:g}")
        self.count_edit = self._line(t("Tries"), str(DEFAULT_COUNT))
        self.seed_edit = self._line(t("Explore seed"), t("empty: a new one at Start"))
        self.new_seed_button = QPushButton(t("New seed"))
        self.new_seed_button.setToolTip(t("Put a new explore seed in the field: other merges."))
        self.new_seed_button.clicked.connect(self.new_seed)
        self.new_blocks_combo = QComboBox()
        self.new_blocks_combo.setAccessibleName(t("Blocks only the larger model has"))
        for name in NEW_BLOCKS_MODES:
            self.new_blocks_combo.addItem(name, name)
        self.cells_label = plain_label(wrap=True)
        self._build()
        self._fill_methods(ExploreForm().method)
        self.models.changed.connect(self._on_change)
        self.method_combo.currentIndexChanged.connect(self._on_change)
        self.new_blocks_combo.currentIndexChanged.connect(self._on_change)
        context.modes.mode_changed.connect(lambda _mode: self._on_mode())
        self._refresh()

    def _line(self, name: str, placeholder: str) -> QLineEdit:
        edit = QLineEdit()
        edit.setAccessibleName(name)
        edit.setPlaceholderText(placeholder)
        edit.textChanged.connect(self._on_change)
        return edit

    def _build(self) -> None:
        seed_box = QWidget()
        seed_row = QHBoxLayout(seed_box)
        seed_row.setContentsMargins(0, 0, 0, 0)
        seed_row.addWidget(self.seed_edit, 1)
        seed_row.addWidget(self.new_seed_button)
        self._grid.addWidget(plain_label(t("Exploration of a merge"), bold=True), 0, 0, 1, 3)
        rows = (
            ("models", t("Checkpoints to merge"), self.models, "explore.merge", False),
            ("method", t("Method"), self.method_combo, "explore.method", False),
            ("low", t("Lowest weight"), self.low_edit, "explore.low", False),
            ("high", t("Highest weight"), self.high_edit, "explore.high", False),
            ("count", t("Tries"), self.count_edit, "explore.count", False),
            ("seed", t("Explore seed"), seed_box, "explore.explore-seed", False),
            ("new-blocks", t("New blocks"), self.new_blocks_combo, "explore.new-blocks", True),
        )
        for key, text, widget, help_key, advanced in rows:
            label = plain_label(text)
            help_button = HelpButton(help_key, self._context.language)
            row = self._grid.rowCount()
            self._grid.addWidget(label, row, 0)
            self._grid.addWidget(widget, row, 1)
            self._grid.addWidget(help_button, row, 2)
            parts = [label, widget, help_button]
            self._context.modes.register(f"preview.explore-{key}", parts, advanced=advanced)
        row = self._grid.rowCount()
        self._grid.addWidget(self.cells_label, row, 1)
        self._grid.addWidget(HelpButton("explore.limit.cells", self._context.language), row, 2)

    # -- reading and filling ----------------------------------------------------------------

    def _method(self) -> str:
        return str(self.method_combo.currentData() or ExploreForm().method)

    def current_explore(self) -> ExploreForm:
        """The options as they are used: the new blocks only in Advanced mode."""
        advanced = self._context.modes.mode() is UiMode.ADVANCED
        new_blocks = str(self.new_blocks_combo.currentData()) if advanced else DEFAULT_NEW_BLOCKS
        return ExploreForm(
            models=self.models.paths(),
            method=self._method(),
            low=self.low_edit.text(),
            high=self.high_edit.text(),
            count=self.count_edit.text(),
            explore_seed=self.seed_edit.text(),
            new_blocks=new_blocks,
        )

    def stored_explore(self) -> ExploreForm:
        """The options as they are remembered: the new blocks chosen, also while Simple mode
        hides them (a job then uses the default, see `current_explore`)."""
        new_blocks = str(self.new_blocks_combo.currentData() or DEFAULT_NEW_BLOCKS)
        return replace(self.current_explore(), new_blocks=new_blocks)

    def set_explore(self, form: ExploreForm) -> None:
        """Show `form` (the remembered options); one change is announced."""
        self.models.set_paths(form.models)
        for edit, text in (
            (self.low_edit, form.low),
            (self.high_edit, form.high),
            (self.count_edit, form.count),
            (self.seed_edit, form.explore_seed),
        ):
            edit.blockSignals(True)
            try:
                edit.setText(text)
            finally:
                edit.blockSignals(False)
        combo = self.new_blocks_combo
        combo.blockSignals(True)
        try:
            combo.setCurrentIndex(max(combo.findData(form.new_blocks), 0))
        finally:
            combo.blockSignals(False)
        self._fill_methods(form.method)
        self._on_change()

    def new_seed(self) -> None:
        """A new explore seed in the field (other merges)."""
        self.seed_edit.setText(with_explore_seed(ExploreForm()).explore_seed)

    def ensure_seed(self) -> None:
        """Give the field an explore seed when it is empty (at Start: the run can be repeated)."""
        if not self.seed_edit.text().strip():
            self.new_seed()

    # -- reacting ---------------------------------------------------------------------------

    def _fill_methods(self, current: str) -> None:
        simple = self._context.modes.mode() is UiMode.SIMPLE
        combo = self.method_combo
        combo.blockSignals(True)
        try:
            combo.clear()
            for name in method_names(simple=simple, current=current):
                combo.addItem(method_label(name), name)
            combo.setCurrentIndex(max(combo.findData(current), 0))
        finally:
            combo.blockSignals(False)

    def _on_mode(self) -> None:
        self._fill_methods(self._method())
        self._on_change()

    def _on_change(self, *_unused: object) -> None:
        self._refresh()
        self.changed.emit()

    def _refresh(self) -> None:
        count = explore_cell_count(self.current_explore())
        text = (
            ""
            if count is None
            else t(
                "{count} merges, one image each (at most {maximum}); each makes its merge and "
                "loads the model again.",
                count=count,
                maximum=MAX_CELLS,
            )
        )
        self.cells_label.setText(text)
        self.cells_label.setVisible(bool(text))
