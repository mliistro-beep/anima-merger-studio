"""The input fields of the Analysis page: the mode, and the files of each mode.

Two modes, chosen with two buttons at the top: one file (a checkpoint or a LoRA, the field reads
its header and says which) and the comparison of two checkpoints. Only the rows of the mode chosen
are shown; the other rows keep their values. In the first mode, "Header only" and the generation
the LoRA was made for are advanced (the generations below what the blocks of the file need are
switched off, with the reason as a tooltip). Each row has a "?" with its card. The fields make an
`AnalysisForm`; what to do with it is in `analysis_page`.
"""

from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QRadioButton,
    QWidget,
)

from anima_merger.core.arch import GENERATIONS
from anima_merger.i18n import t
from anima_merger.ui.operation_page import OperationFields
from anima_merger.ui.widgets.choice_combo import ChoiceCombo
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.viewmodel.analysis_form import AUTOMATIC, AnalysisForm, AnalysisMode, hidden_note
from anima_merger.viewmodel.convert_choices import source_choices
from anima_merger.viewmodel.model_summary import Expect, FileFacts
from anima_merger.viewmodel.modes import UiMode

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_FILE_ROWS = ("file", "header-only", "source-blocks")
_COMPARE_ROWS = ("a", "b")


class AnalysisFields(OperationFields):
    PAGE_KEY = "analysis"

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._loading = True
        self._rows: dict[str, list[QWidget]] = {}
        self._grid = QGridLayout(self)
        self._grid.setColumnStretch(1, 1)
        self._build_mode()
        self._build_file()
        self._build_compare()
        self.hidden_note = self._note("hidden-note")
        self._loading = False
        context.modes.mode_changed.connect(lambda _mode: self._refresh())
        self._refresh()

    # -- reading ------------------------------------------------------------------------------

    def mode(self) -> AnalysisMode:
        return AnalysisMode.COMPARE if self.compare_button.isChecked() else AnalysisMode.FILE

    def current_form(self) -> AnalysisForm:
        return AnalysisForm(
            mode=self.mode(),
            file=self.file.path(),
            header_only=self.header_only_check.isChecked(),
            source_blocks=self.source_combo.value(),
            a=self.a.path(),
            b=self.b.path(),
        )

    def file_facts(self) -> FileFacts | None:
        return self.file.facts()

    def pickers(self) -> list[ModelPicker]:
        """Every file field, in the order of the page."""
        return [self.file, self.a, self.b]

    def set_mode(self, mode: AnalysisMode) -> None:
        button = self.compare_button if mode is AnalysisMode.COMPARE else self.file_button
        button.setChecked(True)

    # -- building -----------------------------------------------------------------------------

    def _build_mode(self) -> None:
        self.file_button = QRadioButton(t("One file"))
        self.compare_button = QRadioButton(t("Compare two checkpoints"))
        self.file_button.setChecked(True)
        self._mode_group = QButtonGroup(self)
        for button in (self.file_button, self.compare_button):
            self._mode_group.addButton(button)
        self.file_button.toggled.connect(self._on_change)
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.file_button)
        row.addWidget(self.compare_button)
        row.addStretch(1)
        self._row("mode", t("What to do"), box, "analyze.limit.modes", advanced=False)

    def _picker(self, key: str, label: str, expect: Expect, help_key: str) -> ModelPicker:
        picker = ModelPicker(label, expect, settings_path=self._context.settings_path)
        picker.picker.edit.textChanged.connect(self._on_change)
        picker.facts_changed.connect(self._on_change)
        self._row(key, label, picker, help_key, advanced=False)
        return picker

    def _build_file(self) -> None:
        self.file = self._picker("file", t("File to analyze"), "any", "analyze.file")
        self.header_only_check = QCheckBox(t("Header only (instant: no integrity check, no norms)"))
        self.header_only_check.toggled.connect(self._on_change)
        self._row("header-only", "", self.header_only_check, "analyze.header-only", advanced=True)
        blocks = [(str(count), t("{blocks} blocks", blocks=count)) for count in GENERATIONS]
        self.source_combo = ChoiceCombo(
            [(AUTOMATIC, t("Automatic")), *blocks], t("Generation the LoRA was made for")
        )
        self.source_combo.currentIndexChanged.connect(self._on_change)
        self._row(
            "source-blocks",
            t("Made for"),
            self.source_combo,
            "analyze.source-blocks",
            advanced=True,
        )

    def _build_compare(self) -> None:
        self.a = self._picker("a", t("Checkpoint A"), "checkpoint", "compare.a")
        self.b = self._picker("b", t("Checkpoint B"), "checkpoint", "compare.b")

    # -- reacting -----------------------------------------------------------------------------

    def _on_change(self, *_unused: object) -> None:
        if self._loading:
            return
        self._refresh()
        self.changed.emit()

    def _refresh(self) -> None:
        form = self.current_form()
        compare = form.mode is AnalysisMode.COMPARE
        for key, wanted in (
            *((key, not compare) for key in _FILE_ROWS),
            *((key, compare) for key in _COMPARE_ROWS),
        ):
            for widget in self._rows[key]:
                self._context.modes.set_wanted(widget, wanted)
        self.source_combo.apply(source_choices(self.file_facts()))
        simple = self._context.modes.mode() is UiMode.SIMPLE
        self._show_note(self.hidden_note, hidden_note(form) if simple else "")
