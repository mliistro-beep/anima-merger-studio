"""The Compatibility page: check what happens when 2 to 8 LoRAs are used together.

The check is a read (it writes nothing), so it runs in a background call (`BackgroundCall`) with a
`ProgressBox`, as on the Analysis page: progress on a timer, Cancel asks the core to stop, and a
change of a field stops a check that runs, so the result shown is always the one of the LoRAs in
the fields. The result is the overall light in the language of the window, the suggestions (each
with its reliability label, and "Use in Merge LoRA" when it gives a strength or block weights to
use: that page opens with these LoRAs and the value applied, its other choices kept), the report
of the command (in English, like the other texts of the core for now), the two maps of the pair
chosen (the worst pair first) and Save JSON / Save CSV. The fields are in `compat_fields`, the
work in `viewmodel/compat_run`.
"""

from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING, cast

from PySide6.QtCore import QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from anima_merger.cli_op_format import RELIABILITY_LABELS
from anima_merger.core.compat_types import Suggestion
from anima_merger.core.jobs import Cancelled
from anima_merger.i18n import t
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.compat_fields import CompatFields
from anima_merger.ui.form_gate import FormGate
from anima_merger.ui.widgets.heatmap_view import HeatmapView
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.problem_list import ProblemList
from anima_merger.ui.widgets.save_bar import SaveBar, SaveKind
from anima_merger.viewmodel.analysis_failure import failure_text
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.compat_form import CompatForm, validate_form
from anima_merger.viewmodel.compat_run import (
    CompatResult,
    check_loras,
    light_text,
    merge_rows,
    save_csv,
    save_json,
)
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.model_summary import FileFacts
from anima_merger.viewmodel.progress_box import ProgressBox

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_PROGRESS_MS = 200
type Snapshot = tuple[CompatForm, tuple[int | None, ...], tuple[FileFacts | None, ...], int | None]


class CompatPage(QWidget):
    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._language = context.language
        self._use_in_lora_merge: Callable[[tuple[BakeLoraRow, ...]], str] = (
            context.use_in_lora_merge
        )
        self._box: ProgressBox | None = None
        self.result: CompatResult | None = None
        self.suggestion_buttons: list[QPushButton] = []
        self.fields = CompatFields(context)
        self._call = BackgroundCall(self)
        self._timer = QTimer(self)
        self._timer.setInterval(_PROGRESS_MS)
        self._timer.timeout.connect(self._show_progress)
        self._build()
        self.gate = FormGate(self._snapshot, self._compute, self.todo_label, self)
        self.fields.changed.connect(self._on_fields_changed)
        self.gate.changed.connect(self._refresh)
        self._call.done.connect(self._on_done)
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.stop)
        self._on_fields_changed()

    # -- building -----------------------------------------------------------------------------

    def _build(self) -> None:
        self.todo_label = ProblemList()
        self.run_button = QPushButton(t("Check"))
        self.run_button.clicked.connect(self.start)
        self.cancel_button = QPushButton(t("Cancel"))
        self.cancel_button.clicked.connect(self.cancel)
        self.progress_bar = QProgressBar()
        self.progress_bar.setAccessibleName(t("Progress of the check"))
        actions = QHBoxLayout()
        actions.addWidget(self.progress_bar, 1)
        actions.addWidget(self.cancel_button)
        actions.addWidget(self.run_button)
        self.headline_label = plain_label(wrap=True, bold=True)
        self._build_suggestions()
        self.report_view = QPlainTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.report_view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.report_view.setAccessibleName(t("Report of the check"))
        self.report_view.setMinimumHeight(260)
        self._build_maps()
        self.saves = SaveBar(
            self._language,
            {"json": "compat.json", "csv": "compat.csv"},
            {
                "json": lambda result, dest: save_json(cast(CompatResult, result), dest),
                "csv": lambda result, dest: save_csv(cast(CompatResult, result), dest),
            },
        )
        body = QWidget()
        column = QVBoxLayout(body)
        column.addWidget(plain_label(t("Compatibility"), bold=True))
        column.addWidget(self.fields)
        column.addWidget(self.todo_label)
        column.addLayout(actions)
        column.addWidget(self.headline_label)
        column.addWidget(self.suggestions_box)
        column.addWidget(self.send_label)
        column.addWidget(self.report_view)
        column.addWidget(self.maps_box)
        column.addWidget(self.saves)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self._show_result(None)

    def _build_suggestions(self) -> None:
        self.suggestions_box = QFrame()
        self._suggestions = QVBoxLayout(self.suggestions_box)
        self._suggestions.setContentsMargins(0, 0, 0, 0)
        self.send_label = plain_label(wrap=True)  # why a hand-over to Merge LoRA did not happen

    def _build_maps(self) -> None:
        self.pair_combo = QComboBox()
        self.pair_combo.setAccessibleName(t("Pair shown in the maps"))
        self.pair_combo.currentIndexChanged.connect(self._show_pair)
        self.shares_view = HeatmapView()
        self.overlap_view = HeatmapView()
        self.no_map_label = plain_label(wrap=True)
        self.maps_box = QWidget()
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(plain_label(t("Heat maps of the pair")))
        head.addWidget(self.pair_combo, 1)
        head.addWidget(HelpButton("compat.heatmap", self._language))
        column = QVBoxLayout(self.maps_box)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(head)
        for widget in (self.shares_view, self.overlap_view, self.no_map_label):
            column.addWidget(widget)

    # -- the form ------------------------------------------------------------------------------

    def _snapshot(self) -> Snapshot:
        fields = self.fields
        return (
            fields.current_form(),
            fields.lora_counts(),
            fields.lora_facts(),
            fields.base.block_count(),
        )

    @staticmethod
    def _compute(snapshot: Hashable) -> tuple[FormProblem, ...]:
        form, counts, facts, base_count = cast(Snapshot, snapshot)
        return validate_form(form, counts, facts, base_count)

    def _on_fields_changed(self) -> None:
        if self.is_running():
            self.cancel()
        self._show_result(None)
        self.gate.invalidate()
        self._refresh()

    def is_running(self) -> bool:
        return self._call.is_running()

    def is_checking_form(self) -> bool:
        return self.gate.is_checking()

    def _blocker(self) -> str | None:
        """Why Check is off apart from a check in progress, or None. A file still being read
        would change the form when its read ends, and that would stop a check started before."""
        if self.fields.is_reading():
            return t("A file is being read. Wait a moment.")
        return self.gate.blocker()

    def _refresh(self) -> None:
        running = self.is_running()
        blocker = self._blocker()
        self.run_button.setEnabled(not running and blocker is None)
        self.run_button.setToolTip(
            blocker
            or t(
                "Read the factors of the LoRAs and measure every pair. Nothing is written; it "
                "takes a few seconds per pair."
            )
        )
        self.cancel_button.setEnabled(running)
        self.progress_bar.setVisible(running)

    # -- running -------------------------------------------------------------------------------

    def start(self) -> None:
        if self.is_running() or self._blocker() is not None:
            return
        form = self.fields.current_form()
        box = ProgressBox()
        self._box = box
        self._show_result(None)
        rows, base = form.loras, form.base
        self._call.start(lambda: check_loras(rows, base, progress=box.report, cancel=box.stopped))
        self.headline_label.setText(t("Checking... the LoRAs are being read."))
        self.progress_bar.setRange(0, 0)
        self._timer.start()
        self._refresh()

    def cancel(self) -> None:
        """Stop the check that runs; its answer is dropped."""
        if self._box is not None:
            self._box.stop()
        self._call.forget()
        self._timer.stop()
        self.headline_label.setText(t("The check was cancelled. Nothing was written."))
        self._refresh()

    def stop(self) -> None:
        """Stop a check when the app closes, without a word: nobody is there to read it."""
        if self._box is not None:
            self._box.stop()

    def _show_progress(self) -> None:
        percent = None if self._box is None else self._box.percent()
        if percent is None:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(percent)

    def _on_done(self, outcome: object) -> None:
        self._timer.stop()
        self._box = None
        if isinstance(outcome, CompatResult):
            self._show_result(outcome)
        elif isinstance(outcome, Cancelled):
            self.headline_label.setText(t("The check was cancelled. Nothing was written."))
        else:
            self._show_result(None)
            self.headline_label.setText(
                t(
                    "The check could not be done: {problem}",
                    problem=failure_text(outcome, "compatibility"),
                )
            )
        self._refresh()

    # -- the result ------------------------------------------------------------------------------

    def _show_result(self, result: CompatResult | None) -> None:
        self.result = result
        self.saves.set_result(result)
        self.send_label.clear()
        has = result is not None
        for widget in (self.suggestions_box, self.report_view, self.maps_box):
            widget.setVisible(has)
        self._fill_suggestions(result)
        self.pair_combo.blockSignals(True)
        self.pair_combo.clear()
        if result is not None:
            self.pair_combo.addItems([pair.label for pair in result.pairs])
            self.pair_combo.setCurrentIndex(result.worst)
        self.pair_combo.blockSignals(False)
        if result is None:
            self.headline_label.clear()
            self.report_view.clear()
            self._show_pair()
            return
        self.headline_label.setText(
            t(
                "The check is done: the overall light is {light}. Nothing was written. The "
                "report is in English.",
                light=light_text(result.report.light),
            )
            + " "
            + t(
                "The labels certo, probabile and da verificare su Anima stay in Italian in "
                "every language."
            )
        )
        self.report_view.setPlainText("\n".join(result.lines))
        self._show_pair()

    def _show_pair(self, *_unused: object) -> None:
        index = self.pair_combo.currentIndex()
        pair = (
            self.result.pairs[index]
            if self.result is not None and 0 <= index < len(self.result.pairs)
            else None
        )
        self.shares_view.set_heatmap(None if pair is None else pair.shares)
        self.overlap_view.set_heatmap(None if pair is None else pair.overlap)
        has_maps = pair is not None and pair.shares is not None
        self.shares_view.setVisible(has_maps)
        self.overlap_view.setVisible(has_maps)
        problem = "" if pair is None or not pair.problem else pair.problem
        self.no_map_label.setText(t("No heat map: {reason}", reason=problem) if problem else "")

    # -- the suggestions -----------------------------------------------------------------------

    def _fill_suggestions(self, result: CompatResult | None) -> None:
        while self._suggestions.count():
            item = self._suggestions.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        self.suggestion_buttons = []
        if result is None:
            return
        head = QHBoxLayout()
        head.addWidget(plain_label(t("Suggestions"), bold=True))
        head.addWidget(HelpButton("compat.limit.suggestions", self._language))
        head.addStretch(1)
        host = QWidget()
        host.setLayout(head)
        self._suggestions.addWidget(host)
        if not result.report.suggestions:
            self._suggestions.addWidget(
                plain_label(t("None: the measures give nothing to fix."), wrap=True)
            )
            return
        for number, suggestion in enumerate(result.report.suggestions, start=1):
            self._suggestions.addWidget(self._suggestion_row(result, number, suggestion))

    def _suggestion_row(self, result: CompatResult, number: int, suggestion: Suggestion) -> QWidget:
        text = t(
            "{number}. [{label}] {text}",
            number=number,
            label=RELIABILITY_LABELS[suggestion.reliability],
            text=suggestion.text,
        )
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(plain_label(text, wrap=True), 1)
        rows = merge_rows(result, suggestion)
        if rows is not None:
            button = QPushButton(t("Use in Merge LoRA"))
            button.setToolTip(
                t(
                    "Open the Merge LoRA page with these LoRAs and this value applied. They "
                    "replace the LoRAs now in its list (it asks first when that list has other "
                    "files); its other choices stay as you left them. Generate a test image "
                    "before trusting it."
                )
            )
            button.clicked.connect(lambda _checked=False, sent=rows: self._send(sent))
            self.suggestion_buttons.append(button)
            row.addWidget(button)
        host = QWidget()
        host.setLayout(row)
        return host

    def _send(self, rows: tuple[BakeLoraRow, ...]) -> None:
        """Hand the rows to the Merge LoRA page; say why when nothing was changed."""
        self.send_label.setText(self._use_in_lora_merge(rows))

    # -- saving --------------------------------------------------------------------------------

    def save(self, kind: SaveKind, dest: str) -> None:
        """Write the result shown to `dest` in a background call."""
        self.saves.save(kind, dest)
