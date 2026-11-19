"""The Analysis page: look inside a checkpoint or a LoRA, or compare two checkpoints.

The read runs in a background call (`BackgroundCall`) with a `ProgressBox`: the page shows its
progress on a timer and Cancel asks the core to stop. Changing a field stops a read that runs, so
the result shown is always the one of the files in the fields; switching to another page does
not, so a long comparison goes on while the user looks elsewhere. The report is the text of the
command (in English, like the other texts of the core for now), with the heat map under it; Save
JSON and Save CSV write the result already computed, with the same files the command writes. The
fields are in `analysis_fields`, the work in `viewmodel/analysis_run`.
"""

from collections.abc import Hashable
from pathlib import Path
from typing import TYPE_CHECKING, cast

from PySide6.QtCore import QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from anima_merger.core.jobs import Cancelled
from anima_merger.i18n import t
from anima_merger.ui.analysis_fields import AnalysisFields
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.form_gate import FormGate
from anima_merger.ui.widgets.heatmap_view import HeatmapView
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.problem_list import ProblemList
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.analysis_failure import FailureContext, failure_text
from anima_merger.viewmodel.analysis_form import AnalysisForm, AnalysisMode, made_for, validate_form
from anima_merger.viewmodel.analysis_run import (
    AnalysisResult,
    analyze_file,
    compare_files,
    save_csv,
    save_json,
)
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.model_summary import FileFacts
from anima_merger.viewmodel.path_text import with_filter_ending
from anima_merger.viewmodel.progress_box import ProgressBox

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_PROGRESS_MS = 200
type Snapshot = tuple[AnalysisForm, FileFacts | None, int | None, int | None]


class AnalysisPage(QWidget):
    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._language = context.language
        self._box: ProgressBox | None = None
        self._context: FailureContext = "analysis"  # what the run in progress does
        self.result: AnalysisResult | None = None
        self.fields = AnalysisFields(context)
        self._call = BackgroundCall(self)
        self._save_call = BackgroundCall(self)
        self._timer = QTimer(self)
        self._timer.setInterval(_PROGRESS_MS)
        self._timer.timeout.connect(self._show_progress)
        self._build()
        self.gate = FormGate(self._snapshot, self._compute, self.todo_label, self)
        self.fields.changed.connect(self._on_fields_changed)
        self.gate.changed.connect(self._refresh)
        self._call.done.connect(self._on_done)
        self._save_call.done.connect(self._on_saved)
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.stop)
        self._on_fields_changed()

    # -- building -----------------------------------------------------------------------------

    def _build(self) -> None:
        self.todo_label = ProblemList()
        self.run_button = QPushButton()
        self.run_button.clicked.connect(self.start)
        self.cancel_button = QPushButton(t("Cancel"))
        self.cancel_button.clicked.connect(self.cancel)
        self.progress_bar = QProgressBar()
        self.progress_bar.setAccessibleName(t("Progress of the analysis"))
        actions = QHBoxLayout()
        actions.addWidget(self.progress_bar, 1)
        actions.addWidget(self.cancel_button)
        actions.addWidget(self.run_button)
        self.headline_label = plain_label(wrap=True, bold=True)
        self.problem_label = plain_label(wrap=True)
        self.problem_label.setStyleSheet(ERROR_STYLE)
        self.report_view = QPlainTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.report_view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.report_view.setAccessibleName(t("Report of the analysis"))
        self.report_view.setMinimumHeight(260)
        self.heatmap_view = HeatmapView()
        self.no_map_label = plain_label(wrap=True)
        self.map_help = {
            mode: HelpButton(key, self._language)
            for mode, key in (
                (AnalysisMode.FILE, "analyze.heatmap"),
                (AnalysisMode.COMPARE, "compare.heatmap"),
            )
        }
        self._map_row = QHBoxLayout()
        self._map_row.addWidget(plain_label(t("Heat map per block")))
        for button in self.map_help.values():
            self._map_row.addWidget(button)
        self._map_row.addStretch(1)
        self._build_saves()
        body = QWidget()
        column = QVBoxLayout(body)
        column.addWidget(plain_label(t("Analysis"), bold=True))
        column.addWidget(self.fields)
        column.addWidget(self.todo_label)
        column.addLayout(actions)
        for widget in (self.headline_label, self.problem_label, self.report_view):
            column.addWidget(widget)
        column.addLayout(self._map_row)
        column.addWidget(self.heatmap_view)
        column.addWidget(self.no_map_label)
        column.addLayout(self._saves)
        column.addWidget(self.saved_label)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self._show_result(None)

    def _build_saves(self) -> None:
        self.json_button = QPushButton(t("Save JSON..."))
        self.json_button.clicked.connect(lambda: self._choose_save("json"))
        self.csv_button = QPushButton(t("Save CSV..."))
        self.csv_button.clicked.connect(lambda: self._choose_save("csv"))
        self._saves = QHBoxLayout()
        self._saves.addWidget(self.json_button)
        self._saves.addWidget(HelpButton("analyze.json", self._language))
        self._saves.addWidget(self.csv_button)
        self._saves.addWidget(HelpButton("analyze.csv", self._language))
        self._saves.addStretch(1)
        self.saved_label = plain_label(wrap=True)

    # -- the form ------------------------------------------------------------------------------

    def _snapshot(self) -> Snapshot:
        fields = self.fields
        return (
            fields.current_form(),
            fields.file_facts(),
            fields.a.block_count(),
            fields.b.block_count(),
        )

    @staticmethod
    def _compute(snapshot: Hashable) -> tuple[FormProblem, ...]:
        form, facts, a_count, b_count = cast(Snapshot, snapshot)
        return validate_form(form, facts, a_count, b_count)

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

    def _refresh(self) -> None:
        compare = self.fields.mode() is AnalysisMode.COMPARE
        for mode, button in self.map_help.items():
            button.setVisible(mode is self.fields.mode())
        self.run_button.setText(t("Compare") if compare else t("Analyze"))
        running = self.is_running()
        blocker = self._blocker()
        self.run_button.setEnabled(not running and blocker is None)
        self.run_button.setToolTip(
            blocker
            or (
                t(
                    "Read both checkpoints whole and compare them block by block. Nothing is "
                    "written."
                )
                if compare
                else t("Read the file and show what it is. Nothing is written.")
            )
        )
        self.cancel_button.setEnabled(running)
        self.progress_bar.setVisible(running)

    # -- running -------------------------------------------------------------------------------

    def _blocker(self) -> str | None:
        """Why the run button is off apart from a run in progress, or None. In the first mode the
        file must be read first: the end of its read changes the form, and that would stop a run
        started before it."""
        file_mode = self.fields.mode() is AnalysisMode.FILE
        if file_mode and self.fields.file.is_reading():
            return t("The file is being read. Wait a moment.")
        return self.gate.blocker()

    def start(self) -> None:
        if self.is_running() or self._blocker() is not None:
            return
        form = self.fields.current_form()
        box = ProgressBox()
        self._box = box
        self._show_result(None)
        self._context = "comparison" if form.mode is AnalysisMode.COMPARE else "analysis"
        if form.mode is AnalysisMode.COMPARE:
            a, b = form.a.strip(), form.b.strip()
            self._call.start(lambda: compare_files(a, b, progress=box.report, cancel=box.stopped))
            self.headline_label.setText(t("Comparing... both checkpoints are being read."))
        else:
            path, header_only = form.file.strip(), form.header_only
            source_blocks = made_for(form.source_blocks)
            self._call.start(
                lambda: analyze_file(
                    path,
                    header_only=header_only,
                    source_blocks=source_blocks,
                    progress=box.report,
                    cancel=box.stopped,
                )
            )
            self.headline_label.setText(t("Analyzing... the file is being read."))
        self.progress_bar.setRange(0, 0)
        self._timer.start()
        self._refresh()

    def cancel(self) -> None:
        """Stop the read that runs; its answer is dropped."""
        if self._box is not None:
            self._box.stop()
        self._call.forget()
        self._timer.stop()
        self.headline_label.setText(t("The analysis was cancelled. Nothing was written."))
        self._refresh()

    def stop(self) -> None:
        """Stop a read when the app closes, without a word: nobody is there to read it."""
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
        if isinstance(outcome, AnalysisResult):
            self._show_result(outcome)
        elif isinstance(outcome, Cancelled):
            self.headline_label.setText(t("The analysis was cancelled. Nothing was written."))
        else:
            self._show_result(None)
            self.headline_label.setText(
                t(
                    "The analysis could not be done: {problem}",
                    problem=failure_text(outcome, self._context),
                )
            )
        self._refresh()

    # -- the result ------------------------------------------------------------------------------

    def _show_result(self, result: AnalysisResult | None) -> None:
        self.result = result
        self.saved_label.clear()
        has = result is not None
        for widget in (self.report_view, self.json_button, self.csv_button):
            widget.setVisible(has)
        self.heatmap_view.setVisible(has and result.heatmap is not None)  # type: ignore[union-attr]
        if result is None:
            self.headline_label.clear()
            self.problem_label.clear()
            self.report_view.clear()
            self.heatmap_view.set_heatmap(None)
            self.no_map_label.clear()
            return
        self.headline_label.setText(
            self._headline(result)
            + " "
            + t(
                "The labels certo, probabile and da verificare su Anima stay in Italian in "
                "every language."
            )
        )
        self.problem_label.setText(result.problem)
        self.report_view.setPlainText("\n".join(result.lines))
        self.heatmap_view.set_heatmap(result.heatmap)
        self.no_map_label.setText(
            t("No heat map: {reason}", reason=result.no_map) if result.no_map else ""
        )

    @staticmethod
    def _headline(result: AnalysisResult) -> str:
        if result.kind == "comparison":
            return t("The comparison is done. Nothing was written. The report is in English.")
        if result.kind == "lora":
            return t(
                "The analysis of the LoRA is done. Nothing was written. The report is in English."
            )
        return t(
            "The analysis of the checkpoint is done. Nothing was written. The report is in English."
        )

    # -- saving --------------------------------------------------------------------------------

    def _choose_save(self, kind: str) -> None:
        if self.result is None:
            return
        caption, file_filter = (
            (t("Save the result as JSON"), t("JSON files (*.json)"))
            if kind == "json"
            else (t("Save the result as CSV"), t("CSV tables (*.csv)"))
        )
        chosen, _ = QFileDialog.getSaveFileName(
            self, caption, "", file_filter, options=QFileDialog.Option.DontConfirmOverwrite
        )
        if chosen:
            self.save(kind, with_filter_ending(chosen, file_filter))

    def save(self, kind: str, dest: str) -> None:
        """Write the result shown to `dest` in a background call."""
        result = self.result
        if result is None:
            return
        write = save_json if kind == "json" else save_csv
        for button in (self.json_button, self.csv_button):
            button.setEnabled(False)
        self.saved_label.setStyleSheet("")
        self.saved_label.setText(t("Saving..."))
        self._save_call.start(lambda: write(result, dest))

    def _on_saved(self, outcome: object) -> None:
        for button in (self.json_button, self.csv_button):
            button.setEnabled(True)
        if isinstance(outcome, Path):
            self.saved_label.setStyleSheet("")
            self.saved_label.setText(t("Saved: {path}", path=outcome))
            return
        self.saved_label.setStyleSheet(ERROR_STYLE)
        self.saved_label.setText(
            t(
                "The file could not be saved: {problem}",
                problem=failure_text(outcome, "saving"),
            )
        )
