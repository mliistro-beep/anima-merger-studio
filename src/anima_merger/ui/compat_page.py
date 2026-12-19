"""The Compatibility page: check what happens when 2 to 8 LoRAs are used together, or compare the
epochs of one LoRA.

Two modes, chosen with two buttons at the top; only the fields of the mode chosen are shown, the
others keep their values (the epochs fields are in `epochs_fields`, their result besides the
report in `epochs_result`, the work in `viewmodel/epochs_run`).

The check is a read (it writes nothing), so it runs in a background call (`BackgroundCall`) with a
`ProgressBox`, as on the Analysis page: progress on a timer, Cancel asks the core to stop, and a
change of a field stops a check that runs, so the result shown is always the one of the LoRAs in
the fields. The result is the overall light in the language of the window, the suggestions (each
with its reliability label, and "Use in Merge LoRA" when it gives a strength or block weights to
use: that page opens with these LoRAs and the value applied, its other choices kept; "Fix
conflict" for a conflict fix: the Fix conflict page opens with the two LoRAs), the report
of the command (in English, like the other texts of the core for now), the two maps of the pair
chosen (the worst pair first) and Save JSON / Save CSV. The fields are in `compat_fields`, the
work in `viewmodel/compat_run`.
"""

from collections.abc import Callable, Hashable
from pathlib import Path
from typing import TYPE_CHECKING, cast

from PySide6.QtCore import QTimer
from PySide6.QtGui import QFontDatabase, QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from anima_merger.cli_op_format import RELIABILITY_LABELS
from anima_merger.core.compat_types import Suggestion
from anima_merger.core.jobs import Cancelled
from anima_merger.i18n import N_, t
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.compat_fields import CompatFields
from anima_merger.ui.epochs_fields import EpochsFields
from anima_merger.ui.epochs_result import EpochsResultView
from anima_merger.ui.form_gate import FormGate
from anima_merger.ui.widgets.finding_list import FindingList
from anima_merger.ui.widgets.heatmap_view import HeatmapView
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.problem_list import ProblemList
from anima_merger.ui.widgets.run_status import RunStatus
from anima_merger.ui.widgets.save_bar import SaveBar, SaveKind
from anima_merger.viewmodel import epochs_run
from anima_merger.viewmodel.analysis_failure import failure_text
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.compat_fix_handoff import FixPair, fix_pair
from anima_merger.viewmodel.compat_form import CompatForm, CompatMode, validate_form
from anima_merger.viewmodel.compat_run import (
    CompatResult,
    check_loras,
    light_text,
    merge_rows,
    save_csv,
    save_json,
)
from anima_merger.viewmodel.epochs_form import EpochsForm, EpochsLook
from anima_merger.viewmodel.epochs_form import validate_form as validate_epochs
from anima_merger.viewmodel.epochs_run import EpochsResult, compare_epoch_files, summary_text
from anima_merger.viewmodel.finding_rows import rows_of_error, rows_of_findings
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.model_summary import FileFacts
from anima_merger.viewmodel.preview_handoff import LoraHandoff, pair_handoff
from anima_merger.viewmodel.progress_box import ProgressBox

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_PROGRESS_MS = 200
type LorasSnapshot = tuple[
    CompatForm, tuple[int | None, ...], tuple[FileFacts | None, ...], int | None
]
type EpochsSnapshot = tuple[EpochsForm, EpochsLook | None, int | None]
type Result = CompatResult | EpochsResult
_LABELS_NOTE = N_(
    "The labels certo, probabile and da verificare su Anima stay in Italian in every language."
)


def _save_json(result: object, dest: str) -> Path:
    if isinstance(result, EpochsResult):
        return epochs_run.save_json(result, dest)
    return save_json(cast(CompatResult, result), dest)


def _save_csv(result: object, dest: str) -> Path:
    if isinstance(result, EpochsResult):
        return epochs_run.save_csv(result, dest)
    return save_csv(cast(CompatResult, result), dest)


class CompatPage(QWidget):
    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._language = context.language
        self._use_in_lora_merge: Callable[[tuple[BakeLoraRow, ...]], str] = (
            context.use_in_lora_merge
        )
        self._use_in_compat_fix: Callable[[FixPair], str] = context.use_in_compat_fix
        self._loras_in_preview: Callable[[LoraHandoff], str] = context.loras_in_preview
        self._box: ProgressBox | None = None
        self.result: Result | None = None
        self.suggestion_buttons: list[QPushButton] = []
        self.fields = CompatFields(context)
        self.epochs_fields = EpochsFields(context)
        self._call = BackgroundCall(self)
        self._timer = QTimer(self)
        self._timer.setInterval(_PROGRESS_MS)
        self._timer.timeout.connect(self._show_progress)
        self._build()
        self.gate = FormGate(self._snapshot, self._compute, self.todo_label, self)
        # each set of fields counts only in its own mode: a read that ends in the hidden one
        # must not stop the work of the mode shown
        self.fields.changed.connect(lambda: self._on_changed_in(CompatMode.LORAS))
        self.epochs_fields.changed.connect(lambda: self._on_changed_in(CompatMode.EPOCHS))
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
        self.run_status = RunStatus()
        actions = QHBoxLayout()
        actions.addWidget(self.progress_bar, 1)
        actions.addWidget(self.run_status, 1)
        actions.addWidget(self.cancel_button)
        actions.addWidget(self.run_button)
        self.headline_label = plain_label(wrap=True, bold=True)
        self.finding_list = FindingList(self._language)
        self._build_suggestions()
        self.report_view = QPlainTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.report_view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.report_view.setAccessibleName(t("Report of the check"))
        self.report_view.setMinimumHeight(260)
        self._build_maps()
        self.epochs_view = EpochsResultView(self._language)
        self.saves = SaveBar(
            self._language,
            {"json": "compat.json", "csv": "compat.csv"},
            {"json": _save_json, "csv": _save_csv},
        )
        body = QWidget()
        column = QVBoxLayout(body)
        column.addWidget(plain_label(t("Compatibility"), bold=True))
        column.addLayout(self._build_modes())
        column.addWidget(self.fields)
        column.addWidget(self.epochs_fields)
        column.addWidget(self.todo_label)
        column.addLayout(actions)
        column.addWidget(self.headline_label)
        column.addWidget(self.finding_list)
        column.addWidget(self.suggestions_box)
        column.addWidget(self.send_label)
        column.addWidget(self.epochs_view)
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

    def _build_modes(self) -> QHBoxLayout:
        self.loras_button = QRadioButton(t("LoRAs used together"))
        self.epochs_button = QRadioButton(t("Epochs of one LoRA"))
        self.loras_button.setChecked(True)
        self._mode_group = QButtonGroup(self)
        for button in (self.loras_button, self.epochs_button):
            self._mode_group.addButton(button)
        self.loras_button.toggled.connect(lambda _checked: self._on_mode_changed())
        row = QHBoxLayout()
        row.addWidget(plain_label(t("What to do")))
        row.addWidget(self.loras_button)
        row.addWidget(self.epochs_button)
        row.addWidget(HelpButton("compat.limit.modes", self._language))
        row.addStretch(1)
        return row

    def mode(self) -> CompatMode:
        return CompatMode.EPOCHS if self.epochs_button.isChecked() else CompatMode.LORAS

    def _build_suggestions(self) -> None:
        self.suggestions_box = QFrame()
        self._suggestions = QVBoxLayout(self.suggestions_box)
        self._suggestions.setContentsMargins(0, 0, 0, 0)
        self.send_label = plain_label(wrap=True)  # why a hand-over to Merge LoRA did not happen

    def _build_maps(self) -> None:
        self.pair_combo = QComboBox()
        self.pair_combo.setAccessibleName(t("Pair shown in the maps"))
        self.pair_combo.currentIndexChanged.connect(self._show_pair)
        self.preview_button = QPushButton(t("Try in the Preview"))
        self.preview_button.setToolTip(
            t(
                "Open the Preview page in Image mode with the two LoRAs of this pair and the "
                "strengths of the check. They replace the LoRAs now in its list (it asks first "
                "when that list has other files); nothing starts by itself."
            )
        )
        self.preview_button.clicked.connect(self.send_to_preview)
        self.preview_label = plain_label(wrap=True)  # why nothing was sent
        self.shares_view = HeatmapView()
        self.overlap_view = HeatmapView()
        self.no_map_label = plain_label(wrap=True)
        self.maps_box = QWidget()
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(plain_label(t("Heat maps of the pair")))
        head.addWidget(self.pair_combo, 1)
        head.addWidget(HelpButton("compat.heatmap", self._language))
        head.addWidget(self.preview_button)
        head.addWidget(HelpButton("compat.limit.preview", self._language))
        column = QVBoxLayout(self.maps_box)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(head)
        for widget in (
            self.preview_label,
            self.shares_view,
            self.overlap_view,
            self.no_map_label,
        ):
            column.addWidget(widget)

    # -- the form ------------------------------------------------------------------------------

    def _snapshot(self) -> tuple[CompatMode, LorasSnapshot | EpochsSnapshot]:
        if self.mode() is CompatMode.EPOCHS:
            epochs = self.epochs_fields
            return (
                CompatMode.EPOCHS,
                (epochs.current_form(), epochs.look(), epochs.base.block_count()),
            )
        fields = self.fields
        return (
            CompatMode.LORAS,
            (
                fields.current_form(),
                fields.lora_counts(),
                fields.lora_facts(),
                fields.base.block_count(),
            ),
        )

    @staticmethod
    def _compute(snapshot: Hashable) -> tuple[FormProblem, ...]:
        mode, values = cast(tuple[CompatMode, LorasSnapshot | EpochsSnapshot], snapshot)
        if mode is CompatMode.EPOCHS:
            form, look, base = cast(EpochsSnapshot, values)
            return validate_epochs(form, look, base)
        loras, counts, facts, base_count = cast(LorasSnapshot, values)
        return validate_form(loras, counts, facts, base_count)

    def _on_changed_in(self, mode: CompatMode) -> None:
        if self.mode() is mode:
            self._on_fields_changed()

    def _on_mode_changed(self) -> None:
        self._on_fields_changed()
        if self.mode() is CompatMode.EPOCHS:
            self.epochs_fields.look_again_if_refused()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt name
        super().showEvent(event)
        if self.mode() is CompatMode.EPOCHS:
            self.epochs_fields.look_again_if_refused()

    def _on_fields_changed(self) -> None:
        running = self.is_running()
        self._show_result(None)
        if running:
            self.cancel()  # after the result is cleared, so the headline says it was cancelled
        self.gate.invalidate()
        self._refresh()

    def is_running(self) -> bool:
        return self._call.is_running()

    def is_checking_form(self) -> bool:
        return self.gate.is_checking()

    def _blocker(self) -> str | None:
        """Why Check is off apart from a check in progress, or None. A file still being read
        would change the form when its read ends, and that would stop a check started before."""
        epochs = self.mode() is CompatMode.EPOCHS
        if (self.epochs_fields if epochs else self.fields).is_reading():
            return t("A file is being read. Wait a moment.")
        return self.gate.blocker()

    def _refresh(self) -> None:
        epochs = self.mode() is CompatMode.EPOCHS
        self.fields.setVisible(not epochs)
        self.epochs_fields.setVisible(epochs)
        running = self.is_running()
        blocker = self._blocker()
        self.run_button.setText(t("Compare") if epochs else t("Check"))
        self.run_button.setEnabled(not running and blocker is None)
        self.run_status.show_state(
            busy=False,  # the progress bar says it while a run goes on: the line is hidden
            blocker=None if running else blocker,
            problem_count=self.gate.problems_behind(blocker),
        )
        tip = (
            t(
                "Read the factors of every epoch and compare them with each other. Nothing is "
                "written."
            )
            if epochs
            else t(
                "Read the factors of the LoRAs and measure every pair. Nothing is written; it "
                "takes a few seconds per pair."
            )
        )
        self.run_button.setToolTip(blocker or tip)
        self.cancel_button.setEnabled(running)
        self.progress_bar.setVisible(running)

    # -- running -------------------------------------------------------------------------------

    def start(self) -> None:
        if self.is_running() or self._blocker() is not None:
            return
        box = ProgressBox()
        self._box = box
        self._show_result(None)
        if self.mode() is CompatMode.EPOCHS:
            epochs = self.epochs_fields.current_form()
            self._call.start(
                lambda: compare_epoch_files(epochs, progress=box.report, cancel=box.stopped)
            )
            self.headline_label.setText(t("Comparing... the epochs are being read."))
        else:
            form = self.fields.current_form()
            rows, base = form.loras, form.base
            self._call.start(
                lambda: check_loras(rows, base, progress=box.report, cancel=box.stopped)
            )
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
        self.headline_label.setText(self._cancelled_text())
        self._refresh()

    def _cancelled_text(self) -> str:
        if self.mode() is CompatMode.EPOCHS:
            return t("The comparison was cancelled. Nothing was written.")
        return t("The check was cancelled. Nothing was written.")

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
        if isinstance(outcome, (CompatResult, EpochsResult)):
            self._show_result(outcome)
        elif isinstance(outcome, Cancelled):
            self.headline_label.setText(self._cancelled_text())
        else:
            self._show_result(None)
            if self.mode() is CompatMode.EPOCHS:
                problem = failure_text(outcome, "comparison")
                text = t("The comparison could not be done: {problem}", problem=problem)
            else:
                problem = failure_text(outcome, "compatibility")
                text = t("The check could not be done: {problem}", problem=problem)
            self.headline_label.setText(text)
            if isinstance(outcome, BaseException):
                self.finding_list.set_rows(rows_of_error(outcome, problem))
        self._refresh()

    # -- the result ------------------------------------------------------------------------------

    def _show_result(self, result: Result | None) -> None:
        self.result = result
        self.saves.set_result(result)
        self.send_label.clear()
        found = () if result is None else result.report.findings
        self.finding_list.set_rows(rows_of_findings(found))
        loras = result if isinstance(result, CompatResult) else None
        epochs = result if isinstance(result, EpochsResult) else None
        self.report_view.setVisible(result is not None)
        for widget in (self.suggestions_box, self.maps_box):
            widget.setVisible(loras is not None)
        self._fill_suggestions(loras)
        self.epochs_view.set_result(epochs)
        self.pair_combo.blockSignals(True)
        self.pair_combo.clear()
        if loras is not None:
            self.pair_combo.addItems([pair.label for pair in loras.pairs])
            self.pair_combo.setCurrentIndex(loras.worst)
        self.pair_combo.blockSignals(False)
        self._show_pair()
        if result is None:
            self.headline_label.clear()
            self.report_view.clear()
            return
        headline = (
            summary_text(result)
            if isinstance(result, EpochsResult)
            else t(
                "The check is done: the overall light is {light}. Nothing was written. The "
                "report is in English.",
                light=light_text(result.report.light),
            )
        )
        self.headline_label.setText(headline + " " + t(_LABELS_NOTE))
        self.report_view.setPlainText("\n".join(result.lines))

    def _show_pair(self, *_unused: object) -> None:
        self._say_preview("")  # what was said is about the pair before
        index = self.pair_combo.currentIndex()
        result = self.result if isinstance(self.result, CompatResult) else None
        pair = (
            result.pairs[index] if result is not None and 0 <= index < len(result.pairs) else None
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
        pair = fix_pair(result.rows, suggestion)
        if pair is not None:
            button = QPushButton(t("Fix conflict"))
            button.setToolTip(
                t(
                    "Open the Fix conflict page with these two LoRAs: the one to fix and the one "
                    "kept as it is. The strengths and block weights of this check are not "
                    "carried: the fix works on the LoRAs at strength 1. It asks first when that "
                    "page has other files."
                )
            )
            button.clicked.connect(lambda _checked=False, sent=pair: self._send_fix(sent))
            self.suggestion_buttons.append(button)
            row.addWidget(button)
        host = QWidget()
        host.setLayout(row)
        return host

    def _send(self, rows: tuple[BakeLoraRow, ...]) -> None:
        """Hand the rows to the Merge LoRA page; say why when nothing was changed."""
        self.send_label.setText(self._use_in_lora_merge(rows))

    def _send_fix(self, pair: FixPair) -> None:
        """Hand the pair to the Fix conflict page; say why when nothing was changed."""
        self.send_label.setText(self._use_in_compat_fix(pair))

    def send_to_preview(self) -> None:
        """Hand the pair chosen to the Preview page; say why when nothing was changed."""
        index = self.pair_combo.currentIndex()
        result = self.result
        if not isinstance(result, CompatResult) or not 0 <= index < len(result.pairs):
            return
        pair = result.report.pairs[index]
        sent = pair_handoff(result.rows, pair.a, pair.b)
        if sent is not None:
            self._say_preview(self._loras_in_preview(sent))

    def _say_preview(self, text: str) -> None:
        self.preview_label.setText(text)
        self.preview_label.setVisible(bool(text))

    def measure_rows(self, rows: tuple[BakeLoraRow, ...]) -> None:
        """Show the mode of the LoRAs used together with these rows (a hand-over: Check the pair
        again of the Fix conflict page). The change stops a check that runs, as any change
        does."""
        self.loras_button.setChecked(True)
        self.fields.set_rows(rows)

    def compare_epoch_files(self, files: tuple[str, ...]) -> None:
        """Show the epochs mode with these files to compare (a hand-over: Analyze all epochs of
        the Library). The order matters: the mode, then the source, then the files. A folder
        chosen stays in its field; nothing starts."""
        self.epochs_button.setChecked(True)
        self.epochs_fields.files_button.setChecked(True)
        self.epochs_fields.set_files(files)

    # -- saving --------------------------------------------------------------------------------

    def save(self, kind: SaveKind, dest: str) -> None:
        """Write the result shown to `dest` in a background call."""
        self.saves.save(kind, dest)
