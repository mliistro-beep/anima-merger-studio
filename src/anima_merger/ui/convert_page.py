"""The Convert page: change the precision, the LoRA format or the key prefix of a file, or move
a LoRA to a larger generation.

A thin page: the fields are in `convert_fields`, the checks and the words in
`viewmodel/convert_*`, the life of the jobs in `job_tracker` and the form check (debounced, off
the window's thread) in `form_gate`. These commands have no check of their own, so the page
validates everything before Start. Start queues the job, shows the command that is run, follows
the job through the queue and, when it ends, says where the file is (the output that was
submitted, confirmed on disk) and shows what the command printed (the warnings among it).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from PySide6.QtWidgets import (
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from anima_merger.i18n import N_, t
from anima_merger.ui.convert_fields import ConvertFields
from anima_merger.ui.form_gate import FormGate
from anima_merger.ui.job_tracker import JobEnd, JobTracker, RunButton, set_run_state
from anima_merger.ui.job_worker import WorkerClosed
from anima_merger.ui.widgets.command_view import CommandView
from anima_merger.ui.widgets.finding_list import FindingList
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.problem_list import ProblemList
from anima_merger.ui.widgets.run_status import RunStatus
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.convert_form import (
    ConvertForm,
    ConvertOperation,
    InvalidConvertForm,
    convert_job,
    convert_target,
)
from anima_merger.viewmodel.convert_result import (
    details_text,
    queued_text,
    start_headline,
    written_file,
)
from anima_merger.viewmodel.convert_validation import validate_form
from anima_merger.viewmodel.finding_rows import rows_of_job
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.model_summary import FileFacts

# The sidebar entry and the top of the page name remap, so it is found without opening the
# Operation list (M4.10g2, idea 4).
CONVERT_TITLE = N_("Convert and remap")
CONVERT_SUMMARY = N_(
    "Change the precision, format or prefix of a file, or remap a LoRA to a larger "
    "generation (for example from 28 to 40 blocks, the 2.9B)."
)

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_START_TIP = N_("Queue the job. It runs in the background: follow it in the Queue page.")
_READING_TIP = N_("The file is being read. Wait a moment.")


@dataclass(frozen=True)
class _Submitted:
    """What the page wants back when its job ends."""

    operation: ConvertOperation
    target: Path | None


type Snapshot = tuple[ConvertForm, FileFacts | None]


class ConvertPage(QWidget):
    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.fields = ConvertFields(context)
        self._language = context.language
        self.tracker = JobTracker(context.worker, self)
        self._build()
        self.gate = FormGate(self._snapshot, self._compute, self.todo_label, self)
        self.fields.changed.connect(self._on_fields_changed)
        self.gate.changed.connect(self._refresh)
        self.tracker.ended.connect(self._on_ended)
        self.tracker.busy_changed.connect(self._on_busy_changed)
        self._on_fields_changed()

    # -- building -----------------------------------------------------------------------------

    def _build(self) -> None:
        self.todo_label = ProblemList(t("Before you can start:"))
        self.start_button = QPushButton(t("Start"))
        self.start_button.clicked.connect(self._submit)
        self._run_buttons = (RunButton(self.start_button, t(_START_TIP)),)
        self.run_status = RunStatus()
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.run_status)
        buttons.addWidget(self.start_button)
        self.result_label = plain_label(wrap=True, bold=True)
        self.finding_list = FindingList(self._language)
        self.details_view = QPlainTextEdit()
        self.details_view.setReadOnly(True)
        self.details_view.setAccessibleName(t("What the command printed"))
        self.details_view.setMaximumHeight(160)
        self.details_view.setVisible(False)
        self.command_view = CommandView()
        body = QWidget()
        column = QVBoxLayout(body)
        column.addWidget(plain_label(t(CONVERT_TITLE), bold=True))
        column.addWidget(plain_label(t(CONVERT_SUMMARY), wrap=True))
        column.addWidget(self.fields)
        column.addWidget(self.todo_label)
        column.addLayout(buttons)
        column.addWidget(self.result_label)
        column.addWidget(self.finding_list)
        column.addWidget(self.details_view)
        column.addWidget(self.command_view)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    # -- what can be done now ------------------------------------------------------------------

    def _snapshot(self) -> Snapshot:
        return self.fields.current_form(), self.fields.facts()

    @staticmethod
    def _compute(snapshot: object) -> tuple[FormProblem, ...]:
        form, facts = cast(Snapshot, snapshot)
        return validate_form(form, facts)

    def is_checking_form(self) -> bool:
        """Whether the form is waiting for, or running, its check (Start is off then)."""
        return self.gate.is_checking()

    def _on_fields_changed(self) -> None:
        self.gate.invalidate()
        self._refresh()

    def _on_busy_changed(self, _busy: bool) -> None:
        self._refresh()

    def _blocker(self) -> str | None:
        """Why Start is off apart from a running job, or None."""
        return t(_READING_TIP) if self.fields.file.is_reading() else self.gate.blocker()

    def _refresh(self) -> None:
        busy, blocker = self.tracker.is_busy(), self._blocker()
        set_run_state(self._run_buttons, busy=busy, blocker=blocker)
        self.run_status.show_state(
            busy=busy, blocker=blocker, problem_count=self.gate.problems_behind(blocker)
        )

    def _fail(self, text: str) -> None:
        self.result_label.setText(text)
        self.result_label.setStyleSheet(ERROR_STYLE)

    # -- start ---------------------------------------------------------------------------------

    def _submit(self) -> None:
        self.result_label.setStyleSheet("")
        form = self.fields.current_form()
        try:
            spec = convert_job(form)
            self.tracker.submit("start", spec, _Submitted(form.operation, convert_target(form)))
        except (InvalidConvertForm, WorkerClosed) as problem:
            self._fail(str(problem))
            return
        self.details_view.clear()
        self.details_view.setVisible(False)
        self.finding_list.clear()
        self.result_label.setText(queued_text(form.operation))
        self.command_view.show_command(spec.args)
        self._refresh()

    def _on_ended(self, end: JobEnd) -> None:
        submitted = cast(_Submitted, end.context)
        written = written_file(submitted.target, end.lines, end.job)
        self.result_label.setText(start_headline(submitted.operation, end.job, written))
        self.finding_list.set_rows(rows_of_job(end.job))
        text = details_text(end.lines, end.job)
        self.details_view.setPlainText(text)
        self.details_view.setVisible(bool(text))
        self._refresh()
