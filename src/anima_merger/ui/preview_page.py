"""The Preview page: one image (`generate`) or a grid of images (`grid`) from the same form.

A thin page: the fields are in `preview_fields` and `preview_grid_fields`, the checks and the
words in `viewmodel/preview_*`, the grid jobs in `preview_grid_run`, the life of the jobs in
`job_tracker` and the form check (debounced, off the window's thread) in `form_gate`. A row of
buttons at the top chooses the mode (`widgets/preview_mode_bar`); the base of the form stays
when the mode changes. The page says whether an image can be made at all (the runtime and the
two models, read off the thread when the page is shown) and offers the Runtime and models
window. Check runs the command with `--check`; Start queues the job and follows its progress
with Cancel. An image ends with buttons to open it, open its folder or make another one with a
new seed; a grid ends with its sheet, and "Resume the grid" when it did not end. The form, the
axes and the mode are remembered between runs in the window's QSettings.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QShowEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.form_gate import FormGate
from anima_merger.ui.job_tracker import JobEnd, JobTracker, RunButton, set_run_state
from anima_merger.ui.job_worker import WorkerClosed
from anima_merger.ui.preview_fields import PreviewFields
from anima_merger.ui.preview_grid_fields import GridFields
from anima_merger.ui.preview_grid_result import GridResultBox
from anima_merger.ui.preview_grid_run import GRID_CHECK, GRID_START, GridRun, GridSubmitted
from anima_merger.ui.widgets.command_view import CommandView
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.image_view import ImageView
from anima_merger.ui.widgets.job_progress import JobProgress, snapshot_of
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.preview_mode_bar import PreviewModeBar
from anima_merger.ui.widgets.problem_list import ProblemList
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.preview_form import (
    InvalidPreviewForm,
    PreviewForm,
    generate_job,
    preview_target,
)
from anima_merger.viewmodel.preview_grid_form import GridForm
from anima_merger.viewmodel.preview_grid_memory import (
    GRID_MODE,
    IMAGE_MODE,
    grid_from_text,
    grid_to_text,
    mode_from_text,
)
from anima_merger.viewmodel.preview_grid_result import grid_queued_text
from anima_merger.viewmodel.preview_grid_validation import validate_grid
from anima_merger.viewmodel.preview_memory import form_from_text, form_to_text
from anima_merger.viewmodel.preview_output import start_image
from anima_merger.viewmodel.preview_ready import Readiness, read_readiness, readiness_text
from anima_merger.viewmodel.preview_result import (
    check_headline,
    check_text,
    queued_text,
    start_headline,
    written_image,
)
from anima_merger.viewmodel.preview_validation import validate_form

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

MEMORY_KEY = "preview/image-form"
GRID_KEY = "preview/grid-form"
MODE_KEY = "preview/mode"
CHECK, START = "check", "start"
_STARTS = (START, GRID_START)  # the kinds that make files: progress, Cancel, readiness after
_GRID_KINDS = (GRID_CHECK, GRID_START)
_CHECK_TIP = N_("See what would be used and the memory it needs. Nothing is started.")
_START_TIP = N_("Make the image. It runs in the background: the progress is shown below.")
_GRID_CHECK_TIP = N_(
    "See the axes, the number of images, the model loads and an estimate of the time. Nothing "
    "is started."
)
_GRID_START_TIP = N_("Make the grid. It runs in the background: the progress is shown below.")
_READING_TIP = N_("A file is being read. Wait a moment.")
_BUSY_TIP = N_("A job of this page is running. Wait until it ends.")
_RESUME_TIP = N_("Queue the same grid in the same folder: only the missing images are made.")
_AGAIN_TIP = N_("Make one more image with the same choices and a new seed.")
_AGAIN_OUT_TIP = N_(
    "The Image file of the form is taken by this image. Clear the Image file (Advanced) to make "
    "more images with new names, or choose another file."
)

type OpenUrl = Callable[[QUrl], object]
type Snapshot = tuple[str, PreviewForm, GridForm, int | None, tuple[int | None, ...]]
type Submission = tuple[JobSpec, object]


@dataclass(frozen=True)
class _Submitted:
    target: Path  # the image file given to the command, absolute


class PreviewPage(QWidget):
    def __init__(
        self,
        context: "PageContext",
        parent: QWidget | None = None,
        *,
        read: Callable[[], Readiness] = read_readiness,
        open_url: OpenUrl = QDesktopServices.openUrl,
    ) -> None:
        super().__init__(parent)
        self._context = context
        self._read = read
        self._open_url = open_url
        self._job_id: int | None = None  # the image or the grid being made
        self._runtime_problem = ""  # why no image can be made now (runtime, models), or ""
        self.image_path: Path | None = None
        self.mode = IMAGE_MODE
        self.fields = PreviewFields(context)
        self.grid_fields = GridFields(context)
        self.tracker = JobTracker(context.worker, self)
        self._reader = BackgroundCall(self)
        self._build()
        self.grid_run = GridRun(self.grid_result)
        self.gate = FormGate(self._snapshot, self._compute, self.todo_label, self)
        self._restore()
        self.fields.changed.connect(self._on_fields_changed)
        self.grid_fields.changed.connect(self._on_fields_changed)
        self.mode_bar.mode_chosen.connect(self.set_mode)
        self.grid_result.resume_clicked.connect(self.resume_grid)
        self.gate.changed.connect(self._refresh)
        self.tracker.ended.connect(self._on_ended)
        self.tracker.busy_changed.connect(lambda _busy: self._refresh())
        self._reader.done.connect(self._on_readiness)
        context.worker.snapshots_changed.connect(self._on_snapshots)
        self._on_fields_changed()

    def _restore(self) -> None:
        store = self._context.store
        if store is not None:
            self.fields.set_form(form_from_text(store.value(MEMORY_KEY)))
            self.grid_fields.set_lora_count(len(self.fields.current_form().loras))
            self.grid_fields.set_grid(grid_from_text(store.value(GRID_KEY)))
        self._apply_mode(mode_from_text(None if store is None else store.value(MODE_KEY)))

    # -- building -----------------------------------------------------------------------------

    def _build(self) -> None:
        self.mode_bar = PreviewModeBar(self._context.language)
        self.ready_label = plain_label(wrap=True)
        self.runtime_button = QPushButton(t("Runtime and models..."))
        self.runtime_button.setEnabled(self._context.open_runtime is not None)
        self.runtime_button.clicked.connect(self.open_runtime)
        self.ready_box = QWidget()
        ready_row = QHBoxLayout(self.ready_box)
        ready_row.setContentsMargins(0, 0, 0, 0)
        ready_row.addWidget(self.ready_label, 1)
        ready_row.addWidget(self.runtime_button)
        self.ready_box.setVisible(False)
        self.todo_label = ProblemList(t("Before you can start:"))
        self.check_button = QPushButton(t("Check"))
        self.check_button.clicked.connect(lambda: self._submit(self._kinds()[0]))
        self.start_button = QPushButton(t("Start"))
        self.start_button.clicked.connect(lambda: self._submit(self._kinds()[1]))
        self.job_box = JobProgress()
        self.job_box.cancel_clicked.connect(self.cancel)
        self.result_label = plain_label(wrap=True, bold=True)
        self.details_view = QPlainTextEdit()
        self.details_view.setReadOnly(True)
        self.details_view.setAccessibleName(t("What the command printed"))
        self.details_view.setMaximumHeight(160)
        self.details_view.setVisible(False)
        self.command_view = CommandView()
        self.image_view = ImageView()
        self.image_view.setVisible(False)
        self.grid_result = GridResultBox(self._open, self._context.language)
        self._build_image_buttons()
        self._build_layout()

    def _build_image_buttons(self) -> None:
        self.open_image_button = QPushButton(t("Open the image"))
        self.open_image_button.clicked.connect(self.open_image)
        self.open_folder_button = QPushButton(t("Open the folder"))
        self.open_folder_button.clicked.connect(self.open_folder)
        self.again_button = QPushButton(t("Again with another seed"))
        self.again_button.setToolTip(t(_AGAIN_TIP))
        self.again_button.clicked.connect(self.again_with_new_seed)
        self.image_buttons = QWidget()
        row = QHBoxLayout(self.image_buttons)
        row.setContentsMargins(0, 0, 0, 0)
        for button in (self.open_image_button, self.open_folder_button, self.again_button):
            row.addWidget(button)
        row.addStretch(1)
        self.image_buttons.setVisible(False)

    def _build_layout(self) -> None:
        self.check_help = HelpButton("generate.check", self._context.language)
        self.grid_check_help = HelpButton("grid.check", self._context.language)
        buttons = QHBoxLayout()
        buttons.addWidget(self.check_help)
        buttons.addWidget(self.grid_check_help)
        buttons.addStretch(1)
        buttons.addWidget(self.check_button)
        buttons.addWidget(self.start_button)
        self.image_box = QWidget()
        image_column = QVBoxLayout(self.image_box)
        image_column.setContentsMargins(0, 0, 0, 0)
        image_column.addWidget(self.image_view)
        image_column.addWidget(self.image_buttons)
        body = QWidget()
        column = QVBoxLayout(body)
        column.addWidget(plain_label(t("Preview"), bold=True))
        column.addWidget(self.mode_bar)
        for widget in (self.ready_box, self.fields, self.grid_fields, self.todo_label):
            column.addWidget(widget)
        column.addLayout(buttons)
        for widget in (self.job_box, self.result_label, self.image_box, self.grid_result):
            column.addWidget(widget)
        column.addWidget(self.details_view)
        column.addWidget(self.command_view)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    # -- the mode -----------------------------------------------------------------------------

    def set_mode(self, mode: str) -> None:
        """Show the Image or the Grid mode; the base of the form stays as it is."""
        if mode == self.mode:
            return
        self._apply_mode(mode)
        if not self.tracker.is_busy():  # the words of the other mode are not about this one
            self._clear_result()
        store = self._context.store
        if store is not None:
            store.setValue(MODE_KEY, mode)
        self.gate.invalidate()
        self._refresh()

    def _apply_mode(self, mode: str) -> None:
        self.mode = mode
        grid = mode == GRID_MODE
        self.mode_bar.set_mode(mode)
        self.fields.show_image_file(not grid)
        self.grid_fields.setVisible(grid)
        self.image_box.setVisible(not grid)
        self._show_grid_result()
        self.check_help.setVisible(not grid)
        self.grid_check_help.setVisible(grid)
        check_tip = t(_GRID_CHECK_TIP) if grid else t(_CHECK_TIP)
        start_tip = t(_GRID_START_TIP) if grid else t(_START_TIP)
        self._run_buttons = (
            RunButton(self.check_button, check_tip),
            RunButton(self.start_button, start_tip),
        )

    def _show_grid_result(self) -> None:
        """The box of the last grid, in Grid mode, until another grid starts (a Check keeps it)."""
        self.grid_result.setVisible(self.mode == GRID_MODE and self.grid_result.folder is not None)

    def _kinds(self) -> tuple[str, str]:
        return (GRID_CHECK, GRID_START) if self.mode == GRID_MODE else (CHECK, START)

    # -- what can be made ---------------------------------------------------------------------

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt's name
        super().showEvent(event)
        self.refresh_readiness()

    def refresh_readiness(self) -> None:
        """Read again whether the runtime and the models are ready (off the window's thread)."""
        self._reader.start(self._read)

    def is_reading_readiness(self) -> bool:
        return self._reader.is_running()

    def _on_readiness(self, result: object) -> None:
        text = readiness_text(result) if isinstance(result, Readiness) else str(result)
        self._runtime_problem = text
        self._refresh()
        self.ready_label.setText(text)
        self.ready_label.setStyleSheet(ERROR_STYLE if text else "")
        self.ready_box.setVisible(bool(text))

    def open_runtime(self) -> None:
        if self._context.open_runtime is not None:
            self._context.open_runtime()

    # -- the form -----------------------------------------------------------------------------

    def _snapshot(self) -> Snapshot:
        return (
            self.mode,
            self.fields.current_form(),
            self.grid_fields.current_grid(),
            self.fields.checkpoint_count(),
            self.fields.lora_counts(),
        )

    @staticmethod
    def _compute(snapshot: object) -> tuple[FormProblem, ...]:
        mode, form, grid, checkpoint, loras = cast(Snapshot, snapshot)
        if mode == GRID_MODE:
            return validate_grid(form, grid, checkpoint, loras)
        return validate_form(form, checkpoint, loras)

    def is_checking_form(self) -> bool:
        return self.gate.is_checking()

    def _on_fields_changed(self) -> None:
        self.grid_fields.set_lora_count(len(self.fields.current_form().loras))
        self.gate.invalidate()
        self._remember()
        self._refresh()

    def _remember(self) -> None:
        store = self._context.store
        if store is not None:
            store.setValue(MEMORY_KEY, form_to_text(self.fields.current_form()))
            grid = grid_to_text(self.grid_fields.current_grid())
            if grid is not None:  # axes past the limits of what is kept: the last text stays
                store.setValue(GRID_KEY, grid)

    def _blocker(self) -> str | None:
        return t(_READING_TIP) if self.fields.is_reading() else self.gate.blocker()

    def _again_blocker(self) -> str | None:
        """Why Again is off: what keeps Start off, or a chosen Image file (it exists by now)."""
        blocker = self._blocker()
        if blocker is None and self.fields.current_form().out.strip():
            return t(_AGAIN_OUT_TIP)
        return blocker

    def _refresh(self) -> None:
        busy = self.tracker.is_busy()
        set_run_state(self._run_buttons, busy=busy, blocker=self._blocker())
        again_blocker = self._again_blocker()
        self.again_button.setEnabled(not busy and again_blocker is None)
        self.again_button.setToolTip(again_blocker or t(_AGAIN_TIP))
        resume_blocker = t(_BUSY_TIP) if busy else self._runtime_problem
        self.grid_result.resume_button.setEnabled(not resume_blocker)
        self.grid_result.resume_button.setToolTip(resume_blocker or t(_RESUME_TIP))

    def _clear_result(self) -> None:
        self.result_label.clear()
        self.result_label.setStyleSheet("")
        self.details_view.clear()
        self.details_view.setVisible(False)
        self.command_view.clear()

    def _fail(self, text: str) -> None:
        self.result_label.setText(text)
        self.result_label.setStyleSheet(ERROR_STYLE)

    # -- jobs ---------------------------------------------------------------------------------

    def _job(self, kind: str) -> Submission:
        """The job of `kind` and what it is submitted with; InvalidPreviewForm."""
        form = self.fields.current_form()
        if kind == GRID_CHECK:
            return self.grid_run.check_job(form, self.grid_fields.current_grid()), None
        if kind == GRID_START:
            return self.grid_run.start_job(form, self.grid_fields.current_grid())
        if kind == START:  # the page names the file, so that it knows where the image is
            form = replace(form, out=str(start_image(form)))
        target = preview_target(form)
        submitted = None if target is None else _Submitted(target)
        return generate_job(form, check=kind == CHECK), submitted

    def _submit(self, kind: str, job: Submission | None = None) -> None:
        self.result_label.setStyleSheet("")
        try:
            spec, submitted = self._job(kind) if job is None else job
            job_id = self.tracker.submit(kind, spec, submitted)
        except (InvalidPreviewForm, WorkerClosed) as problem:
            self._fail(str(problem))
            return
        self._job_id = job_id if kind in _STARTS else None
        if kind == START:
            self._show_image(None)  # the image before is not the result of this one
        if kind == GRID_START:
            self.grid_run.started(spec, cast(GridSubmitted, submitted))
        self.details_view.clear()
        self.details_view.setVisible(False)
        self.result_label.setText(self._queued_text(kind, submitted))
        self.command_view.show_command(spec.args)
        self._refresh()

    @staticmethod
    def _queued_text(kind: str, submitted: object) -> str:
        if kind in _GRID_KINDS:
            cells = submitted.cells if isinstance(submitted, GridSubmitted) else 0
            return grid_queued_text(check=kind == GRID_CHECK, cells=cells)
        return queued_text(check=kind == CHECK)

    def again_with_new_seed(self) -> None:
        """Another image with the same choices and a new random seed; nothing while Start
        could not run or a chosen Image file would be refused."""
        if self.tracker.is_busy() or self._again_blocker() is not None:
            return
        self.fields.new_seed()
        self._submit(START)

    def resume_grid(self) -> None:
        """The last grid again, with the same folder: only what is missing is made."""
        last = self.grid_run.last_job()
        if last is not None and self.grid_result.resume_button.isEnabled():
            self._submit(GRID_START, last)

    def cancel(self) -> None:
        if self._job_id is not None:
            self._context.worker.cancel(self._job_id)

    def _on_snapshots(self, snapshots: object) -> None:
        job = snapshot_of(snapshots, self._job_id)
        if job is not None:
            self.job_box.show_job(job)

    def _on_ended(self, end: JobEnd) -> None:
        self.result_label.setStyleSheet("")
        text = check_text(end.lines, end.job)
        if end.kind in _STARTS:
            self._job_id = None
            self.job_box.show_job(None)
            self.refresh_readiness()
        if end.kind in _GRID_KINDS:
            self.result_label.setText(self.grid_run.ended(end))
            self._show_grid_result()
        elif end.kind == CHECK:
            self.result_label.setText(check_headline(end.job))
        else:
            image = written_image(cast(_Submitted, end.context).target, end.job)
            self.result_label.setText(start_headline(end.job, image))
            self._show_image(image)
        self.details_view.setPlainText(text)
        self.details_view.setVisible(bool(text))
        self._refresh()

    def _show_image(self, image: Path | None) -> None:
        self.image_path = image
        self.image_view.show_image(image)
        self.image_view.setVisible(image is not None)
        self.image_buttons.setVisible(image is not None)

    def _open(self, url: QUrl) -> object:
        return self._open_url(url)

    def open_image(self) -> None:
        if self.image_path is not None:
            self._open_url(QUrl.fromLocalFile(str(self.image_path)))

    def open_folder(self) -> None:
        if self.image_path is not None:
            self._open_url(QUrl.fromLocalFile(str(self.image_path.parent)))
