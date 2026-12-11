"""The Preview page: one image (`generate`), a grid (`grid`), a block analysis (`blocks`) or an
exploration of merges (`explore`).

A thin page: the fields are in `preview_fields` (the base of every mode), `preview_grid_fields`,
`preview_blocks_fields` and `preview_explore_fields`, the checks and the words in
`viewmodel/preview_*`, the runs that end with a sheet in `preview_sheet_run` (described by
`preview_sheet_modes`), the life of the jobs in `job_tracker` and the form check (debounced, off
the window's thread) in `form_gate`. A row of buttons at the top chooses the mode
(`widgets/preview_mode_bar`); the base of the form stays when the mode changes. The page says
whether an image can be made at all (the runtime and the two models, read off the thread when the
page is shown) and offers the Runtime and models window. Check runs the command with `--check`;
Start queues the job and follows its progress with Cancel. An image ends with buttons to open it,
open its folder or make another one with a new seed; a grid, an analysis or an exploration ends
with its sheet, and Resume when it did not end; an exploration also offers to save the merge of
an image on the Merge page. The form, the options of each mode and the mode are remembered
between runs in the window's QSettings.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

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

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.form_gate import FormGate
from anima_merger.ui.job_tracker import JobEnd, JobTracker, RunButton, set_run_state
from anima_merger.ui.job_worker import WorkerClosed
from anima_merger.ui.preview_blocks_fields import BlocksFields
from anima_merger.ui.preview_explore_fields import ExploreFields
from anima_merger.ui.preview_fields import PreviewFields
from anima_merger.ui.preview_grid_fields import GridFields
from anima_merger.ui.preview_sheet_modes import (
    blocks_sheet_mode,
    explore_sheet_mode,
    grid_sheet_mode,
)
from anima_merger.ui.preview_sheet_result import SheetResultBox
from anima_merger.ui.preview_sheet_run import SheetRun, SheetSubmitted
from anima_merger.ui.widgets.command_view import CommandView
from anima_merger.ui.widgets.finding_list import FindingList
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.help_follow import follow_command
from anima_merger.ui.widgets.image_view import ImageView
from anima_merger.ui.widgets.images_folder import ImagesFolderBar
from anima_merger.ui.widgets.job_progress import JobProgress, snapshot_of
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.preview_mode_bar import PreviewModeBar
from anima_merger.ui.widgets.problem_list import ProblemList
from anima_merger.ui.widgets.run_status import RunStatus
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.finding_rows import rows_of_job
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.preview_blocks_form import BlocksForm
from anima_merger.viewmodel.preview_blocks_validation import validate_blocks
from anima_merger.viewmodel.preview_explore_form import ExploreForm
from anima_merger.viewmodel.preview_explore_validation import validate_explore
from anima_merger.viewmodel.preview_form import (
    InvalidPreviewForm,
    PreviewForm,
    generate_job,
    preview_target,
)
from anima_merger.viewmodel.preview_grid_form import GridForm
from anima_merger.viewmodel.preview_grid_memory import (
    BLOCKS_MODE,
    EXPLORE_MODE,
    GRID_MODE,
    IMAGE_MODE,
    blocks_from_text,
    blocks_to_text,
    explore_from_text,
    explore_to_text,
    grid_from_text,
    grid_to_text,
    mode_from_text,
)
from anima_merger.viewmodel.preview_grid_validation import validate_grid
from anima_merger.viewmodel.preview_handoff import LoraHandoff
from anima_merger.viewmodel.preview_memory import form_from_text, form_to_text
from anima_merger.viewmodel.preview_merge import TemporaryMerge
from anima_merger.viewmodel.preview_output import start_image
from anima_merger.viewmodel.preview_picture import (
    PictureRead,
    picture_folders,
    picture_form,
    picture_question,
    read_picture,
)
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
BLOCKS_KEY = "preview/blocks-form"
EXPLORE_KEY = "preview/explore-form"
MODE_KEY = "preview/mode"
CHECK, START = "check", "start"
_CHECK_TIPS: Final = {
    IMAGE_MODE: N_("See what would be used and the memory it needs. Nothing is started."),
    GRID_MODE: N_(
        "See the axes, the number of images, the model loads and an estimate of the time. "
        "Nothing is started."
    ),
    BLOCKS_MODE: N_(
        "See the groups of blocks, the number of images and an estimate of the time. Nothing is "
        "started."
    ),
    EXPLORE_MODE: N_(
        "See the merges, the explore seed, the number of images and an estimate of the time. "
        "Nothing is started."
    ),
}
_START_TIPS: Final = {
    IMAGE_MODE: N_("Make the image. It runs in the background: the progress is shown below."),
    GRID_MODE: N_("Make the grid. It runs in the background: the progress is shown below."),
    BLOCKS_MODE: N_("Make the analysis. It runs in the background: the progress is shown below."),
    EXPLORE_MODE: N_(
        "Make the merges and their images. It runs in the background: the progress is shown below."
    ),
}
_CHECK_HELP: Final = {IMAGE_MODE: "generate.check", GRID_MODE: "grid.check"}
_READING_TIP = N_("A file is being read. Wait a moment.")
_BUSY_TIP = N_("A job of this page is running. Wait until it ends.")
_RESUME_TIP = N_("Queue the same run in the same folder: only the missing images are made.")
_AGAIN_TIP = N_("Make one more image with the same choices and a new seed.")
_AGAIN_OUT_TIP = N_(
    "The Image file of the form is taken by this image. Clear the Image file (Advanced) to make "
    "more images with new names, or choose another file."
)

type OpenUrl = Callable[[QUrl], object]
type Snapshot = tuple[
    str, PreviewForm, GridForm, BlocksForm, ExploreForm, int | None, tuple[int | None, ...]
]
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
        self._job_id: int | None = None  # the image, grid or analysis being made
        self._runtime_problem = ""  # why no image can be made now (runtime, models), or ""
        self.image_path: Path | None = None
        self.mode = IMAGE_MODE
        self.fields = PreviewFields(context)
        self.grid_fields = GridFields(context)
        self.blocks_fields = BlocksFields(context)
        self.explore_fields = ExploreFields(context)
        self.tracker = JobTracker(context.worker, self)
        self._reader = BackgroundCall(self)
        self._picture_reader = BackgroundCall(self)
        self._picture_reader.done.connect(self._on_picture)
        self._confirm_picture: Callable[[str], bool] = lambda _text: False
        self._build()
        self.gate = FormGate(self._snapshot, self._compute, self.todo_label, self)
        self._restore()
        for fields in (self.fields, self.grid_fields, self.blocks_fields, self.explore_fields):
            fields.changed.connect(self._on_fields_changed)
        self.mode_bar.mode_chosen.connect(self.set_mode)
        for run in self.runs.values():
            run.box.resume_clicked.connect(lambda run=run: self.resume(run))
        self.explore_result.save_requested.connect(self.save_merge)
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
            self._follow_loras()
            self.grid_fields.set_grid(grid_from_text(store.value(GRID_KEY)))
            self.blocks_fields.set_blocks(blocks_from_text(store.value(BLOCKS_KEY)))
            self.explore_fields.set_explore(explore_from_text(store.value(EXPLORE_KEY)))
        self._apply_mode(mode_from_text(None if store is None else store.value(MODE_KEY)))
        self.fields.lora_list.changed.connect(self._follow_mode)  # a new row has its own "?"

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
        self.images_bar = ImagesFolderBar(
            self._context.language, self._open, self._context.change_images_folder
        )
        self.todo_label = ProblemList(t("Before you can start:"))
        self.run_status = RunStatus()
        self.check_button = QPushButton(t("Check"))
        self.check_button.clicked.connect(lambda: self._submit(self._kinds()[0]))
        self.start_button = QPushButton(t("Start"))
        self.start_button.clicked.connect(lambda: self._submit(self._kinds()[1]))
        self.job_box = JobProgress()
        self.job_box.cancel_clicked.connect(self.cancel)
        self.result_label = plain_label(wrap=True, bold=True)
        self.finding_list = FindingList(self._context.language)
        self.details_view = QPlainTextEdit()
        self.details_view.setReadOnly(True)
        self.details_view.setAccessibleName(t("What the command printed"))
        self.details_view.setMaximumHeight(160)
        self.details_view.setVisible(False)
        self.command_view = CommandView()
        self.image_view = ImageView()
        self.image_view.setVisible(False)
        self._build_runs()
        self._build_image_buttons()
        self._build_layout()

    def _build_runs(self) -> None:
        language = self._context.language
        self.grid_result = SheetResultBox(self._open, language, GRID_MODE)
        self.blocks_result = SheetResultBox(self._open, language, BLOCKS_MODE)
        self.explore_result = SheetResultBox(self._open, language, EXPLORE_MODE)
        self.runs = {
            GRID_MODE: SheetRun(grid_sheet_mode(self.grid_fields), self.grid_result),
            BLOCKS_MODE: SheetRun(blocks_sheet_mode(self.blocks_fields), self.blocks_result),
            EXPLORE_MODE: SheetRun(explore_sheet_mode(self.explore_fields), self.explore_result),
        }
        self._run_of_kind = {
            kind: run
            for run in self.runs.values()
            for kind in (run.mode.check_kind, run.mode.start_kind)
        }
        self._starts = (START, *(run.mode.start_kind for run in self.runs.values()))
        self.mode_fields: dict[str, QWidget] = {
            GRID_MODE: self.grid_fields,
            BLOCKS_MODE: self.blocks_fields,
            EXPLORE_MODE: self.explore_fields,
        }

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
        language = self._context.language
        self.check_helps = {
            mode: HelpButton(_CHECK_HELP.get(mode, f"{mode}.check"), language)
            for mode in (IMAGE_MODE, *self.runs)
        }
        buttons = QHBoxLayout()
        for help_button in self.check_helps.values():
            buttons.addWidget(help_button)
        buttons.addStretch(1)
        buttons.addWidget(self.run_status)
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
        for widget in (self.ready_box, self.fields, *self.mode_fields.values(), self.todo_label):
            column.addWidget(widget)
        column.addWidget(self.images_bar)
        column.addLayout(buttons)
        for widget in (self.job_box, self.result_label, self.finding_list, self.image_box):
            column.addWidget(widget)
        for run in self.runs.values():
            column.addWidget(run.box)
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
        """Show another mode; the base of the form stays as it is."""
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
        self.mode_bar.set_mode(mode)
        self.fields.show_image_file(mode == IMAGE_MODE)
        self.fields.show_checkpoint(mode != EXPLORE_MODE)  # Explore merges its own checkpoints
        for key, widget in self.mode_fields.items():
            widget.setVisible(key == mode)
        self.image_box.setVisible(mode == IMAGE_MODE)
        self._show_sheet_results()
        for key, help_button in self.check_helps.items():
            help_button.setVisible(key == mode)
        self._follow_mode()
        self._run_buttons = (
            RunButton(self.check_button, t(_CHECK_TIPS[mode])),
            RunButton(self.start_button, t(_START_TIPS[mode])),
        )

    def _follow_mode(self) -> None:
        """The "?" of the shared form open the cards of the command of the mode."""
        follow_command(self.fields, "generate" if self.mode == IMAGE_MODE else self.mode)

    def _show_sheet_results(self) -> None:
        """The box of the last run of the mode shown, until another run starts."""
        for key, run in self.runs.items():
            run.box.setVisible(self.mode == key and run.box.folder is not None)

    def _kinds(self) -> tuple[str, str]:
        run = self.runs.get(self.mode)
        return (CHECK, START) if run is None else (run.mode.check_kind, run.mode.start_kind)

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
            self.blocks_fields.current_blocks(),
            self.explore_fields.current_explore(),
            self.fields.checkpoint_count(),
            self.fields.lora_counts(),
        )

    @staticmethod
    def _compute(snapshot: object) -> tuple[FormProblem, ...]:
        mode, form, grid, blocks, explore, checkpoint, loras = cast(Snapshot, snapshot)
        if mode == GRID_MODE:
            return validate_grid(form, grid, checkpoint, loras)
        if mode == BLOCKS_MODE:
            return validate_blocks(form, blocks, checkpoint, loras)
        if mode == EXPLORE_MODE:
            return validate_explore(form, explore, loras)
        return validate_form(form, checkpoint, loras)

    def is_checking_form(self) -> bool:
        return self.gate.is_checking()

    def receive_merge(self, merge: TemporaryMerge) -> None:
        """Make the images from a temporary merge of the Merge page. The Blocks and Explore
        modes do not take one, so the page goes to the Image mode from them."""
        self.fields.set_merge(merge)
        if self.mode in (BLOCKS_MODE, EXPLORE_MODE):
            self.set_mode(IMAGE_MODE)

    def receive_loras(self, sent: LoraHandoff) -> None:
        """Show the two LoRAs of another page in the Image mode; every other choice stays."""
        self.fields.receive_loras(sent)
        self.set_mode(IMAGE_MODE)

    def receive_picture(self, path: Path, confirm: Callable[[str], bool]) -> str:
        """Fill the Image mode with the settings of the picture at `path`: it is read, and its
        models looked for, off the window's thread; `confirm` is asked before words the user
        wrote or LoRAs of the list are lost. Only the latest picture counts. Returns why nothing
        starts ("" when the reading started): a preview running keeps its form."""
        if self.tracker.is_busy():
            return t(
                "A preview is running on the Preview page: wait for it to end, or stop it, then "
                "use the picture again."
            )
        form = self.fields.current_form()
        folders = picture_folders(form)
        settings_path = self._context.settings_path
        self._confirm_picture = confirm
        self._picture_reader.start(lambda: read_picture(path, settings_path, folders))
        return ""

    def is_reading_picture(self) -> bool:
        return self._picture_reader.is_running()

    def _on_picture(self, result: object) -> None:
        if self.tracker.is_busy():  # a preview started meanwhile: its form and result stay
            self.fields.say_picture(
                t(
                    "A preview started while the picture was read, so its settings were not "
                    "used: use the picture again when the preview ends."
                )
            )
            return
        if not isinstance(result, PictureRead):
            self._fail(
                t("The picture could not be used: {reason}", reason=_picture_problem(result))
            )
            return
        made = picture_form(self.fields.current_form(), result.found)
        question = picture_question(made)
        if question is not None and not self._confirm_picture(question):
            self._fail(t("Nothing was changed: the Preview page keeps its prompt and LoRAs."))
            return
        self._clear_result()
        self.fields.receive_picture(
            made.form, " ".join(p for p in (made.note, result.problem) if p)
        )
        self.set_mode(IMAGE_MODE)

    def _follow_loras(self) -> None:
        form = self.fields.current_form()
        loras = form.loras
        self.grid_fields.set_merge(form.merge)
        self.grid_fields.set_lora_count(len(loras))
        self.blocks_fields.set_loras(loras)

    def _on_fields_changed(self) -> None:
        self._follow_loras()
        self.gate.invalidate()
        self._remember()
        self._refresh()

    def _remember(self) -> None:
        store = self._context.store
        if store is None:
            return
        store.setValue(MEMORY_KEY, form_to_text(self.fields.current_form()))
        texts = (
            (GRID_KEY, grid_to_text(self.grid_fields.current_grid())),
            (BLOCKS_KEY, blocks_to_text(self.blocks_fields.current_blocks())),
            (EXPLORE_KEY, explore_to_text(self.explore_fields.stored_explore())),
        )
        for key, text in texts:
            if text is not None:  # past the limits of what is kept: the last text stays
                store.setValue(key, text)

    def _blocker(self) -> str | None:
        return t(_READING_TIP) if self.fields.is_reading() else self.gate.blocker()

    def _again_blocker(self) -> str | None:
        """Why Again is off: what keeps Start off, or a chosen Image file (it exists by now)."""
        blocker = self._blocker()
        if blocker is None and self.fields.current_form().out.strip():
            return t(_AGAIN_OUT_TIP)
        return blocker

    def _refresh(self) -> None:
        chosen = self.fields.current_form().out if self.mode == IMAGE_MODE else ""
        self.images_bar.set_out(chosen)
        busy, blocker = self.tracker.is_busy(), self._blocker()
        set_run_state(self._run_buttons, busy=busy, blocker=blocker)
        self.run_status.show_state(
            busy=busy, blocker=blocker, problem_count=self.gate.problems_behind(blocker)
        )
        again_blocker = self._again_blocker()
        self.again_button.setEnabled(not busy and again_blocker is None)
        self.again_button.setToolTip(again_blocker or t(_AGAIN_TIP))
        resume_blocker = t(_BUSY_TIP) if busy else self._runtime_problem
        for run in self.runs.values():
            run.box.resume_button.setEnabled(not resume_blocker)
            run.box.resume_button.setToolTip(resume_blocker or t(_RESUME_TIP))

    def _clear_result(self) -> None:
        self.result_label.clear()
        self.result_label.setStyleSheet("")
        self.details_view.clear()
        self.details_view.setVisible(False)
        self.finding_list.clear()
        self.command_view.clear()

    def _fail(self, text: str) -> None:
        self.result_label.setText(text)
        self.result_label.setStyleSheet(ERROR_STYLE)

    # -- jobs ---------------------------------------------------------------------------------

    def _job(self, kind: str) -> Submission:
        """The job of `kind` and what it is submitted with; InvalidPreviewForm."""
        form = self.fields.current_form()
        run = self._run_of_kind.get(kind)
        if run is not None:
            if kind == run.mode.check_kind:
                return run.check_job(form), None
            return run.start_job(form)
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
        self._job_id = job_id if kind in self._starts else None
        run = self._run_of_kind.get(kind)
        if kind == START:
            self._show_image(None)  # the image before is not the result of this one
        if run is not None and kind == run.mode.start_kind:
            run.started(spec, cast(SheetSubmitted, submitted))
        self.details_view.clear()
        self.details_view.setVisible(False)
        self.finding_list.clear()
        if run is None:
            self.result_label.setText(queued_text(check=kind == CHECK))
        else:
            self.result_label.setText(run.queued_text(kind, submitted))
        self.command_view.show_command(spec.args)
        self._refresh()

    def again_with_new_seed(self) -> None:
        """Another image with the same choices and a new random seed; nothing while Start
        could not run or a chosen Image file would be refused."""
        if self.tracker.is_busy() or self._again_blocker() is not None:
            return
        self.fields.new_seed()
        self._submit(START)

    def resume(self, run: SheetRun) -> None:
        """The last run of a mode again, with the same folder: only what is missing is made."""
        last = run.last_job()
        if last is not None and run.box.resume_button.isEnabled():
            self._submit(run.mode.start_kind, last)

    def save_merge(self, weight_seed: int) -> None:
        """Show the Merge page with the merge of the image of `weight_seed`, from the options
        the exploration was started with (not those of the form now)."""
        last = self.runs[EXPLORE_MODE].last_job()
        options = None if last is None else last[1].options
        if not isinstance(options, ExploreForm):
            return
        self.explore_result.show_save_message(self._context.use_in_merge(options, weight_seed))

    def resume_grid(self) -> None:
        self.resume(self.runs[GRID_MODE])

    def cancel(self) -> None:
        if self._job_id is not None:
            self._context.worker.cancel(self._job_id)

    def _on_snapshots(self, snapshots: object) -> None:
        job = snapshot_of(snapshots, self._job_id)
        if job is not None:
            self.job_box.show_job(job)

    def _on_ended(self, end: JobEnd) -> None:
        self.result_label.setStyleSheet("")
        self.finding_list.set_rows(rows_of_job(end.job))
        text = check_text(end.lines, end.job)
        if end.kind in self._starts:
            self._job_id = None
            self.job_box.show_job(None)
            self.refresh_readiness()
            self.images_bar.refresh()  # the first image makes the folder
        run = self._run_of_kind.get(end.kind)
        if run is not None:
            self.result_label.setText(run.ended(end))
            self._show_sheet_results()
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


def _picture_problem(result: object) -> str:
    """Why a picture could not be read, in words for the user (a failure the app did not expect
    is named by its kind only)."""
    if isinstance(result, AnimaMergerError):
        return str(result)
    return t(
        "the file could not be read and may be damaged or made by a program this app does not "
        "know ({kind}). Choose another picture.",
        kind=type(result).__name__,
    )
