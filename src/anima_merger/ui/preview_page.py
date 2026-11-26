"""The Preview page, Image mode: one image with a checkpoint, LoRAs and a prompt (`generate`).

A thin page: the fields are in `preview_fields`, the checks and the words in
`viewmodel/preview_*`, the life of the jobs in `job_tracker` and the form check (debounced, off
the window's thread) in `form_gate`. At the top the page says whether an image can be made at all
(the runtime and the two models, read off the thread when the page is shown) and offers the
Runtime and models window. Check runs `generate --check`; Start queues the image, follows its
progress with Cancel, and when it ends shows the image with buttons to open it, open its folder
or make another one with a new seed. The form is remembered between runs in the window's
QSettings (`viewmodel/preview_memory`).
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
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.form_gate import FormGate
from anima_merger.ui.job_tracker import JobEnd, JobTracker, RunButton, set_run_state
from anima_merger.ui.job_worker import WorkerClosed
from anima_merger.ui.preview_fields import PreviewFields
from anima_merger.ui.widgets.command_view import CommandView
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.image_view import ImageView
from anima_merger.ui.widgets.job_progress import JobProgress, snapshot_of
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.problem_list import ProblemList
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.preview_form import (
    InvalidPreviewForm,
    PreviewForm,
    generate_job,
    preview_target,
)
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
CHECK, START = "check", "start"
_CHECK_TIP = N_("See what would be used and the memory it needs. Nothing is started.")
_START_TIP = N_("Make the image. It runs in the background: the progress is shown below.")
_READING_TIP = N_("A file is being read. Wait a moment.")
_AGAIN_TIP = N_("Make one more image with the same choices and a new seed.")
_AGAIN_OUT_TIP = N_(
    "The Image file of the form is taken by this image. Clear the Image file (Advanced) to make "
    "more images with new names, or choose another file."
)

type OpenUrl = Callable[[QUrl], object]
type Snapshot = tuple[PreviewForm, int | None, tuple[int | None, ...]]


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
        self._job_id: int | None = None  # the image being made
        self.image_path: Path | None = None
        self.fields = PreviewFields(context)
        self.tracker = JobTracker(context.worker, self)
        self._reader = BackgroundCall(self)
        self._build()
        self.gate = FormGate(self._snapshot, self._compute, self.todo_label, self)
        if context.store is not None:
            self.fields.set_form(form_from_text(context.store.value(MEMORY_KEY)))
        self.fields.changed.connect(self._on_fields_changed)
        self.gate.changed.connect(self._refresh)
        self.tracker.ended.connect(self._on_ended)
        self.tracker.busy_changed.connect(lambda _busy: self._refresh())
        self._reader.done.connect(self._on_readiness)
        context.worker.snapshots_changed.connect(self._on_snapshots)
        self._on_fields_changed()

    # -- building -----------------------------------------------------------------------------

    def _build(self) -> None:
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
        self.check_button.clicked.connect(lambda: self._submit(CHECK))
        self.start_button = QPushButton(t("Start"))
        self.start_button.clicked.connect(lambda: self._submit(START))
        self._run_buttons = (
            RunButton(self.check_button, t(_CHECK_TIP)),
            RunButton(self.start_button, t(_START_TIP)),
        )
        buttons = QHBoxLayout()
        buttons.addWidget(HelpButton("generate.check", self._context.language))
        buttons.addStretch(1)
        buttons.addWidget(self.check_button)
        buttons.addWidget(self.start_button)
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
        self._build_image_buttons()
        self._build_layout(buttons)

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

    def _build_layout(self, buttons: QHBoxLayout) -> None:
        body = QWidget()
        column = QVBoxLayout(body)
        column.addWidget(plain_label(t("Preview"), bold=True))
        column.addWidget(self.ready_box)
        column.addWidget(self.fields)
        column.addWidget(self.todo_label)
        column.addLayout(buttons)
        column.addWidget(self.job_box)
        column.addWidget(self.result_label)
        column.addWidget(self.image_view)
        column.addWidget(self.image_buttons)
        column.addWidget(self.details_view)
        column.addWidget(self.command_view)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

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
        self.ready_label.setText(text)
        self.ready_label.setStyleSheet(ERROR_STYLE if text else "")
        self.ready_box.setVisible(bool(text))

    def open_runtime(self) -> None:
        if self._context.open_runtime is not None:
            self._context.open_runtime()

    # -- the form -----------------------------------------------------------------------------

    def _snapshot(self) -> Snapshot:
        return (
            self.fields.current_form(),
            self.fields.checkpoint_count(),
            self.fields.lora_counts(),
        )

    @staticmethod
    def _compute(snapshot: object) -> tuple[FormProblem, ...]:
        form, checkpoint, loras = cast(Snapshot, snapshot)
        return validate_form(form, checkpoint, loras)

    def is_checking_form(self) -> bool:
        return self.gate.is_checking()

    def _on_fields_changed(self) -> None:
        self.gate.invalidate()
        self._remember()
        self._refresh()

    def _remember(self) -> None:
        store = self._context.store
        if store is not None:
            store.setValue(MEMORY_KEY, form_to_text(self.fields.current_form()))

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

    def _fail(self, text: str) -> None:
        self.result_label.setText(text)
        self.result_label.setStyleSheet(ERROR_STYLE)

    # -- jobs ---------------------------------------------------------------------------------

    def _submit(self, kind: str) -> None:
        self.result_label.setStyleSheet("")
        form = self.fields.current_form()
        try:
            if kind == START:  # the page names the file, so that it knows where the image is
                form = replace(form, out=str(start_image(form)))
            spec = generate_job(form, check=kind == CHECK)
            target = preview_target(form)
            job_id = self.tracker.submit(kind, spec, None if target is None else _Submitted(target))
        except (InvalidPreviewForm, WorkerClosed) as problem:
            self._fail(str(problem))
            return
        self._job_id = None if kind == CHECK else job_id
        if kind == START:
            self._show_image(None)  # the image before is not the result of this one
        self.details_view.clear()
        self.details_view.setVisible(False)
        self.result_label.setText(queued_text(check=kind == CHECK))
        self.command_view.show_command(spec.args)
        self._refresh()

    def again_with_new_seed(self) -> None:
        """Another image with the same choices and a new random seed; nothing while Start
        could not run or a chosen Image file would be refused."""
        if self.tracker.is_busy() or self._again_blocker() is not None:
            return
        self.fields.new_seed()
        self._submit(START)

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
        if end.kind == CHECK:
            self.result_label.setText(check_headline(end.job))
        else:
            self._job_id = None
            self.job_box.show_job(None)
            target = cast(_Submitted, end.context).target
            image = written_image(target, end.job)
            self.result_label.setText(start_headline(end.job, image))
            self._show_image(image)
            self.refresh_readiness()
        self.details_view.setPlainText(text)
        self.details_view.setVisible(bool(text))
        self._refresh()

    def _show_image(self, image: Path | None) -> None:
        self.image_path = image
        self.image_view.show_image(image)
        self.image_view.setVisible(image is not None)
        self.image_buttons.setVisible(image is not None)

    def open_image(self) -> None:
        if self.image_path is not None:
            self._open_url(QUrl.fromLocalFile(str(self.image_path)))

    def open_folder(self) -> None:
        if self.image_path is not None:
            self._open_url(QUrl.fromLocalFile(str(self.image_path.parent)))
