"""The Runtime and models window: the state of the runtime and the two models of the previews.

What the window shows is read off its thread (`runtime_state.read_runtime`, a second or two:
`nvidia-smi` and the search for model files). It does not install anything (decision of the
user, 2026-11-20): when a step is missing it says what to run. For the text encoder and the VAE
it does what Anima LoRA Studio does in its settings: Choose file (or Use this on a file found on
the disk) refuses at once a file of the wrong kind or size, then runs `models link` in the Queue,
which checks the SHA-256 and links the file where it is; Verify runs `models verify`; Download
asks first, then runs `models download`; Unlink only edits the settings. One job at a time, with
its progress and Cancel here; after it the window reads everything again and says
`models_changed`, so the Settings page refreshes its table.

The window is not modal and stays alive while hidden: a job that runs keeps its place when the
window is closed and opened again.
"""

import os
import sys
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from anima_merger.i18n import N_, t
from anima_merger.jobs.display import PERMILLE, progress_permille, progress_text
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.jobs.spec import JobSpec
from anima_merger.runtime.model_catalog import CATALOG, CatalogModel
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.job_worker import JobWorker, WorkerClosed
from anima_merger.ui.runtime_model_box import ModelBox
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.runtime_models import (
    DOWNLOAD,
    LINK,
    VERIFY,
    choice_problem,
    download_job,
    download_question,
    job_end_text,
    link_job,
    unlink_model,
    verify_job,
)
from anima_merger.viewmodel.runtime_state import (
    SETUP_COMMAND,
    RuntimeReport,
    hardware_lines,
    install_lines,
    place_lines,
    read_runtime,
    setup_advice,
)

_FILE_FILTER = N_("Safetensors models (*.safetensors)")

type ChooseFile = Callable[[str], str]  # the title of the dialog -> the path chosen, "" if none
type Confirm = Callable[[str], bool]


class RuntimeDialog(QDialog):
    models_changed = Signal()

    def __init__(
        self,
        worker: JobWorker,
        settings_path: Path,
        language: Callable[[], str],
        *,
        read: Callable[[], RuntimeReport] | None = None,
        choose_file: ChooseFile | None = None,
        confirm: Confirm | None = None,
        catalog: tuple[CatalogModel, ...] = CATALOG,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("Runtime and models"))
        self._worker = worker
        self._settings_path = settings_path
        self._read = read or (
            lambda: read_runtime(
                settings_path, sys.platform, os.environ, Path.home(), catalog=catalog
            )
        )
        self._choose_file = choose_file or self._ask_file
        self._confirm = confirm or self._ask
        self.report: RuntimeReport | None = None
        self._job: tuple[int, str, CatalogModel | None] | None = None
        self._reader = BackgroundCall(self)
        self._reader.done.connect(self._on_read)
        self._build(language, catalog)
        worker.snapshots_changed.connect(self._on_snapshots)
        worker.outcome.connect(self._on_outcome)
        self.refresh()

    def _build(self, language: Callable[[], str], catalog: tuple[CatalogModel, ...]) -> None:
        self.runtime_label = plain_label(wrap=True)
        self.advice_label = plain_label(wrap=True)
        self.copy_button = QPushButton(t("Copy the command"))
        self.copy_button.setToolTip(
            t("Copy {command} to paste it into a terminal.", command=SETUP_COMMAND)
        )
        self.copy_button.clicked.connect(self.copy_command)
        runtime = QGroupBox(t("Runtime"))
        runtime_layout = QVBoxLayout(runtime)
        title_row = QHBoxLayout()
        title_row.addWidget(self.runtime_label, 1)
        title_row.addWidget(HelpButton("setup.limit.window", language))
        runtime_layout.addLayout(title_row)
        advice_row = QHBoxLayout()
        advice_row.addWidget(self.advice_label, 1)
        advice_row.addWidget(self.copy_button)
        runtime_layout.addLayout(advice_row)
        self.boxes = {model.key: ModelBox(model) for model in catalog}
        for box in self.boxes.values():
            box.choose_requested.connect(self.choose)
            box.use_requested.connect(self.use)
            box.unlink_requested.connect(self.unlink)
            box.download_requested.connect(self.download)
        self.verify_button = QPushButton(t("Verify"))
        self.verify_button.setToolTip(
            t("Read the linked files again and check their SHA-256 (it reads every file whole).")
        )
        self.verify_button.clicked.connect(self.verify)
        models_title = QHBoxLayout()
        models_title.addWidget(plain_label(t("Models for the previews"), bold=True), 1)
        models_title.addWidget(self.verify_button)
        models_title.addWidget(HelpButton("models.limit.hash-check", language))
        self.job_label = plain_label(wrap=True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, PERMILLE)
        self.progress_bar.setFormat("%p%")
        self.cancel_button = QPushButton(t("Cancel"))
        self.cancel_button.clicked.connect(self.cancel)
        progress_row = QHBoxLayout()
        progress_row.addWidget(self.progress_bar, 1)
        progress_row.addWidget(self.cancel_button)
        self.message_label = plain_label(wrap=True)
        self.refresh_button = QPushButton(t("Read again"))
        self.refresh_button.setToolTip(t("Look at the runtime and the model files again."))
        self.refresh_button.clicked.connect(self.refresh)
        close_button = QPushButton(t("Close"))
        close_button.clicked.connect(self.close)
        bottom = QHBoxLayout()
        bottom.addWidget(self.refresh_button)
        bottom.addStretch(1)
        bottom.addWidget(close_button)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.addWidget(runtime)
        layout.addLayout(models_title)
        for box in self.boxes.values():
            layout.addWidget(box)
        layout.addWidget(self.job_label)
        layout.addLayout(progress_row)
        layout.addWidget(self.message_label)
        layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        outer = QVBoxLayout(self)
        outer.addWidget(scroll, 1)
        outer.addLayout(bottom)
        self.resize(760, 680)
        self._show_job(None)

    # Reading

    def refresh(self) -> None:
        """Read the runtime and the models again, off the window's thread."""
        self.refresh_button.setEnabled(False)
        self.runtime_label.setText(t("Reading..."))
        self._reader.start(self._read)

    def refresh_after_save(self, _settings: object) -> None:
        """`settings_saved` of the Settings page: read again what the saved file changed."""
        self.refresh()

    def _on_read(self, result: object) -> None:
        self.refresh_button.setEnabled(True)
        if not isinstance(result, RuntimeReport):
            self.report = None
            self.runtime_label.setText(
                t("The runtime could not be read: {reason}", reason=str(result))
            )
            self.advice_label.clear()
            self.copy_button.setVisible(False)
            for box in self.boxes.values():
                box.show_entry(None)
            self._apply_busy()
            return
        self.report = result
        lines = (
            *place_lines(result),
            *hardware_lines(result),
            *install_lines(result),
            *result.warnings,
        )
        self.runtime_label.setText("\n".join(lines))
        advice = setup_advice(result)
        self.advice_label.setText(advice)
        self.copy_button.setVisible(bool(advice))
        for entry in result.models:
            shown = self.boxes.get(entry.model.key)
            if shown is not None:
                shown.show_entry(entry)
        self._apply_busy()

    # Actions

    def choose(self, model: CatalogModel) -> None:
        chosen = self._choose_file(t("Choose your {model} file", model=model.label))
        if chosen:
            self.use(model, Path(chosen))

    def use(self, model: CatalogModel, path: Path) -> None:
        """Refuse at once a file that cannot be `model`; else check and link it in the Queue."""
        problem = choice_problem(model, path)
        if problem is not None:
            self._say(t("The file was not linked: {reason}", reason=problem), error=True)
            return
        self._submit(LINK, model, link_job(model, path))

    def verify(self) -> None:
        self._submit(VERIFY, None, verify_job())

    def download(self, model: CatalogModel) -> None:
        folder = RuntimePaths(self.report.data_dir).models_dir if self.report else None
        if folder is None or not self._confirm(download_question(model, folder)):
            return
        self._submit(DOWNLOAD, model, download_job(model))

    def unlink(self, model: CatalogModel) -> None:
        self._say(unlink_model(self._settings_path, model))
        self.models_changed.emit()
        self.refresh()

    def cancel(self) -> None:
        if self._job is not None:
            self._worker.cancel(self._job[0])

    def copy_command(self) -> None:
        QGuiApplication.clipboard().setText(SETUP_COMMAND)
        self._say(t("Copied: {command}", command=SETUP_COMMAND))

    # Jobs

    def is_busy(self) -> bool:
        return self._job is not None

    def _submit(self, kind: str, model: CatalogModel | None, spec: JobSpec) -> None:
        if self._job is not None:
            return
        try:
            job = self._worker.submit(spec)
        except WorkerClosed as exc:
            self._say(str(exc), error=True)
            return
        self._job = (job.job_id, kind, model)
        self._say("")
        self._show_job(job)
        self._apply_busy()

    def _on_snapshots(self, snapshots: object) -> None:
        if self._job is None or not isinstance(snapshots, tuple):
            return
        for job in snapshots:
            if isinstance(job, JobSnapshot) and job.job_id == self._job[0] and not job.ended:
                self._show_job(job)

    def _on_outcome(self, job: JobSnapshot) -> None:
        if self._job is None or job.job_id != self._job[0]:
            return
        _, kind, model = self._job
        self._job = None
        self._show_job(None)
        self._say(job_end_text(kind, model, job), error=job.status is JobStatus.FAILED)
        self._apply_busy()
        self.models_changed.emit()
        self.refresh()

    def _show_job(self, job: JobSnapshot | None) -> None:
        running = job is not None
        for widget in (self.job_label, self.progress_bar, self.cancel_button):
            widget.setVisible(running)
        if job is None:
            return
        progress = progress_text(job.progress)
        self.job_label.setText(job.label if not progress else f"{job.label} - {progress}")
        self.progress_bar.setValue(progress_permille(job.progress))
        self.cancel_button.setEnabled(not job.cancel_requested)

    def _apply_busy(self) -> None:
        free = self._job is None
        for box in self.boxes.values():
            box.set_actions_enabled(free)
        linked = self.report is not None and any(
            entry.path is not None for entry in self.report.models
        )
        self.verify_button.setEnabled(free and linked)

    def _say(self, text: str, *, error: bool = False) -> None:
        self.message_label.setText(text)
        self.message_label.setStyleSheet(ERROR_STYLE if error else "")

    # Default questions (tests give their own)

    def _ask_file(self, title: str) -> str:
        chosen, _ = QFileDialog.getOpenFileName(self, title, str(Path.home()), t(_FILE_FILTER))
        return chosen

    def _ask(self, text: str) -> bool:
        return self._question_box(text).exec() == QMessageBox.StandardButton.Yes

    def _question_box(self, text: str) -> QMessageBox:
        """A Yes/No question shown as plain text: the folder in it is the user's own."""
        box = QMessageBox(self)
        box.setWindowTitle(t("Runtime and models"))
        box.setIcon(QMessageBox.Icon.Question)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(text)
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        return box
