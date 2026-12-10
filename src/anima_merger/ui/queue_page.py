"""The Queue page: the jobs with their state and progress, the log of the selected one, and the
buttons Cancel, Remove finished and Copy command.

It only shows what the `JobWorker` reports and asks the worker to cancel or remove: the state
of the jobs lives in the worker's queue. Until the operation pages exist, jobs are added only by
tests.
"""

from collections import deque
from collections.abc import Callable, Iterable
from typing import cast

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QHeaderView,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from anima_merger.i18n import N_, current_language, t
from anima_merger.jobs.display import (
    PERMILLE,
    detail_text,
    progress_permille,
    progress_text,
    status_text,
)
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.jobs.selection import job_to_select
from anima_merger.jobs.spec import copyable_command
from anima_merger.ui.job_worker import JobWorker
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.log_view import MAX_LOG_LINES, LogView

__all__ = ["MAX_LOG_LINES", "QueuePage"]

_COLUMNS = (N_("#"), N_("Job"), N_("Status"), N_("Progress"), N_("Details"))
_ID, _LABEL, _STATUS, _PROGRESS, _DETAILS = range(5)

_CANCEL_TIP = N_(
    "Stop this job. A running job stops in a moment and leaves no half-written file; a waiting "
    "job is simply taken off the queue."
)
_CANCEL_OFF_TIP = N_("Select a job that is waiting or running to cancel it.")
_REMOVE_TIP = N_("Take the jobs that are finished, failed or cancelled off the list.")
_REMOVE_OFF_TIP = N_("No job has ended yet, so there is nothing to remove.")
_COPY_TIP = N_("Copy the same command for a terminal, to run this job by hand.")
_COPY_NONE_TIP = N_("Select a job to copy its command.")
_COPY_UNSAFE_TIP = N_(
    "The command cannot be copied safely: it has characters a terminal could misread, or this "
    "system has no shell to write it for."
)
_BAR_FORMAT = "%p%"
_EMPTY_TEXT = N_("No jobs yet. The jobs you start from the operation pages appear here.")


class QueuePage(QWidget):
    def __init__(
        self,
        worker: JobWorker,
        language: Callable[[], str] = current_language,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._worker = worker
        self._language = language
        self._snapshots: tuple[JobSnapshot, ...] = ()
        self._logs: dict[int, deque[str]] = {}
        self._updating = False
        self._build()
        worker.snapshots_changed.connect(self._on_snapshots)
        worker.lines_added.connect(self._on_lines)
        self._on_snapshots(worker.queue.snapshots())

    def selected_job(self) -> JobSnapshot | None:
        job_id = self._selected_id()
        return next((job for job in self._snapshots if job.job_id == job_id), None)

    def job_log(self, job_id: int) -> tuple[str, ...]:
        """The lines kept for a job (at most `MAX_LOG_LINES`, the newest)."""
        return tuple(self._logs.get(job_id, ()))

    def _cell(self, row: int, column: int) -> QTableWidgetItem:
        return cast(QTableWidgetItem, self.table.item(row, column))  # every cell has an item

    def _selected_id(self) -> int | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        job_id = self._cell(rows[0].row(), _ID).data(Qt.ItemDataRole.UserRole)
        return job_id if isinstance(job_id, int) else None

    def _build(self) -> None:
        self.empty_label = plain_label(t(_EMPTY_TEXT))
        self.table = QTableWidget(0, len(_COLUMNS))
        self.table.setHorizontalHeaderLabels([t(_COLUMNS[index]) for index in range(len(_COLUMNS))])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(_LABEL, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(_DETAILS, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_selection)
        self.detail_label = plain_label("", wrap=True)
        self.log_view = LogView(t("Log of the selected job"))
        self.cancel_button = QPushButton(t("Cancel"))
        self.remove_button = QPushButton(t("Remove finished"))
        self.copy_button = QPushButton(t("Copy command"))
        self.cancel_button.clicked.connect(self._cancel_selected)
        self.remove_button.clicked.connect(self._worker.remove_finished)
        self.copy_button.clicked.connect(self._copy_command)
        buttons = QHBoxLayout()
        for button in (self.cancel_button, self.remove_button, self.copy_button):
            buttons.addWidget(button)
        buttons.addWidget(HelpButton("app.limit.queue", self._language))
        buttons.addStretch(1)
        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.addWidget(self.table, 1)
        top_layout.addWidget(self.empty_label)
        top_layout.addWidget(self.detail_label)
        top_layout.addLayout(buttons)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(top)
        splitter.addWidget(self.log_view)
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

    def _on_snapshots(self, snapshots: tuple[JobSnapshot, ...]) -> None:
        before = self._selected_id()
        self._snapshots = snapshots
        self._updating = True
        try:
            known = {job_id for job_id in self._row_ids() if isinstance(job_id, int)}
            if self._row_ids() != [job.job_id for job in snapshots]:
                self._rebuild(snapshots)
                self._select(job_to_select(before, known, snapshots))
            for row, job in enumerate(snapshots):
                self._update_row(row, job)
        finally:
            self._updating = False
        self._forget_removed_logs(snapshots)
        self.empty_label.setVisible(not snapshots)
        if self._selected_id() != before:
            self._show_log()
        self._refresh_controls()

    def _row_ids(self) -> list[object]:
        return [
            self._cell(row, _ID).data(Qt.ItemDataRole.UserRole)
            for row in range(self.table.rowCount())
        ]

    def _rebuild(self, snapshots: tuple[JobSnapshot, ...]) -> None:
        self.table.clearSelection()
        self.table.setRowCount(len(snapshots))
        for row, job in enumerate(snapshots):
            for column in (_ID, _LABEL, _STATUS, _DETAILS):
                self.table.setItem(row, column, QTableWidgetItem())
            self._cell(row, _ID).setData(Qt.ItemDataRole.UserRole, job.job_id)
            bar = QProgressBar()
            bar.setRange(0, PERMILLE)
            bar.setAccessibleName(t("Progress of job {job_id}", job_id=job.job_id))
            self.table.setCellWidget(row, _PROGRESS, bar)

    def _select(self, job_id: int | None) -> None:
        if job_id is not None and job_id in self._row_ids():
            self.table.selectRow(self._row_ids().index(job_id))

    def _update_row(self, row: int, job: JobSnapshot) -> None:
        self._cell(row, _ID).setText(str(job.job_id))
        self._cell(row, _LABEL).setText(job.label)
        self._cell(row, _STATUS).setText(status_text(job))
        self._cell(row, _DETAILS).setText(progress_text(job.progress))
        bar = cast(QProgressBar, self.table.cellWidget(row, _PROGRESS))  # _rebuild sets it
        if job.progress is None and job.status is JobStatus.RUNNING:
            bar.setRange(0, 0)  # busy: the child has not reported anything yet
            bar.setFormat("")
            return
        bar.setRange(0, PERMILLE)
        bar.setFormat(_BAR_FORMAT)  # only the percentage: the words are in the Details column
        bar.setValue(
            PERMILLE if job.status is JobStatus.FINISHED else progress_permille(job.progress)
        )

    def _on_lines(self, job_id: int, lines: object) -> None:
        if all(job.job_id != job_id for job in self._snapshots):
            return  # a job that is not (or no longer) in the list: nothing to keep
        new = tuple(cast(Iterable[str], lines))
        log = self._logs.setdefault(job_id, deque(maxlen=MAX_LOG_LINES))
        log.extend(new)
        selected = self.selected_job()
        if selected is not None and selected.job_id == job_id:
            self.log_view.append_lines(new)

    def _forget_removed_logs(self, snapshots: tuple[JobSnapshot, ...]) -> None:
        alive = {job.job_id for job in snapshots}
        for job_id in [job_id for job_id in self._logs if job_id not in alive]:
            del self._logs[job_id]

    def _on_selection(self) -> None:
        if self._updating:
            return
        self._show_log()
        self._refresh_controls()

    def _show_log(self) -> None:
        selected = self.selected_job()
        if selected is None:
            self.log_view.clear()
        else:
            self.log_view.set_lines(self._logs.get(selected.job_id, ()))

    def _refresh_controls(self) -> None:
        selected = self.selected_job()
        self.detail_label.setText("" if selected is None else detail_text(selected))
        can_cancel = selected is not None and not selected.ended and not selected.cancel_requested
        self.cancel_button.setEnabled(can_cancel)
        self.cancel_button.setToolTip(t(_CANCEL_TIP) if can_cancel else t(_CANCEL_OFF_TIP))
        any_ended = any(job.ended for job in self._snapshots)
        self.remove_button.setEnabled(any_ended)
        self.remove_button.setToolTip(t(_REMOVE_TIP) if any_ended else t(_REMOVE_OFF_TIP))
        command = None if selected is None else copyable_command(selected.args)
        self.copy_button.setEnabled(command is not None)
        if selected is None:
            self.copy_button.setToolTip(t(_COPY_NONE_TIP))
        else:
            self.copy_button.setToolTip(
                t(_COPY_TIP) if command is not None else t(_COPY_UNSAFE_TIP)
            )

    def _cancel_selected(self) -> None:
        selected = self.selected_job()
        if selected is not None:
            self._worker.cancel(selected.job_id)

    def _copy_command(self) -> None:
        selected = self.selected_job()
        command = None if selected is None else copyable_command(selected.args)
        if command is not None:
            QApplication.clipboard().setText(command)
