"""The progress of one job of the queue, with its Cancel button, for a page or a window.

`show_job(snapshot)` shows the label of the job, what it is doing and its progress bar (in
thousandths: a byte count does not fit a 32-bit bar); `show_job(None)` hides everything once
the job has ended. `snapshot_of` picks the job out of the snapshots the worker sends. Cancel is
off once a cancel was asked; what it does is the owner's (`cancel_clicked`).
"""

from collections.abc import Iterable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QProgressBar, QPushButton, QVBoxLayout, QWidget

from anima_merger.i18n import t
from anima_merger.jobs.display import PERMILLE, progress_permille, progress_text
from anima_merger.jobs.queue import JobSnapshot
from anima_merger.ui.widgets.labels import plain_label


def snapshot_of(snapshots: object, job_id: int | None) -> JobSnapshot | None:
    """The running job `job_id` among `snapshots` (what `snapshots_changed` sends), or None."""
    if job_id is None or not isinstance(snapshots, Iterable):
        return None
    for job in snapshots:
        if isinstance(job, JobSnapshot) and job.job_id == job_id and not job.ended:
            return job
    return None


class JobProgress(QWidget):
    cancel_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.job_label = plain_label(wrap=True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, PERMILLE)
        self.progress_bar.setFormat("%p%")
        self.cancel_button = QPushButton(t("Cancel"))
        self.cancel_button.clicked.connect(self.cancel_clicked.emit)
        row = QHBoxLayout()
        row.addWidget(self.progress_bar, 1)
        row.addWidget(self.cancel_button)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.job_label)
        column.addLayout(row)
        self.show_job(None)

    def show_job(self, job: JobSnapshot | None) -> None:
        for widget in (self.job_label, self.progress_bar, self.cancel_button):
            widget.setVisible(job is not None)
        if job is None:
            return
        progress = progress_text(job.progress)
        self.job_label.setText(job.label if not progress else f"{job.label} - {progress}")
        self.progress_bar.setValue(progress_permille(job.progress))
        self.cancel_button.setEnabled(not job.cancel_requested)
