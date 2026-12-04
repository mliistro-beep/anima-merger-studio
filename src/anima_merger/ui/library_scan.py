"""The scan of the Library page: a job of the Queue (`library scan`), with its progress and
Cancel in the page. `ended(text, is_error)` once the job ended, whatever the way."""

from PySide6.QtCore import QObject, Signal

from anima_merger.jobs.queue import JobSnapshot
from anima_merger.ui.job_worker import JobWorker, WorkerClosed
from anima_merger.ui.widgets.job_progress import JobProgress, snapshot_of
from anima_merger.viewmodel.library_folders import scan_end_text, scan_job


class LibraryScan(QObject):
    ended = Signal(str, bool)

    def __init__(self, worker: JobWorker, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._worker = worker
        self.job_id: int | None = None
        self.job_box = JobProgress()
        self.job_box.cancel_clicked.connect(self.cancel)
        worker.snapshots_changed.connect(self._on_snapshots)
        worker.outcome.connect(self._on_outcome)

    def is_running(self) -> bool:
        return self.job_id is not None

    def start(self) -> str:
        """Put a scan in the Queue; "" when done, else why not (the app is closing)."""
        if self.job_id is not None:
            return ""
        try:
            job = self._worker.submit(scan_job())
        except WorkerClosed as exc:
            return str(exc)
        self.job_id = job.job_id
        self.job_box.show_job(job)
        return ""

    def cancel(self) -> None:
        if self.job_id is not None:
            self._worker.cancel(self.job_id)

    def _on_snapshots(self, snapshots: object) -> None:
        job = snapshot_of(snapshots, self.job_id)
        if job is not None:
            self.job_box.show_job(job)

    def _on_outcome(self, job: JobSnapshot) -> None:
        if job.job_id != self.job_id:
            return
        self.job_id = None
        self.job_box.show_job(None)
        self.ended.emit(*scan_end_text(job))
