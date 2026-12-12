"""Runs the queue of jobs on threads and tells the window about it (a thin Qt layer over `jobs/`).

One job at a time, one `QThread` per job: the thread runs `drive.run_next` (the child process, its
events), then ends, and only then is the outcome of the job announced, exactly once, so a slot may
start the next job at once (the pattern of Lora Studio's `BackgroundTask`). The queue is locked, so
the window may cancel from its own thread while the job thread applies events.

The window is not told about every event. The job thread only drops them into an
`EventCoalescer`; a timer on the window's thread takes what piled up about `REFRESH_MS` apart and
emits one `snapshots_changed` and one `lines_added` per job, so a child that floods its output
cannot flood the window (progress at most 1000 / REFRESH_MS times a second).

`shutdown` is for when the window closes (and when the app quits): it cancels every job and waits
for the thread, so no child process is left behind. It may be called again; after it no job can
be submitted (`WorkerClosed`).
"""

import logging

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.jobs.coalesce import EventCoalescer
from anima_merger.jobs.drive import RunFn, run_next
from anima_merger.jobs.queue import JobQueue, JobSnapshot, JobStatus
from anima_merger.jobs.runner import run_job
from anima_merger.jobs.spec import JobSpec

__all__ = ["REFRESH_MS", "SHUTDOWN_WAIT_MS", "JobWorker", "RunFn", "WorkerClosed"]

REFRESH_MS = 100  # at most 10 updates a second reach the window
SHUTDOWN_WAIT_MS = 60_000  # a job gets this long to stop when the window closes

_log = logging.getLogger(__name__)


class WorkerClosed(AnimaMergerError):
    """A job was submitted after `shutdown`: the app is closing and no job would ever start."""


class _JobThread(QThread):
    """Runs the next waiting job of the queue to its end."""

    def __init__(self, queue: JobQueue, run: RunFn, coalescer: EventCoalescer) -> None:
        super().__init__()
        self._queue = queue
        self._run = run
        self._coalescer = coalescer

    def run(self) -> None:
        try:
            run_next(self._queue, run=self._run, on_event=self._coalescer.add)
        except BaseException:  # noqa: BLE001 - run_next already marked the job failed
            _log.exception("A job stopped because of an error in the app")


class JobWorker(QObject):
    """Signals: `snapshots_changed(tuple of JobSnapshot)`, `lines_added(job id, tuple of text)`
    and `outcome(JobSnapshot)`, once per job, after its thread stopped."""

    snapshots_changed = Signal(object)
    lines_added = Signal(int, object)
    outcome = Signal(object)

    def __init__(
        self,
        queue: JobQueue | None = None,
        *,
        run: RunFn = run_job,
        refresh_ms: int = REFRESH_MS,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.queue = queue if queue is not None else JobQueue()
        self._run = run
        self._coalescer = EventCoalescer()
        self._thread: _JobThread | None = None
        self._announced: set[int] = set()
        self._shown: tuple[JobSnapshot, ...] = ()
        self._closing = False
        self._timer = QTimer(self)
        self._timer.setInterval(refresh_ms)
        self._timer.timeout.connect(self._refresh)

    def is_busy(self) -> bool:
        """True while a job thread is alive or a job waits to run."""
        return self._thread is not None or any(
            job.status is JobStatus.WAITING for job in self.queue.snapshots()
        )

    def running_count(self) -> int:
        """How many jobs are running or waiting (what closing the window would cancel)."""
        return sum(1 for job in self.queue.snapshots() if not job.ended)

    def submit(self, spec: JobSpec) -> JobSnapshot:
        """Add a job to the queue and start it when its turn comes. WorkerClosed after
        `shutdown`: nothing is added."""
        if self._closing:
            raise WorkerClosed(
                t(
                    "The app is closing, so no new job can start. Wait until the window has "
                    "closed, then start the app again and run the job"
                )
            )
        job = self.queue.add(spec)
        self._publish()
        self._start_next()
        return job

    def cancel(self, job_id: int) -> None:
        """A waiting job is cancelled at once; a running one is asked to stop."""
        self._announce(self.queue.cancel(job_id))
        self._publish()

    def remove_finished(self) -> None:
        """Drop the ended jobs whose outcome was told. One that ended a moment ago in its thread
        stays until then: the page that started it would wait for its end for ever."""
        for job in self.queue.remove_finished(only=frozenset(self._announced)):
            self._announced.discard(job.job_id)
        self._publish()

    def shutdown(self) -> bool:
        """Cancel every job and wait until the running one has stopped; False if it did not
        stop in `SHUTDOWN_WAIT_MS`. No new job starts afterwards."""
        self._closing = True
        for job in self.queue.snapshots():
            if not job.ended:
                self._announce(self.queue.cancel(job.job_id))
        thread = self._thread
        stopped = thread is None or thread.wait(SHUTDOWN_WAIT_MS)
        if thread is not None and stopped:
            self._on_thread_done(thread)
        self._timer.stop()
        self._publish()
        return stopped

    def _start_next(self) -> None:
        if self._thread is not None or self._closing:
            return
        if not any(job.status is JobStatus.WAITING for job in self.queue.snapshots()):
            return
        thread = _JobThread(self.queue, self._run, self._coalescer)
        # A method of this QObject, not a lambda: Qt then queues the call to this object's
        # thread, and the connection lives as long as the worker (a lambda's was seen lost).
        thread.finished.connect(self._on_thread_finished)
        self._thread = thread
        thread.start()
        self._timer.start()

    def _on_thread_finished(self) -> None:
        thread = self._thread
        if thread is not None and thread.isFinished():
            self._on_thread_done(thread)

    def _on_thread_done(self, thread: _JobThread) -> None:
        if thread is not self._thread:  # already handled (shutdown, then the queued signal)
            return
        thread.wait()
        self._thread = None
        thread.deleteLater()
        self._refresh()  # the last events of the job, before its outcome
        for job in self.queue.snapshots():
            self._announce(job)
        if self._thread is None:
            self._start_next()
        if self._thread is None:
            self._timer.stop()

    def _announce(self, job: JobSnapshot) -> None:
        """Emit the outcome of an ended job once."""
        if job.ended and job.job_id not in self._announced:
            self._announced.add(job.job_id)
            self.outcome.emit(job)

    def _refresh(self) -> None:
        thread = self._thread
        if thread is not None and thread.isFinished():  # its `finished` was not delivered
            self._on_thread_done(thread)
            return
        batch = self._coalescer.take()
        for job_id, lines in batch.lines:
            self.lines_added.emit(job_id, lines)
        if self.queue.snapshots() != self._shown:  # progress is in the snapshots
            self._publish()

    def _publish(self) -> None:
        self._shown = self.queue.snapshots()
        self.snapshots_changed.emit(self._shown)
