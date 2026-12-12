"""The queue of jobs: which ran, which runs, which waits.

Pure state, no processes: the caller (the app's worker, a TUI) asks for the next job, runs it and
reports what happens. The queue is used from two threads (the worker applies events and polls
for a cancel, the window cancels), so every method takes one lock. Every method that changes
something returns a `JobSnapshot`, a frozen copy that never changes afterwards, so it can be
handed to a window or another thread. Jobs run one at a time, in the order they were added.
"""

import threading
from collections.abc import Collection
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.jobs.events import ErrorEvent, FindingEvent, JobEvent, ProgressEvent
from anima_merger.jobs.runner import JobOutcome, JobResult
from anima_merger.jobs.spec import JobSpec


class JobQueueError(AnimaMergerError):
    """A job the queue does not know, or a report that does not fit the job's state."""


class JobStatus(StrEnum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"
    CANCELLED = "cancelled"


MAX_JOB_FINDINGS = 200  # per job: more than any command reports; a runaway child cannot grow it
MAX_JOB_ERRORS = 20  # a command stops at its first error; a few more come from a check before it
_ENDED = frozenset({JobStatus.FINISHED, JobStatus.FAILED, JobStatus.CANCELLED})
_STATUS_OF = {
    JobOutcome.FINISHED: JobStatus.FINISHED,
    JobOutcome.FAILED: JobStatus.FAILED,
    JobOutcome.CANCELLED: JobStatus.CANCELLED,
}


@dataclass(frozen=True)
class JobSnapshot:
    job_id: int  # from 1, never reused in a queue
    label: str
    args: tuple[str, ...]
    status: JobStatus
    progress: ProgressEvent | None = None  # the last progress the job reported
    exit_code: int | None = None
    error_lines: tuple[str, ...] = ()
    cancel_requested: bool = False
    cwd: Path | None = None  # the folder it runs in; None: the folder of the app
    findings: tuple[FindingEvent, ...] = ()  # what the job reported, once each, in order
    errors: tuple[ErrorEvent, ...] = ()  # the errors it stopped with, by group, once each

    @property
    def ended(self) -> bool:
        return self.status in _ENDED


class JobQueue:
    def __init__(self) -> None:
        self._lock = threading.RLock()  # re-entrant: public methods call each other
        self._jobs: tuple[JobSnapshot, ...] = ()
        self._next_id = 1

    def snapshots(self) -> tuple[JobSnapshot, ...]:
        with self._lock:
            return self._jobs

    def get(self, job_id: int) -> JobSnapshot:
        with self._lock:
            for job in self._jobs:
                if job.job_id == job_id:
                    return job
        raise JobQueueError(f"There is no job {job_id} in the queue")

    def add(self, spec: JobSpec) -> JobSnapshot:
        with self._lock:
            job = JobSnapshot(self._next_id, spec.label, spec.args, JobStatus.WAITING, cwd=spec.cwd)
            self._next_id += 1
            self._jobs = (*self._jobs, job)
            return job

    def start_next(self) -> JobSnapshot | None:
        """Mark the first waiting job as running and return it; None when one is running or
        none is waiting."""
        with self._lock:
            if any(job.status is JobStatus.RUNNING for job in self._jobs):
                return None
            for job in self._jobs:
                if job.status is JobStatus.WAITING:
                    return self._update(job.job_id, status=JobStatus.RUNNING)
            return None

    def apply_event(self, job_id: int, event: JobEvent) -> JobSnapshot:
        """Keep what the queue shows of an event of a running job: the last progress, and the
        findings and the errors (each one once, at most `MAX_JOB_FINDINGS` and `MAX_JOB_ERRORS`)."""
        with self._lock:
            if isinstance(event, ProgressEvent):
                return self._update(job_id, progress=event)
            job = self.get(job_id)
            if isinstance(event, FindingEvent) and _is_new(job.findings, event):
                return self._update(job_id, findings=(*job.findings, event))
            if isinstance(event, ErrorEvent) and _is_new_error(job.errors, event):
                return self._update(job_id, errors=(*job.errors, event))
            return job

    def cancel(self, job_id: int) -> JobSnapshot:
        """A waiting job is cancelled at once; a running one is only asked to stop (it ends with
        `finish`); an ended one is left as it is."""
        with self._lock:
            job = self.get(job_id)
            if job.status is JobStatus.WAITING:
                return self._update(job_id, status=JobStatus.CANCELLED, cancel_requested=True)
            if job.status is JobStatus.RUNNING:
                return self._update(job_id, cancel_requested=True)
            return job

    def is_cancel_requested(self, job_id: int) -> bool:
        with self._lock:
            return self.get(job_id).cancel_requested

    def finish(self, job_id: int, result: JobResult) -> JobSnapshot:
        with self._lock:
            if self.get(job_id).status is not JobStatus.RUNNING:
                raise JobQueueError(f"Job {job_id} is not running, so it cannot end")
            return self._update(
                job_id,
                status=_STATUS_OF[result.outcome],
                exit_code=result.exit_code,
                error_lines=result.error_lines,
            )

    def remove_finished(self, only: Collection[int] | None = None) -> tuple[JobSnapshot, ...]:
        """Drop the jobs that ended (finished, failed or cancelled) and return them; with
        `only`, just those whose id is in it."""
        with self._lock:
            removed = tuple(
                job for job in self._jobs if job.ended and (only is None or job.job_id in only)
            )
            gone = {job.job_id for job in removed}
            self._jobs = tuple(job for job in self._jobs if job.job_id not in gone)
            return removed

    def _update(self, job_id: int, **changes: object) -> JobSnapshot:
        """Replace one job; the caller holds the lock."""
        updated = replace(self.get(job_id), **changes)  # type: ignore[arg-type]
        self._jobs = tuple(updated if job.job_id == job_id else job for job in self._jobs)
        return updated


def _is_new_error(errors: tuple[ErrorEvent, ...], event: ErrorEvent) -> bool:
    if len(errors) >= MAX_JOB_ERRORS:
        return False
    return all((e.group, e.message) != (event.group, event.message) for e in errors)


def _is_new(findings: tuple[FindingEvent, ...], event: FindingEvent) -> bool:
    if len(findings) >= MAX_JOB_FINDINGS:
        return False
    return all((f.code, f.message) != (event.code, event.message) for f in findings)
