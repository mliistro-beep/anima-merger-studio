"""Runs the next waiting job of a queue to its end, on the calling thread.

The app's worker thread (and a TUI) calls `run_next` in a loop; the queue itself stays free of
threads. `on_event` also sees every event with the id of the job it belongs to.
"""

from collections.abc import Callable

from anima_merger.i18n import t
from anima_merger.jobs.events import JobEvent
from anima_merger.jobs.queue import JobQueue, JobSnapshot
from anima_merger.jobs.runner import JobOutcome, JobResult, run_job
from anima_merger.jobs.spec import JobSpec

type RunFn = Callable[..., JobResult]


def run_next(
    queue: JobQueue,
    *,
    run: RunFn = run_job,
    on_event: Callable[[int, JobEvent], None] | None = None,
) -> JobSnapshot | None:
    """Start the next waiting job, run it and record how it ended; None when none was started."""
    job = queue.start_next()
    if job is None:
        return None

    def report(event: JobEvent) -> None:
        queue.apply_event(job.job_id, event)
        if on_event is not None:
            on_event(job.job_id, event)

    try:
        result = run(
            JobSpec(job.label, job.args, cwd=job.cwd),
            on_event=report,
            cancel=lambda: queue.is_cancel_requested(job.job_id),
        )
    except BaseException as exc:  # the job must not stay "running" for ever
        text = t(
            "The job stopped because of an error in the app ({error}). Try it again; if it "
            "happens again, look at the log of the app and report it",
            error=type(exc).__name__,
        )
        queue.finish(job.job_id, JobResult(JobOutcome.FAILED, None, (text,)))
        raise
    return queue.finish(job.job_id, result)
