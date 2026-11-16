"""The words and numbers a window shows for a job (no Qt)."""

from anima_merger.jobs.events import ProgressEvent
from anima_merger.jobs.queue import JobSnapshot, JobStatus

PERMILLE = 1000  # a bar counts in thousandths: a byte count does not fit a 32-bit bar
_UNITS = ("B", "KB", "MB", "GB", "TB")
_STEP = 1000  # powers of 1000, like `inspect`

_STATUS_WORDS = {
    JobStatus.WAITING: "Waiting",
    JobStatus.RUNNING: "Running",
    JobStatus.FINISHED: "Finished",
    JobStatus.FAILED: "Failed",
    JobStatus.CANCELLED: "Cancelled",
}
_DETAILS = {
    JobStatus.WAITING: "This job is waiting for the one before it to end.",
    JobStatus.FINISHED: "This job finished. If it wrote a file, the log says where.",
    JobStatus.CANCELLED: (
        "This job was cancelled. Nothing was kept of a file it was writing: the command "
        "removes its partial file."
    ),
}


def human_size(size: int) -> str:
    """`1.2 GB` for 1_200_000_000 (bytes below 1000 are shown whole)."""
    if size < 0:
        raise ValueError("A size cannot be negative")
    if size < _STEP:
        return f"{size} B"
    value, index = float(size), 0
    while value >= _STEP and index < len(_UNITS) - 1:
        value /= _STEP
        index += 1
    return f"{value:.1f} {_UNITS[index]}"


def progress_permille(progress: ProgressEvent | None) -> int:
    """How far the job is, 0 to 1000; 0 when there is nothing to measure yet."""
    if progress is None or progress.total == 0:
        return 0
    return min(progress.done * PERMILLE // progress.total, PERMILLE)


def progress_text(progress: ProgressEvent | None) -> str:
    """`Writing: 1.2 GB / 4.2 GB` (bytes) or `12 / 50` (items); empty before the first report."""
    if progress is None:
        return ""
    show = human_size if progress.unit == "bytes" else str
    text = (
        show(progress.done)
        if progress.total == 0
        else f"{show(progress.done)} / {show(progress.total)}"
    )
    return text if progress.phase is None else f"{progress.phase}: {text}"


def status_text(job: JobSnapshot) -> str:
    if job.status is JobStatus.RUNNING and job.cancel_requested:
        return "Cancelling"
    return _STATUS_WORDS[job.status]


def detail_text(job: JobSnapshot) -> str:
    """One or two sentences on what the state of the job means and what to do next."""
    if job.status is JobStatus.RUNNING:
        return "The job is being stopped; it ends in a moment." if job.cancel_requested else ""
    if job.status is JobStatus.FAILED:
        if job.exit_code is None:
            return ("The job could not run to its end. " + " ".join(job.error_lines)).strip()
        return (
            f"The job failed (exit code {job.exit_code}). The last lines the command wrote are "
            "at the end of the log: read them, fix what they say and try again."
        )
    return _DETAILS[job.status]
