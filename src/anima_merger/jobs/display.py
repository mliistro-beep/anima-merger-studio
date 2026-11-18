"""The words and numbers a window shows for a job (no Qt)."""

from anima_merger.i18n import N_, t
from anima_merger.jobs.events import ProgressEvent
from anima_merger.jobs.queue import JobSnapshot, JobStatus

PERMILLE = 1000  # a bar counts in thousandths: a byte count does not fit a 32-bit bar
_UNITS = ("B", "KB", "MB", "GB", "TB")
_STEP = 1000  # powers of 1000, like `inspect`

_STATUS_WORDS = {
    JobStatus.WAITING: N_("Waiting"),
    JobStatus.RUNNING: N_("Running"),
    JobStatus.FINISHED: N_("Finished"),
    JobStatus.FAILED: N_("Failed"),
    JobStatus.CANCELLED: N_("Cancelled"),
}
_DETAILS = {
    JobStatus.WAITING: N_("This job is waiting for the one before it to end."),
    JobStatus.FINISHED: N_("This job finished. If it wrote a file, the log says where."),
    JobStatus.CANCELLED: N_(
        "This job was cancelled. Nothing was kept of a file it was writing: the command "
        "removes its partial file."
    ),
}


# The phases the commands name in their progress events (what `byte_progress` and `progress_for`
# are given in the `cli_*` modules). A phase not listed is shown as it arrives.
_PHASES = {
    "analyze": N_("analyze"),
    "bake": N_("bake"),
    "check": N_("check"),
    "compare": N_("compare"),
    "compat": N_("compat"),
    "convert": N_("convert"),
    "epochs": N_("epochs"),
    "extract": N_("extract"),
    "fix": N_("fix"),
    "hash": N_("hash"),
    "Hashing": N_("Hashing"),
    "map": N_("map"),
    "merge": N_("merge"),
    "remap": N_("remap"),
    "resize": N_("resize"),
    "scan": N_("scan"),
    "step": N_("step"),
}
_CHECKING = "Checking "
_DOWNLOADING = "Downloading "


def phase_text(phase: str) -> str:
    """The name of a phase in the language of the app; an unknown one stays as it arrived."""
    if phase in _PHASES:
        return t(_PHASES[phase])
    if phase.startswith(_CHECKING):
        return t("Checking {name}", name=phase.removeprefix(_CHECKING))
    if phase.startswith(_DOWNLOADING):
        return t("Downloading {name}", name=phase.removeprefix(_DOWNLOADING))
    return phase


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
    return text if progress.phase is None else f"{phase_text(progress.phase)}: {text}"


def status_text(job: JobSnapshot) -> str:
    if job.status is JobStatus.RUNNING and job.cancel_requested:
        return t("Cancelling")
    return t(_STATUS_WORDS[job.status])


def detail_text(job: JobSnapshot) -> str:
    """One or two sentences on what the state of the job means and what to do next."""
    if job.status is JobStatus.RUNNING:
        return t("The job is being stopped; it ends in a moment.") if job.cancel_requested else ""
    if job.status is JobStatus.FAILED:
        if job.exit_code is None:
            details = " ".join(job.error_lines).strip()
            if not details:
                return t("The job could not run to its end.")
            return t("The job could not run to its end. {details}", details=details)
        return t(
            "The job failed (exit code {exit_code}). The last lines the command wrote are "
            "at the end of the log: read them, fix what they say and try again.",
            exit_code=job.exit_code,
        )
    return t(_DETAILS[job.status])
