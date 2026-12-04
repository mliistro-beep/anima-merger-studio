"""Why a job of the Queue failed, in the words of the command it ran."""

from anima_merger.jobs.queue import JobSnapshot

_ERROR_PREFIX = "anima-merger: error: "


def job_reason(job: JobSnapshot) -> str:
    """The last error line of the command, without its program prefix ("" when none)."""
    for line in reversed(job.error_lines):
        if line.strip():
            return line.removeprefix(_ERROR_PREFIX).strip()
    return ""
