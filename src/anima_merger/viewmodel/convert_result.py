"""The words the Convert page shows when a job ends (no Qt).

Finding the written file is the same as for a merge (`merge_result.written_file`); the sentence
names what was done, and a failure says what to do.
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.convert_form import ConvertOperation
from anima_merger.viewmodel.merge_result import written_file

__all__ = ["details_text", "queued_text", "start_headline", "written_file"]

_DONE = {
    ConvertOperation.PRECISION: "The precision change",
    ConvertOperation.LORA_FORMAT: "The format conversion",
    ConvertOperation.PREFIX: "The prefix change",
    ConvertOperation.REMAP: "The remap",
}


def queued_text(operation: ConvertOperation) -> str:
    return f"{_DONE[operation]} is queued. Follow it in the Queue page."


def start_headline(operation: ConvertOperation, job: JobSnapshot, written: Path | None) -> str:
    """One or two sentences on how the job ended."""
    name = _DONE[operation]
    if job.status is JobStatus.FINISHED:
        if written is None:
            return f"{name} finished. Look at the log in the Queue page for the file."
        return f"{name} finished. File written: {written}"
    if job.status is JobStatus.CANCELLED:
        return f"{name} was cancelled; no file was kept."
    return (
        f"{name} failed, and no finished file was kept (a file ending in .partial is "
        "unfinished and can be deleted). Read the lines below, or the log in the Queue page, "
        "fix what they say and start again."
    )


def details_text(lines: Sequence[str], job: JobSnapshot) -> str:
    """What the command printed, and the last error lines of a failed job when they are not
    among them (the message of the core says what is wrong and what to do)."""
    extra = [line for line in job.error_lines if line not in lines]
    return "\n".join([*lines, *extra])
