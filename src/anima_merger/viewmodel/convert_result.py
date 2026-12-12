"""The words the Convert page shows when a job ends (no Qt).

Finding the written file is the same as for a merge (`merge_result.written_file`); the sentence
names what was done, and a failure says what to do.
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.i18n import N_, t
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.convert_form import ConvertOperation
from anima_merger.viewmodel.merge_result import written_file

__all__ = ["details_text", "queued_text", "start_headline", "written_file"]

# One whole sentence per operation and per ending: the name of the operation is never put into
# a sentence, so each language keeps its own word order and gender.
_QUEUED = {
    ConvertOperation.PRECISION: N_("The precision change is queued. Follow it in the Queue page."),
    ConvertOperation.LORA_FORMAT: N_(
        "The format conversion is queued. Follow it in the Queue page."
    ),
    ConvertOperation.PREFIX: N_("The prefix change is queued. Follow it in the Queue page."),
    ConvertOperation.REMAP: N_("The remap is queued. Follow it in the Queue page."),
}
_FINISHED_NO_FILE = {
    ConvertOperation.PRECISION: N_(
        "The precision change finished. Look at the log in the Queue page for the file."
    ),
    ConvertOperation.LORA_FORMAT: N_(
        "The format conversion finished. Look at the log in the Queue page for the file."
    ),
    ConvertOperation.PREFIX: N_(
        "The prefix change finished. Look at the log in the Queue page for the file."
    ),
    ConvertOperation.REMAP: N_(
        "The remap finished. Look at the log in the Queue page for the file."
    ),
}
_FINISHED = {
    ConvertOperation.PRECISION: N_("The precision change finished. File written: {path}"),
    ConvertOperation.LORA_FORMAT: N_("The format conversion finished. File written: {path}"),
    ConvertOperation.PREFIX: N_("The prefix change finished. File written: {path}"),
    ConvertOperation.REMAP: N_("The remap finished. File written: {path}"),
}
_CANCELLED = {
    ConvertOperation.PRECISION: N_("The precision change was cancelled; no file was kept."),
    ConvertOperation.LORA_FORMAT: N_("The format conversion was cancelled; no file was kept."),
    ConvertOperation.PREFIX: N_("The prefix change was cancelled; no file was kept."),
    ConvertOperation.REMAP: N_("The remap was cancelled; no file was kept."),
}
_FAILED = {
    ConvertOperation.PRECISION: N_(
        "The precision change failed, and no finished file was kept (a file ending in .partial "
        "is unfinished and can be deleted). Read the lines below, or the log in the Queue page, "
        "fix what they say and start again."
    ),
    ConvertOperation.LORA_FORMAT: N_(
        "The format conversion failed, and no finished file was kept (a file ending in .partial "
        "is unfinished and can be deleted). Read the lines below, or the log in the Queue page, "
        "fix what they say and start again."
    ),
    ConvertOperation.PREFIX: N_(
        "The prefix change failed, and no finished file was kept (a file ending in .partial is "
        "unfinished and can be deleted). Read the lines below, or the log in the Queue page, "
        "fix what they say and start again."
    ),
    ConvertOperation.REMAP: N_(
        "The remap failed, and no finished file was kept (a file ending in .partial is "
        "unfinished and can be deleted). Read the lines below, or the log in the Queue page, "
        "fix what they say and start again."
    ),
}


def queued_text(operation: ConvertOperation) -> str:
    return t(_QUEUED[operation])


def start_headline(operation: ConvertOperation, job: JobSnapshot, written: Path | None) -> str:
    """One or two sentences on how the job ended."""
    if job.status is JobStatus.FINISHED:
        if written is None:
            return t(_FINISHED_NO_FILE[operation])
        return t(_FINISHED[operation], path=written)
    if job.status is JobStatus.CANCELLED:
        return t(_CANCELLED[operation])
    return t(_FAILED[operation])


def details_text(lines: Sequence[str], job: JobSnapshot) -> str:
    """What the command printed, and the last error lines of a failed job when they are not
    among them (the message of the core says what is wrong and what to do)."""
    extra = [line for line in job.error_lines if line not in lines]
    return "\n".join([*lines, *extra])
