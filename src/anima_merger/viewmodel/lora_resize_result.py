"""The words the Resize LoRA page shows when a check or a resize ends (no Qt).

Finding the written file and the text of a check are the same as for the merges
(`merge_result.written_file`, `check_text`); the sentences say "LoRA resize". One thing
differs, from the command: the table is written after the LoRA, and a start whose table could not
be written ends with exit code 1 while the LoRA stays. The headline says it, and `written_file`
still finds that LoRA by the `Written:` line. A check never gets the table (see `lora_resize_form`).
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.i18n import t
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.merge_result import check_headline as shared_check_headline
from anima_merger.viewmodel.merge_result import check_text, written_path
from anima_merger.viewmodel.merge_result import written_file as shared_written_file

__all__ = ["check_headline", "check_text", "start_headline", "table_asked", "written_file"]

_CSV_OPTION = "--csv="
_FAILED_EXIT = 1  # the exit code of an error, and of a table that could not be written


def table_asked(args: Sequence[str]) -> bool:
    """Whether the arguments of the job ask for the table (`--csv=FILE`, before the LoRA)."""
    for arg in args:
        if arg == "--":
            return False
        if arg.startswith(_CSV_OPTION):
            return True
    return False


def check_headline(job: JobSnapshot) -> str:
    """One sentence on the result of a check: the shared sentences of `merge_result`, with the
    passed one and the one for errors worded for the LoRA resize."""
    if job.status is JobStatus.FINISHED:
        return t("The check passed. No LoRA was written.")
    return shared_check_headline(
        job,
        t(
            "The check found errors, so the LoRA resize would not start. Read them below and "
            "fix what they say. Nothing was written."
        ),
    )


def written_file(target: Path | None, lines: Sequence[str], job: JobSnapshot) -> Path | None:
    """The LoRA a resize made, or None when there is none to show. As for the merges, plus: a job
    that failed with exit code 1 after the command printed `Written:` for the target, which is on
    disk, is a LoRA that was published whose table could not be written."""
    found = shared_written_file(target, lines, job)
    if found is not None or target is None:
        return found
    if job.status is not JobStatus.FAILED or job.exit_code != _FAILED_EXIT:
        return None
    return target if written_path(lines) == target and target.is_file() else None


def start_headline(job: JobSnapshot, written: Path | None, args: Sequence[str]) -> str:
    """One sentence on how a LoRA resize ended."""
    if job.status is JobStatus.FINISHED:
        if written is None:
            return t("The LoRA resize finished. Look at the log in the Queue page for the file.")
        return t("The LoRA resize finished. File written: {path}", path=written)
    if job.status is JobStatus.CANCELLED:
        return t("The LoRA resize was cancelled; no LoRA was kept.")
    if written is not None and table_asked(args):
        return t(
            "The LoRA was written at {path} and is complete and usable, but the table could not "
            "be written. Open the Queue page and read the last lines of the log to see why.",
            path=written,
        )
    return t(
        "The LoRA resize failed, and no finished file was kept (a file ending in .partial is "
        "unfinished and can be deleted). Open the Queue page, read the last lines of the log, "
        "fix what they say and start again."
    )
