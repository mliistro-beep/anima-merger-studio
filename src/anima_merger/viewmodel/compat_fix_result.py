"""The words the Fix conflict page shows when a check or a fix ends (no Qt).

The text of a check and the file a start wrote are found as for the other LoRA pages
(`merge_result.check_text`, `lora_resize_result.written_file`): the command writes the JSON after
the LoRA, as `lora-resize` writes its table, and a start whose JSON could not be written ends with
exit code 1 while the LoRA stays. The headline says so. A check never gets the JSON (see
`compat_fix_form`). A finished fix tells the user to measure the pair again, with the button of
the page.
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.i18n import t
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.lora_resize_result import written_file
from anima_merger.viewmodel.merge_result import check_headline as shared_check_headline
from anima_merger.viewmodel.merge_result import check_text

__all__ = ["check_headline", "check_text", "json_asked", "start_headline", "written_file"]

_JSON_OPTION = "--json="


def json_asked(args: Sequence[str]) -> bool:
    """Whether the arguments of the job ask for the JSON report (`--json=FILE`)."""
    for arg in args:
        if arg == "--":
            return False
        if arg.startswith(_JSON_OPTION):
            return True
    return False


def check_headline(job: JobSnapshot) -> str:
    """One sentence on the result of a check, worded for the conflict fix."""
    if job.status is JobStatus.FINISHED:
        return t(
            "The check passed. No LoRA was written. The report below says how much of the "
            "conflict the fix removes and how much of the LoRA to fix remains."
        )
    return shared_check_headline(
        job,
        t(
            "The check found errors, so the conflict fix would not start. Read them below and "
            "fix what they say. Nothing was written."
        ),
    )


def start_headline(job: JobSnapshot, written: Path | None, args: Sequence[str]) -> str:
    """One or two sentences on how a conflict fix ended."""
    if job.status is JobStatus.FINISHED:
        if written is None:
            return t("The conflict fix finished. Look at the log in the Queue page for the file.")
        return t(
            "The conflict fix finished. File written: {path}. Press Check the pair again to "
            "measure the reference and the new LoRA together, then generate a test image with "
            "both before you trust it.",
            path=written,
        )
    if job.status is JobStatus.CANCELLED:
        return t("The conflict fix was cancelled; no LoRA was kept.")
    if written is not None and json_asked(args):
        return t(
            "The LoRA was written at {path} and is complete and usable, but the JSON report "
            "could not be written. Open the Queue page and read the last lines of the log to "
            "see why.",
            path=written,
        )
    return t(
        "The conflict fix failed, and no finished file was kept (a file ending in .partial is "
        "unfinished and can be deleted). Open the Queue page, read the last lines of the log, "
        "fix what they say and start again."
    )
