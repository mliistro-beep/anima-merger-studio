"""The words the Merge LoRA page shows when a check or a merge ends (no Qt).

Finding the written file and the text of a check are the same as for a checkpoint merge
(`merge_result.written_file`, `check_text`); the sentences say "LoRA merge".
"""

from pathlib import Path

from anima_merger.i18n import t
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.merge_result import check_headline as shared_check_headline
from anima_merger.viewmodel.merge_result import check_text, written_file

__all__ = ["check_headline", "check_text", "start_headline", "written_file"]


def check_headline(job: JobSnapshot) -> str:
    """One sentence on the result of a check: the shared sentences of `merge_result`, with the
    one for errors worded for the LoRA merge."""
    return shared_check_headline(
        job,
        t(
            "The check found errors, so the LoRA merge would not start. Read them below and "
            "fix what they say. Nothing was written."
        ),
    )


def start_headline(job: JobSnapshot, written: Path | None) -> str:
    """One sentence on how a LoRA merge ended."""
    if job.status is JobStatus.FINISHED:
        if written is None:
            return t("The LoRA merge finished. Look at the log in the Queue page for the file.")
        return t("The LoRA merge finished. File written: {path}", path=written)
    if job.status is JobStatus.CANCELLED:
        return t("The LoRA merge was cancelled; no LoRA was kept.")
    return t(
        "The LoRA merge failed, and no finished file was kept (a file ending in .partial is "
        "unfinished and can be deleted). Open the Queue page, read the last lines of the log, "
        "fix what they say and start again."
    )
