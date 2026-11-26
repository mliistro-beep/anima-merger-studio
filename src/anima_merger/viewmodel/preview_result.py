"""The words the Preview page shows when a check or an image ends (no Qt).

The image is the `--out` file the page gave the job (`preview_output.start_image`), confirmed on
disk. A job that did not finish has no image to show.
"""

from pathlib import Path

from anima_merger.i18n import t
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.merge_result import check_text

__all__ = ["check_headline", "check_text", "queued_text", "start_headline", "written_image"]

_CHECK_PROBLEMS_EXIT = 1  # what generate --check exits with when the image cannot be made


def written_image(target: Path, job: JobSnapshot) -> Path | None:
    """The image the job made, or None when there is none to show."""
    if job.status is not JobStatus.FINISHED:
        return None
    return target if target.is_file() else None


def check_headline(job: JobSnapshot) -> str:
    """One sentence on the result of `generate --check`."""
    if job.status is JobStatus.FINISHED:
        return t("An image could be made with these choices. Nothing was started.")
    if job.status is JobStatus.CANCELLED:
        return t("The check was cancelled. Nothing was started.")
    if job.exit_code == _CHECK_PROBLEMS_EXIT:
        return t(
            "The image cannot be made yet: read the problems below and fix what they say. "
            "Nothing was started."
        )
    return t("The check could not run to its end. Read the lines below. Nothing was started.")


def start_headline(job: JobSnapshot, image: Path | None) -> str:
    """One or two sentences on how the image ended."""
    if job.status is JobStatus.FINISHED:
        if image is None:
            return t("The image is made. Look at the log in the Queue page for its file.")
        return t("The image is ready: {path}", path=image)
    if job.status is JobStatus.CANCELLED:
        return t("The image was cancelled; no unfinished image was kept.")
    return t(
        "The image was not made. Read the lines below, or the log in the Queue page, fix what "
        "they say and start again."
    )


def queued_text(*, check: bool) -> str:
    if check:
        return t("The check is queued: it takes a few seconds.")
    return t(
        "The image is queued. It takes about one or two minutes; the progress is shown below "
        "and in the Queue page."
    )
