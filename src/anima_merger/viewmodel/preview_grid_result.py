"""The words the Preview page shows when a grid check or a grid ends, and its sheets (no Qt).

The folder of the grid is the one the page gave the job (`preview_output.grid_folder`), so the
sheets are found by their names (`preview.grid_sheet.sheet_names`: `sheet.jpg`, or one
`sheet_zNN.jpg` for each Z value), never read back from a line of the command. A grid that did
not end, or whose sheet is missing, can be resumed: the same job with the same folder makes only
the cells that are not there yet, or only the sheet.
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.cli_generate_output import GRID_FILE_NAME
from anima_merger.i18n import t
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.preview.grid_axes import Axis
from anima_merger.preview.grid_sheet import sheet_names

_CHECK_PROBLEMS_EXIT = 1  # what grid --check exits with when the grid cannot be made


def grid_sheets(folder: Path, axes: Sequence[Axis]) -> tuple[Path, ...]:
    """The sheets of the grid that are in its folder now, in the order of Z."""
    found = (folder / name for name in sheet_names(axes))
    return tuple(path for path in found if path.is_file())


def can_resume(job: JobSnapshot, folder: Path, sheets: Sequence[Path]) -> bool:
    """Whether the same grid can go on: it did not end with its sheets, and its folder holds
    the definition the command wrote when it started."""
    if job.status is JobStatus.FINISHED and sheets:
        return False
    return (folder / GRID_FILE_NAME).is_file()


def grid_check_headline(job: JobSnapshot) -> str:
    """One sentence on the result of `grid --check`."""
    if job.status is JobStatus.FINISHED:
        return t("A grid could be made with these choices. Nothing was started.")
    if job.status is JobStatus.CANCELLED:
        return t("The check was cancelled. Nothing was started.")
    if job.exit_code == _CHECK_PROBLEMS_EXIT:
        return t(
            "The grid cannot be made yet: read the problems below and fix what they say. "
            "Nothing was started."
        )
    return t("The check could not run to its end. Read the lines below. Nothing was started.")


def grid_start_headline(
    job: JobSnapshot, folder: Path, sheets: Sequence[Path], *, resumable: bool
) -> str:
    """One or two sentences on how the grid ended; Resume is named only when it is offered."""
    if job.status is JobStatus.FINISHED and sheets:
        return t("The grid is ready: {folder}", folder=folder)
    if job.status is JobStatus.FINISHED:
        return t(
            "The images of the grid are made, but its sheet is not there. Resume the grid builds "
            "it again without loading any model: {folder}",
            folder=folder,
        )
    if not resumable:
        if job.status is JobStatus.CANCELLED:
            return t("The grid was cancelled before it began; nothing was made. Press Start again.")
        return t(
            "The grid stopped before it began; nothing was made. Read the lines below, fix what "
            "they say, then press Start again."
        )
    if job.status is JobStatus.CANCELLED:
        return t(
            "The grid was cancelled. The images made so far stay in {folder}; Resume the grid "
            "makes the rest.",
            folder=folder,
        )
    return t(
        "The grid stopped before its end. Read the lines below, fix what they say, then Resume "
        "the grid makes only the images that are missing ({folder}).",
        folder=folder,
    )


def grid_queued_text(*, check: bool, cells: int) -> str:
    if check:
        return t("The check is queued: it takes a few seconds.")
    return t(
        "The grid of {cells} images is queued. Check gives an estimate of its time; the "
        "progress is shown below and in the Queue page.",
        cells=cells,
    )
