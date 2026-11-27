"""What the Preview page shows when an exploration ends (no Qt).

Each image is the merge of one weight seed; the page lists them in the order of the cells
(`preview_explore_form.cell_weight_seeds`), each with the label of the sheet (`wseed N`), so
that "Save this merge" fills the Merge page with the seed of the image chosen.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Final

from anima_merger.i18n import t
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.preview.explore_seeds import seed_label
from anima_merger.viewmodel.preview_explore_form import ExploreForm, cell_weight_seeds

_CHECK_PROBLEMS_EXIT: Final = 1  # what explore --check exits with when it cannot be made


def cell_choices(form: ExploreForm) -> tuple[tuple[str, int], ...]:
    """The images to choose from: the words shown and the weight seed of each."""
    return tuple(
        (t("Image {number}: {label}", number=number, label=seed_label(seed)), seed)
        for number, seed in enumerate(cell_weight_seeds(form), start=1)
    )


def explore_check_headline(job: JobSnapshot) -> str:
    """One sentence on the result of `explore --check`."""
    if job.status is JobStatus.FINISHED:
        return t("An exploration could be made with these choices. Nothing was started.")
    if job.status is JobStatus.CANCELLED:
        return t("The check was cancelled. Nothing was started.")
    if job.exit_code == _CHECK_PROBLEMS_EXIT:
        return t(
            "The exploration cannot be made yet: read the problems below and fix what they say. "
            "Nothing was started."
        )
    return t("The check could not run to its end. Read the lines below. Nothing was started.")


def explore_start_headline(
    job: JobSnapshot, folder: Path, sheets: Sequence[Path], *, resumable: bool
) -> str:
    """One or two sentences on how the exploration ended; Resume is named only when offered."""
    if job.status is JobStatus.FINISHED and sheets:
        return t(
            "The exploration is ready: {folder}. Choose the image you like and press Save this "
            "merge: nothing is saved until you do.",
            folder=folder,
        )
    if job.status is JobStatus.FINISHED:
        return t(
            "The images of the exploration are made, but its sheet is not there. Resume builds "
            "it again without loading any model: {folder}",
            folder=folder,
        )
    if not resumable:
        if job.status is JobStatus.CANCELLED:
            return t(
                "The exploration was cancelled before it began; nothing was made. Press Start "
                "again."
            )
        return t(
            "The exploration stopped before it began; nothing was made. Read the lines below, "
            "fix what they say, then press Start again."
        )
    if job.status is JobStatus.CANCELLED:
        return t(
            "The exploration was cancelled. The images made so far stay in {folder}; Resume "
            "makes the rest.",
            folder=folder,
        )
    return t(
        "The exploration stopped before its end. Read the lines below, fix what they say, then "
        "Resume makes only the images that are missing ({folder}).",
        folder=folder,
    )


def explore_queued_text(*, check: bool, cells: int) -> str:
    if check:
        return t("The check is queued: it takes a few seconds.")
    return t(
        "The exploration of {cells} merges is queued. Each image makes its merge and loads the "
        "model again; Check gives an estimate of the time, and the progress is shown below and "
        "in the Queue page.",
        cells=cells,
    )
