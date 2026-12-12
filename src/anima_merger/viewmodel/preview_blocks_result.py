"""What the Preview page shows when a block analysis ends (no Qt).

The analysis writes `blocks.csv` beside its sheet (`preview.blocks_scores.csv_text`): one row per
image, the reference first and the LoRA off last, with the mean difference from the reference,
the percentage of the pixels changed and the share of the effect of the LoRA (empty when it is
not known). The page reads it back as outside data: bounded in size, the header of the command,
every number finite and not negative; anything else is refused naming the file. The groups are
then ranked by their share, the largest first, as the command ranks them in the terminal.
"""

import csv
import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.preview.blocks_files import CSV_FILE
from anima_merger.preview.blocks_scores import CSV_COLUMNS
from anima_merger.preview.grid_axes import MAX_CELLS

_MAX_TABLE_BYTES: Final = 1_048_576
_CHECK_PROBLEMS_EXIT: Final = 1  # what blocks --check exits with when it cannot be made
_PERCENT: Final = 100


class BlocksTableError(AnimaMergerError):
    """`blocks.csv` cannot be read; the message names it and says what to do."""


@dataclass(frozen=True)
class BlocksRow:
    cell: int
    label: str
    blocks: str
    mean_diff: float
    changed_pct: float
    share: float | None  # 1 is the whole effect of the LoRA; None: not known


def _refused(path: Path) -> BlocksTableError:
    return BlocksTableError(
        t(
            "{path} is not the table this app writes, so the ranking cannot be shown. Look at "
            "the sheet, or delete the file and Resume the analysis to make it again.",
            path=path,
        )
    )


def _number(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise ValueError(text)
    return value


def _row(values: dict[str, str]) -> BlocksRow:
    share = values["share_of_effect"]
    return BlocksRow(
        cell=int(values["cell"]),
        label=values["label"],
        blocks=values["blocks"],
        mean_diff=_number(values["mean_diff"]),
        changed_pct=_number(values["changed_pct"]),
        share=_number(share) if share else None,
    )


def read_blocks_table(folder: Path) -> tuple[BlocksRow, ...]:
    """The rows of `blocks.csv` in `folder`; BlocksTableError when it is not there or it is not
    the table of the command."""
    path = folder / CSV_FILE
    if not path.is_file():
        raise BlocksTableError(
            t(
                "The table {path} is not there, so the ranking cannot be shown. The scores are "
                "on the sheet too.",
                path=path,
            )
        )
    try:
        if path.stat().st_size > _MAX_TABLE_BYTES:
            raise _refused(path)
        text = path.read_text(encoding="utf-8")
        return _parsed(text, path)
    except (OSError, UnicodeDecodeError, ValueError, csv.Error) as problem:
        raise _refused(path) from problem


def _parsed(text: str, path: Path) -> tuple[BlocksRow, ...]:
    """The rows of the table; ValueError or csv.Error when it is not the table of the command."""
    reader = csv.reader(io.StringIO(text))
    if tuple(next(reader, ())) != CSV_COLUMNS:
        raise _refused(path)
    rows: list[BlocksRow] = []
    for values in reader:
        if len(values) != len(CSV_COLUMNS) or len(rows) >= MAX_CELLS:
            raise _refused(path)
        rows.append(_row(dict(zip(CSV_COLUMNS, values, strict=True))))
    return tuple(rows)


def ranked_rows(rows: Sequence[BlocksRow]) -> tuple[BlocksRow, ...]:
    """The groups (not the reference, the first row, nor the LoRA off, the last), the largest
    share first; a group whose share is not known goes last."""
    groups = rows[1:-1]
    return tuple(sorted(groups, key=lambda row: (row.share is None, -(row.share or 0.0))))


def share_text(share: float | None) -> str:
    if share is None:
        return t("not known")
    return f"{share * _PERCENT:.0f}%"


def blocks_check_headline(job: JobSnapshot) -> str:
    """One sentence on the result of `blocks --check`."""
    if job.status is JobStatus.FINISHED:
        return t("A block analysis could be made with these choices. Nothing was started.")
    if job.status is JobStatus.CANCELLED:
        return t("The check was cancelled. Nothing was started.")
    if job.exit_code == _CHECK_PROBLEMS_EXIT:
        return t(
            "The analysis cannot be made yet: read the problems below and fix what they say. "
            "Nothing was started."
        )
    return t("The check could not run to its end. Read the lines below. Nothing was started.")


def blocks_start_headline(
    job: JobSnapshot, folder: Path, sheets: Sequence[Path], *, resumable: bool
) -> str:
    """One or two sentences on how the analysis ended; Resume is named only when offered."""
    if job.status is JobStatus.FINISHED and sheets:
        return t("The block analysis is ready: {folder}", folder=folder)
    if job.status is JobStatus.FINISHED:
        return t(
            "The images of the analysis are made, but its sheet is not there. Resume builds it "
            "again without loading any model: {folder}",
            folder=folder,
        )
    if not resumable:
        if job.status is JobStatus.CANCELLED:
            return t(
                "The analysis was cancelled before it began; nothing was made. Press Start again."
            )
        return t(
            "The analysis stopped before it began; nothing was made. Read the lines below, fix "
            "what they say, then press Start again."
        )
    if job.status is JobStatus.CANCELLED:
        return t(
            "The analysis was cancelled. The images made so far stay in {folder}; Resume makes "
            "the rest.",
            folder=folder,
        )
    return t(
        "The analysis stopped before its end. Read the lines below, fix what they say, then "
        "Resume makes only the images that are missing ({folder}).",
        folder=folder,
    )


def blocks_queued_text(*, check: bool, cells: int) -> str:
    if check:
        return t("The check is queued: it takes a few seconds.")
    return t(
        "The analysis of {cells} images is queued. Each image loads the model again; Check gives "
        "an estimate of the time, and the progress is shown below and in the Queue page.",
        cells=cells,
    )
