"""The grid jobs of the Preview page: what Check and Start queue, and how a grid ends.

Check queues `grid --check` without a folder (the command says where a new grid would go).
Start names a new folder (`preview_output.grid_folder`) and queues the grid with it; the job and
its folder are kept, so that "Resume the grid" queues exactly the same job again, whatever the
form says by then. When a grid ends its sheets are found in its folder by their names and shown.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from anima_merger.jobs.spec import JobSpec
from anima_merger.preview.grid_axes import Axis
from anima_merger.ui.job_tracker import JobEnd
from anima_merger.ui.preview_grid_result import GridResultBox
from anima_merger.viewmodel.preview_form import PreviewForm
from anima_merger.viewmodel.preview_grid_form import GridForm, cell_count, grid_job, used_axes
from anima_merger.viewmodel.preview_grid_result import (
    can_resume,
    grid_check_headline,
    grid_sheets,
    grid_start_headline,
)
from anima_merger.viewmodel.preview_output import grid_folder

GRID_CHECK, GRID_START = "grid-check", "grid-start"


@dataclass(frozen=True)
class GridSubmitted:
    """What a grid job was given: its folder and its axes (to find its sheets)."""

    folder: Path
    axes: tuple[Axis, ...]
    cells: int


class GridRun:
    """The last grid of the page and its result box. Qt state lives in the box."""

    def __init__(self, box: GridResultBox) -> None:
        self.box = box
        self._last: tuple[JobSpec, GridSubmitted] | None = None

    def check_job(self, base: PreviewForm, grid: GridForm) -> JobSpec:
        """InvalidPreviewForm when the form cannot be written as a command."""
        return grid_job(base, grid, None, check=True)

    def start_job(self, base: PreviewForm, grid: GridForm) -> tuple[JobSpec, GridSubmitted]:
        """The job of a new grid in a new folder; InvalidPreviewForm when it cannot be made."""
        grid_job(base, grid, None)  # the form is checked before a folder is made
        folder = grid_folder(base)
        submitted = GridSubmitted(folder, used_axes(grid), cell_count(grid) or 0)
        return grid_job(base, grid, folder), submitted

    def last_job(self) -> tuple[JobSpec, GridSubmitted] | None:
        """The grid Resume queues again, or None before the first one."""
        return self._last

    def started(self, spec: JobSpec, submitted: GridSubmitted) -> None:
        self._last = (spec, submitted)
        self.box.show_result(None, (), resumable=False)

    def ended(self, end: JobEnd) -> str:
        """Show how the grid ended; the headline to show above it."""
        if end.kind == GRID_CHECK:
            return grid_check_headline(end.job)
        submitted = cast(GridSubmitted, end.context)  # the page submits nothing else
        sheets = grid_sheets(submitted.folder, submitted.axes)
        resumable = can_resume(end.job, submitted.folder, sheets)
        self.box.show_result(submitted.folder, sheets, resumable=resumable)
        return grid_start_headline(end.job, submitted.folder, sheets, resumable=resumable)
