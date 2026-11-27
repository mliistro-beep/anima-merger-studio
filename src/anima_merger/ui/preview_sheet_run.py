"""The jobs of the Preview page that end with a sheet: a grid, a block analysis.

Check queues the command with `--check` and without a folder (the command says where a new run
would go). Start names a new folder (`preview_output.grid_folder`, with the prefix of the
command) and queues the run with it; the job and its folder are kept, so that Resume queues
exactly the same job again, whatever the form says by then. When a run ends its sheets are found
in its folder by their names and shown; a block analysis also shows its ranked groups.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from anima_merger.jobs.queue import JobSnapshot
from anima_merger.jobs.spec import JobSpec
from anima_merger.preview.grid_axes import Axis
from anima_merger.ui.job_tracker import JobEnd
from anima_merger.ui.preview_sheet_result import RankRow, SheetResultBox
from anima_merger.viewmodel.preview_form import PreviewForm
from anima_merger.viewmodel.preview_grid_result import can_resume, grid_sheets
from anima_merger.viewmodel.preview_output import grid_folder

type Choice = tuple[str, int]  # the words of an image of an exploration, and its weight seed


@dataclass(frozen=True)
class SheetSubmitted:
    """What a run was given: its folder and its axes (to find its sheets), its images, and for
    an exploration the images to choose from and the options it was started with."""

    folder: Path
    axes: tuple[Axis, ...]
    cells: int
    choices: tuple[Choice, ...] = ()
    options: object = None


@dataclass(frozen=True)
class SheetMode:
    """What differs between the commands: the kinds of the jobs, how to build them from the base
    of the form (folder None: a check), the axes and the number of images of the run, and the
    sentences (`ranking` reads the table of a block analysis: its rows or why it cannot)."""

    prefix: str
    build: Callable[[PreviewForm, Path | None, bool], JobSpec]
    axes: Callable[[], tuple[Axis, ...]]
    cells: Callable[[], int]
    check_headline: Callable[[JobSnapshot], str]
    start_headline: Callable[[JobSnapshot, Path, Sequence[Path], bool], str]
    queued_text: Callable[[bool, int], str]
    ranking: Callable[[Path], tuple[Sequence[RankRow], str]] | None = None
    # An exploration: fill what Start needs (the explore seed), the model part of the folder
    # name, the images to choose from, and the options to keep with the run.
    prepare: Callable[[], None] | None = None
    stem: Callable[[], str] | None = None
    choices: Callable[[], tuple[Choice, ...]] | None = None
    options: Callable[[], object] | None = None

    @property
    def check_kind(self) -> str:
        return f"{self.prefix}-check"

    @property
    def start_kind(self) -> str:
        return f"{self.prefix}-start"


class SheetRun:
    """The last run of one mode and its result box. Qt state lives in the box."""

    def __init__(self, mode: SheetMode, box: SheetResultBox) -> None:
        self.mode = mode
        self.box = box
        self._last: tuple[JobSpec, SheetSubmitted] | None = None

    def check_job(self, base: PreviewForm) -> JobSpec:
        """InvalidPreviewForm when the form cannot be written as a command."""
        return self.mode.build(base, None, True)

    def start_job(self, base: PreviewForm) -> tuple[JobSpec, SheetSubmitted]:
        """The job of a new run in a new folder; InvalidPreviewForm when it cannot be made."""
        mode = self.mode
        if mode.prepare is not None:
            mode.prepare()
        mode.build(base, None, False)  # the form is checked before a folder is made
        stem = None if mode.stem is None else mode.stem()
        folder = grid_folder(base, prefix=mode.prefix, stem=stem)
        submitted = SheetSubmitted(
            folder,
            mode.axes(),
            mode.cells(),
            () if mode.choices is None else mode.choices(),
            None if mode.options is None else mode.options(),
        )
        return mode.build(base, folder, False), submitted

    def last_job(self) -> tuple[JobSpec, SheetSubmitted] | None:
        """The run Resume queues again, or None before the first one."""
        return self._last

    def started(self, spec: JobSpec, submitted: SheetSubmitted) -> None:
        self._last = (spec, submitted)
        self.box.show_result(None, (), resumable=False)

    def queued_text(self, kind: str, submitted: object) -> str:
        cells = submitted.cells if isinstance(submitted, SheetSubmitted) else 0
        return self.mode.queued_text(kind == self.mode.check_kind, cells)

    def ended(self, end: JobEnd) -> str:
        """Show how the run ended; the headline to show above it."""
        if end.kind == self.mode.check_kind:
            return self.mode.check_headline(end.job)
        submitted = cast(SheetSubmitted, end.context)  # the page submits nothing else
        sheets = grid_sheets(submitted.folder, submitted.axes)
        resumable = can_resume(end.job, submitted.folder, sheets)
        self.box.show_result(submitted.folder, sheets, resumable=resumable)
        if self.mode.ranking is not None and sheets:
            self.box.show_ranking(*self.mode.ranking(submitted.folder))
        if sheets:
            self.box.show_choices(submitted.choices)
        return self.mode.start_headline(end.job, submitted.folder, sheets, resumable)
