"""The modes of the Preview page that end with a sheet, as `SheetMode` values.

Grid: the axes of `GridFields` make a `grid` job, its sheets follow the axes. Blocks: the options
of `BlocksFields` make a `blocks` job, one sheet, and the ranked groups read from `blocks.csv`.
Explore: the options of `ExploreFields` make an `explore` job (an explore seed is given at Start),
one sheet, and the images to choose from, each with its weight seed.
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.jobs.queue import JobSnapshot
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.preview_blocks_fields import BlocksFields
from anima_merger.ui.preview_explore_fields import ExploreFields
from anima_merger.ui.preview_grid_fields import GridFields
from anima_merger.ui.preview_sheet_result import RankRow
from anima_merger.ui.preview_sheet_run import SheetMode
from anima_merger.viewmodel.preview_blocks_form import blocks_cell_count, blocks_job
from anima_merger.viewmodel.preview_blocks_result import (
    BlocksTableError,
    blocks_check_headline,
    blocks_queued_text,
    blocks_start_headline,
    ranked_rows,
    read_blocks_table,
    share_text,
)
from anima_merger.viewmodel.preview_explore_form import (
    explore_cell_count,
    explore_job,
    explore_stem,
)
from anima_merger.viewmodel.preview_explore_result import (
    cell_choices,
    explore_check_headline,
    explore_queued_text,
    explore_start_headline,
)
from anima_merger.viewmodel.preview_form import PreviewForm
from anima_merger.viewmodel.preview_grid_form import cell_count, grid_job, used_axes
from anima_merger.viewmodel.preview_grid_memory import BLOCKS_MODE, EXPLORE_MODE, GRID_MODE
from anima_merger.viewmodel.preview_grid_result import (
    grid_check_headline,
    grid_queued_text,
    grid_start_headline,
)


def grid_sheet_mode(fields: GridFields) -> SheetMode:
    def build(base: PreviewForm, folder: Path | None, check: bool) -> JobSpec:
        return grid_job(base, fields.current_grid(), folder, check=check)

    def start_headline(
        job: JobSnapshot, folder: Path, sheets: Sequence[Path], resumable: bool
    ) -> str:
        return grid_start_headline(job, folder, sheets, resumable=resumable)

    return SheetMode(
        prefix=GRID_MODE,
        build=build,
        axes=lambda: used_axes(fields.current_grid()),
        cells=lambda: cell_count(fields.current_grid()) or 0,
        check_headline=grid_check_headline,
        start_headline=start_headline,
        queued_text=lambda check, cells: grid_queued_text(check=check, cells=cells),
    )


def _ranking(folder: Path) -> tuple[Sequence[RankRow], str]:
    try:
        rows = ranked_rows(read_blocks_table(folder))
    except BlocksTableError as problem:
        return (), str(problem)
    shown = [
        (row.label, row.blocks, share_text(row.share), f"{row.changed_pct:.1f}%") for row in rows
    ]
    return shown, ""


def blocks_sheet_mode(fields: BlocksFields) -> SheetMode:
    def build(base: PreviewForm, folder: Path | None, check: bool) -> JobSpec:
        return blocks_job(base, fields.current_blocks(), folder, check=check)

    def start_headline(
        job: JobSnapshot, folder: Path, sheets: Sequence[Path], resumable: bool
    ) -> str:
        return blocks_start_headline(job, folder, sheets, resumable=resumable)

    return SheetMode(
        prefix=BLOCKS_MODE,
        build=build,
        axes=tuple,  # one row of cells: one sheet.jpg
        cells=lambda: blocks_cell_count(fields.current_blocks()) or 0,
        check_headline=blocks_check_headline,
        start_headline=start_headline,
        queued_text=lambda check, cells: blocks_queued_text(check=check, cells=cells),
        ranking=_ranking,
    )


def explore_sheet_mode(fields: ExploreFields) -> SheetMode:
    def build(base: PreviewForm, folder: Path | None, check: bool) -> JobSpec:
        return explore_job(base, fields.current_explore(), folder, check=check)

    def start_headline(
        job: JobSnapshot, folder: Path, sheets: Sequence[Path], resumable: bool
    ) -> str:
        return explore_start_headline(job, folder, sheets, resumable=resumable)

    return SheetMode(
        prefix=EXPLORE_MODE,
        build=build,
        axes=tuple,  # one row of cells: one sheet.jpg
        cells=lambda: explore_cell_count(fields.current_explore()) or 0,
        check_headline=explore_check_headline,
        start_headline=start_headline,
        queued_text=lambda check, cells: explore_queued_text(check=check, cells=cells),
        prepare=fields.ensure_seed,
        stem=lambda: explore_stem(fields.current_explore()),
        choices=lambda: cell_choices(fields.current_explore()),
        options=fields.current_explore,
    )
