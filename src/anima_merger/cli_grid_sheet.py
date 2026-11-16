"""The sheet side of `grid`: the data of the sheets for the run, and the run that only builds the
sheets of a finished grid.

When every cell is already written the command does not load a model: it starts the light script
(`runtime_scripts/make_sheet.py`, which needs Pillow but not torch) with a private job file in
the `work` folder, removed at the end whatever the end, and shows the path of each sheet.
"""

import os
from collections.abc import Sequence

from anima_merger.cli_blocks_format import blocks_result_lines
from anima_merger.cli_explore_format import explore_result_lines
from anima_merger.cli_format import safe_text
from anima_merger.cli_generate import clean_work_folder, remove_run_file
from anima_merger.cli_generate_errors import GenerationFailed
from anima_merger.cli_generate_format import failure_message
from anima_merger.cli_grid_plan import GridPlan
from anima_merger.cli_grid_report import GridReporter
from anima_merger.preview.grid_command import sheet_launch
from anima_merger.preview.grid_sheet import sheet_job_of
from anima_merger.preview.grid_sheet_files import check_destination
from anima_merger.preview.grid_sheet_job import SheetJob, create_sheet_job_file
from anima_merger.preview.run_process import Spawn, run_child

SHEET_CANCELLED = (
    "Sheet building cancelled; the cells were not touched. Run the same command again to build "
    "the sheet (no model is loaded)."
)
SHEET_NOT_SAID = (
    "The sheet script ended without saying that the sheets were written. Run 'anima-merger "
    "setup --check' to look at the runtime"
)


def sheets_of(plan: GridPlan) -> SheetJob:
    """The sheets of the grid: what the script draws (all the cells, not only those to make)."""
    return sheet_job_of(plan.plan.request, plan.axes, plan.cells, plan.folder_path, plan.blocks)


def sheets_missing(plan: GridPlan) -> bool:
    """True when a sheet of the grid is not in its folder; SheetError when a file with the name
    of a sheet is there and is not a sheet this app made (the same check as when a sheet is
    written, so it is never taken for ours)."""
    sheets = sheets_of(plan)
    missing = False
    for sheet in sheets.sheets:
        path = sheets.folder / sheet.file_name
        check_destination(path)
        missing = missing or not os.path.lexists(path)
    return missing


def sheet_lines(paths: Sequence[str]) -> list[str]:
    return [f"Sheet written: {safe_text(path)}" for path in paths]


def result_lines(plan: GridPlan, reporter: GridReporter) -> list[str]:
    """What is shown after "Grid written": the sheets and, for `blocks`, its files and ranking
    and, for `explore`, the commands that save each merge (also written to `explore.txt`)."""
    lines = sheet_lines(reporter.sheets)
    if plan.explore_seed is not None:
        lines += explore_result_lines(plan)
    if plan.blocks is not None:
        lines += blocks_result_lines(plan.blocks, reporter.diffs, reporter.tables, reporter.scores)
    return lines


def build_sheets_only(plan: GridPlan, spawn: Spawn) -> GridReporter:
    """Build the sheets of the finished grid with the light script and return what it said: the
    paths of the sheets and, for `blocks`, of its files and the scores. GenerationFailed (with
    the reason) when it fails. KeyboardInterrupt stops the script first."""
    sheets = sheets_of(plan)
    paths = plan.plan.context.paths
    clean_work_folder(paths.work_dir)
    job = create_sheet_job_file(paths.work_dir, sheets)
    reporter = GridReporter(frozenset(), folder=plan.folder_path)
    try:
        try:
            result = run_child(spawn, sheet_launch(paths, job), reporter)
        finally:
            reporter.finish()
    finally:
        remove_run_file(job)
    if result.exit_code != 0:
        raise GenerationFailed(failure_message(result, written=False))
    if len(reporter.sheets) != len(sheets.sheets):
        raise GenerationFailed(SHEET_NOT_SAID)
    return reporter
