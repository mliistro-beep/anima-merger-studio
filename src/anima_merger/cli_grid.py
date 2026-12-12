"""The `anima-merger grid` command: make a grid of images with one run of the script.

Imported by `cli` only when the command is used. What is found out first (`cli_grid_plan`: the
base like `generate`, the axes, the cells, the folder and the memory) is printed, and any problem
stops the run before something slow starts. Then the stamps of the model files, the hashes (unless
`--no-hash`), `grid.json`, and the file of the cells in the private `work` folder (removed at the
end of the run, whatever the end), and the script, which makes all the cells in one process
(`runtime_scripts/generate_grid.py`).

The cells already written in the folder of the same grid are not made again (resume it with
`--out`). Ctrl+C (or SIGTERM,
SIGHUP) stops the script and what it started, removes the unfinished images this run created (only
those the script said it created, and never a finished one that could not take its name, `KEPT`),
keeps the written cells and exits with 130; any other end without all the cells is exit 1. Both
say how many cells are written and how to resume: the same command when `--out` was given, else
the same command with `--out` and the folder of this run (the default folder is new each time).
"""

import argparse
import os
from collections.abc import Callable, Sequence
from pathlib import Path

import anima_merger
from anima_merger.cli import (
    EXIT_BAD_INPUT,
    EXIT_CANCELLED,
    EXIT_OK,
    EXIT_USAGE,
    print_error,
    print_lines,
)
from anima_merger.cli_format import safe_text
from anima_merger.cli_generate import clean_work_folder, leftover_warning, remove_run_file
from anima_merger.cli_generate_errors import GenerationFailed
from anima_merger.cli_generate_format import failure_message, note_lines
from anima_merger.cli_generate_hashes import hash_paths, named_hashes, request_paths
from anima_merger.cli_generate_output import remove_unfinished
from anima_merger.cli_generate_plan import Hooks
from anima_merger.cli_grid_format import (
    CANCELLED,
    FAILED,
    GRID_CANCELLED,
    IN_USE,
    KEPT_CELL,
    NOT_STARTED,
    NOTHING_TO_MAKE,
    SHEET_FAILED,
    check_summary,
    grid_lines,
    resume_text,
)
from anima_merger.cli_grid_plan import GridPlan, make_grid_plan
from anima_merger.cli_grid_queue import ALREADY_COMPLETE, run_queue
from anima_merger.cli_grid_report import GridReporter
from anima_merger.cli_grid_sheet import (
    SHEET_CANCELLED,
    build_sheets_only,
    result_lines,
    sheets_missing,
    sheets_of,
)
from anima_merger.cli_op_report import announce
from anima_merger.cli_run import guarded
from anima_merger.core.merge_snapshot import FileStamp, take_stamps
from anima_merger.preview.grid_axes import AxisError
from anima_merger.preview.grid_command import grid_launch
from anima_merger.preview.grid_folder import GridFolderError, write_grid_file
from anima_merger.preview.grid_job import (
    GridJobCell,
    check_grid_job_size,
    create_grid_job_file,
    grid_job_of,
)
from anima_merger.preview.grid_lock import (
    GridLockError,
    acquire,
    live_owner,
    release,
)
from anima_merger.preview.image_metadata import image_metadata
from anima_merger.preview.merge_job import MergeJobError
from anima_merger.preview.request import GenerationRequestError
from anima_merger.preview.run_process import Spawn, run_child, spawn_process
from anima_merger.preview.script_run import PARTIAL_SUFFIX, partial_path

# What the run asks the outside world; the tests replace them.
_HOOKS = Hooks()
_SPAWN: Spawn = spawn_process


def _model_files(plan: GridPlan) -> list[Path]:
    seen: dict[Path, None] = {}
    for cell in plan.to_make:
        for path in cell.request.model_files:
            seen.setdefault(path)
    return list(seen)


def _digests(plan: GridPlan, args: argparse.Namespace) -> dict[Path, str] | None:
    """The hash of each file of the cells still to make; None with `--no-hash`."""
    if args.no_hash:
        return None
    paths: list[Path] = []
    for cell in plan.to_make:
        paths += [p for p in request_paths(cell.request) if p not in paths]
    return hash_paths(paths)


def _job_cells(plan: GridPlan, digests: dict[Path, str] | None) -> list[GridJobCell]:
    """The cells still to make, with the texts of their PNG: the hashes of the files of each
    cell (only its own), unless there are no `digests`."""
    cells = []
    for cell in plan.to_make:
        hashes = None if digests is None else named_hashes(request_paths(cell.request), digests)
        metadata = image_metadata(cell.request, anima_merger.__version__, hashes)
        cells.append(
            GridJobCell(
                number=cell.number,
                output=plan.folder_path / cell.file_name,
                request=cell.request,
                png_parameters=metadata.parameters,
                png_settings=metadata.settings,
            )
        )
    return cells


def _expected_partials(plan: GridPlan) -> frozenset[str]:
    return frozenset(str(partial_path(plan.folder_path / cell.file_name)) for cell in plan.to_make)


def _numbers(plan: GridPlan) -> dict[str, int]:
    """The number of each cell, by the normal form of the path of its image."""
    folder = plan.folder_path
    return {os.path.normpath(folder / cell.file_name): cell.number for cell in plan.cells}


def _remove_unfinished(plan: GridPlan, reporter: GridReporter) -> None:
    for text in sorted(reporter.unfinished):
        output = Path(text.removesuffix(PARTIAL_SUFFIX))
        leftover_warning(remove_unfinished(output, created=True, kept=False))


def _kept_text(plan: GridPlan, reporter: GridReporter, resume: str) -> str:
    partial = Path(reporter.kept[0])
    return KEPT_CELL.format(
        file=safe_text(partial.name.removesuffix(PARTIAL_SUFFIX)),
        partial=safe_text(str(partial)),
        done=plan.written,
        total=len(plan.cells),
        resume=resume,
    )


def _cancelled(plan: GridPlan, reporter: GridReporter, resume: str) -> int:
    text = GRID_CANCELLED.format(done=plan.written, total=len(plan.cells), resume=resume)
    kept = [] if not reporter.kept else [_kept_text(plan, reporter, resume)]
    print_lines([text, *kept], stderr=True)
    return EXIT_CANCELLED


def _finished(plan: GridPlan, reporter: GridReporter, result: tuple[int, str], resume: str) -> int:
    exit_code, reason = result
    done = plan.written
    if reporter.kept:
        raise GenerationFailed(_kept_text(plan, reporter, resume))
    if exit_code == 0 and done == len(plan.cells):
        print_lines([_written_line(plan), *result_lines(plan, reporter)])
        return EXIT_OK
    if done == len(plan.cells):  # every cell is there: what failed is the sheet
        raise GenerationFailed(SHEET_FAILED.format(reason=reason, total=done))
    raise GenerationFailed(
        FAILED.format(reason=reason, done=done, total=len(plan.cells), resume=resume)
    )


def _written_line(plan: GridPlan) -> str:
    return f"Grid written: {safe_text(str(plan.folder_path))} ({len(plan.cells)} cells)"


def _run_script(plan: GridPlan, job: Path, args: argparse.Namespace) -> int:
    resume = resume_text(
        plan.folder_path,
        out_given=args.out is not None,
        explore_seed=plan.explore_seed,
        explore_count=None if plan.explore_seed is None else len(plan.cells),
    )
    context = plan.plan.context
    encoder, vae, _ = plan.plan.files
    launch = grid_launch(
        context.paths,
        plan.heaviest,
        job=job,
        text_encoder=encoder,
        vae=vae,
        extra_ram_mib=plan.extra_ram_mib,
        gpu_index=context.settings.gpu_index,
    )
    texts = frozenset(text for lora in plan.plan.loras for _kind, text in lora.notes)
    reporter = GridReporter(
        _expected_partials(plan),
        texts,
        numbers=_numbers(plan),
        total=len(plan.cells),
        folder=plan.folder_path,
    )
    try:
        result = run_child(_SPAWN, launch, reporter)
    except KeyboardInterrupt:
        reporter.finish()
        _remove_unfinished(plan, reporter)
        return _cancelled(plan, reporter, resume)
    finally:
        reporter.finish()
    _remove_unfinished(plan, reporter)
    reason = failure_message(result, written=False)
    return _finished(plan, reporter, (result.exit_code, reason), resume)


def _check_size(plan: GridPlan, args: argparse.Namespace, stamps: Sequence[FileStamp]) -> None:
    """Refuse a job that the script would refuse, before the (slow) hashes are made."""
    job = grid_job_of(
        _job_cells(plan, None), total=len(plan.cells), stamps=stamps, sheets=sheets_of(plan)
    )
    files = 0 if args.no_hash else sum(len(request_paths(c.request)) for c in plan.to_make)
    try:
        check_grid_job_size(job, hashed_files=files)
    except MergeJobError as exc:
        raise GenerationFailed(str(exc)) from exc


def _locked(plan: GridPlan, args: argparse.Namespace, work: Callable[[], int]) -> int:
    """Run `work` with the lock of the folder of the grid, taken before anything is hashed,
    written or started there and removed at every end; a folder in use is a failure."""
    try:
        lock = acquire(plan.folder_path, parents=args.out is None)
    except GridLockError as exc:
        raise GenerationFailed(str(exc)) from exc
    try:
        return work()
    finally:
        release(lock)


def _make(plan: GridPlan, args: argparse.Namespace) -> int:
    return _locked(plan, args, lambda: _start(plan, args))


def _sheets(plan: GridPlan, args: argparse.Namespace) -> int:
    return _locked(plan, args, lambda: _only_sheets(plan))


def _start(plan: GridPlan, args: argparse.Namespace) -> int:
    """The stamps of the model files first (a file that changes while it is hashed is then found
    by the script), the size check, the hashes, the file of the cells, `grid.json` (after it,
    so that a failure before leaves no folder behind) and the script."""
    stamps = take_stamps(_model_files(plan))
    _check_size(plan, args, stamps)
    cells = _job_cells(plan, _digests(plan, args))
    work_dir = plan.plan.context.paths.work_dir
    clean_work_folder(work_dir)
    job = create_grid_job_file(
        work_dir, grid_job_of(cells, total=len(plan.cells), stamps=stamps, sheets=sheets_of(plan))
    )
    try:
        try:
            write_grid_file(plan.folder_path, plan.description, parents=args.out is None)
        except GridFolderError as exc:
            raise GenerationFailed(str(exc)) from exc
        return _run_script(plan, job, args)
    finally:
        remove_run_file(job)


def _only_sheets(plan: GridPlan) -> int:
    """Every cell is there: no model is loaded, only the sheets are built (again)."""
    print_lines([NOTHING_TO_MAKE])
    try:
        reporter = build_sheets_only(plan, _SPAWN)
    except KeyboardInterrupt:
        print_lines([SHEET_CANCELLED], stderr=True)
        return EXIT_CANCELLED
    print_lines([_written_line(plan), *result_lines(plan, reporter)])
    return EXIT_OK


def _check(plan: GridPlan) -> int:
    """`--check`: the lock is only looked at. A folder in use is a note (the run can be made
    later); a lock that cannot be used is a problem, as the run would be refused. Without a folder
    (one that cannot be made is already a problem) there is no lock to look at."""
    problems = len(plan.problems)
    if plan.plan.output is None:
        print_lines([check_summary(problems)])
        return EXIT_BAD_INPUT
    try:
        pid = live_owner(plan.folder_path)
    except GridLockError as exc:
        print_error(str(exc), error=exc)
        problems += 1
    else:
        if pid is not None:
            print_lines([IN_USE.format(pid=pid)])
    print_lines([check_summary(problems)])
    return EXIT_BAD_INPUT if problems else EXIT_OK


def run_planned(
    args: argparse.Namespace,
    make: Callable[[Hooks], GridPlan],
    intro: Callable[[GridPlan], list[str]],
    usage_errors: tuple[type[Exception], ...] = (),
) -> int:
    """Plan with `make`, print what was found (`intro` goes first) and run, or only check, the
    plan. A value that cannot be used (the errors of the request and of the axes, and the
    `usage_errors` of the caller) is a usage error. `blocks` runs its own plan this way."""
    refused: tuple[type[Exception], ...] = (GenerationRequestError, AxisError, *usage_errors)
    try:
        plan = make(_HOOKS)
    except refused as exc:
        print_error(str(exc), error=exc)
        return EXIT_USAGE
    print_lines([*plan.plan.context.warnings, *plan.warnings], stderr=True)
    if plan.plan.merge is not None:
        announce(plan.plan.merge.report.findings)
    print_lines([*intro(plan), *grid_lines(plan), *note_lines(plan.plan)])
    for problem in plan.problems:
        print_error(problem, group="preview")  # a file, the memory or a value of the run
    if args.check:
        return _check(plan)
    if plan.problems:
        print_lines([NOT_STARTED], stderr=True)
        return EXIT_BAD_INPUT
    if not plan.to_make:
        return _sheets(plan, args)
    return _make(plan, args)


def _grid(args: argparse.Namespace) -> int:
    return run_planned(args, lambda hooks: make_grid_plan(args, hooks), lambda plan: [])


def _queued(plan: GridPlan, args: argparse.Namespace) -> int:
    """One grid of a queue (it was planned and checked first): made, or only its sheet built
    when every cell is there but the sheet, or skipped when nothing is missing."""
    if plan.to_make:
        return _make(plan, args)
    if sheets_missing(plan):
        return _sheets(plan, args)
    print_lines([ALREADY_COMPLETE])
    return EXIT_OK


def run_grid(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    if args.queue is not None:
        return guarded(lambda: run_queue(args, _HOOKS, _queued), cancelled=CANCELLED)
    return guarded(lambda: _grid(args), cancelled=CANCELLED)
